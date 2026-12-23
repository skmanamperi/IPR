"""CLI Script 06: Ablation Study for Selecting the Best Zero-Cost Local Judge & Simulator.

Evaluates candidate local models on `hvac_eval.jsonl` (positive vs. neg_step ground truth)
and logs accuracy, JSON/format compliance, semantic fidelity, latency, peak VRAM, GPU hours,
and estimated GPU cost so you can justify the best accuracy-vs-efficiency choice in a paper.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.hvac_env import SIMULATOR_SYSTEM_PROMPT
from src.evaluation.llm_judge import LocalRubricJudge
from src.evaluation.metrics import SemanticScorer
from src.models.backends import create_backend
from src.utils.config import load_config
from src.utils.data import load_jsonl, parse_react_response
from src.utils.tracker import ExperimentTracker


def _collect_eval_steps(records: List[Dict[str, Any]], max_steps_per_class: int = 30):
    """Collect balanced positive (step_reward=1.0) and error (step_reward=0.0) steps."""
    pos_steps, neg_steps = [], []
    for rec in records:
        convs = rec["conversations"]
        meta = rec.get("meta", {})
        for i, turn in enumerate(convs):
            if turn["from"] != "gpt" or i == 0:
                continue
            prev_obs = convs[i - 1]["value"]
            next_obs = convs[i + 1]["value"] if (i + 1 < len(convs) and convs[i + 1]["from"] == "human") else ""
            item = {
                "task_id": rec["task_id"],
                "task_instruction": rec["task_instruction"],
                "prev_obs": prev_obs,
                "action_text": turn["value"],
                "next_obs": next_obs,
                "gold_step_reward": float(turn.get("step_reward", 1.0)),
                "compliance_point": meta.get("compliance_point", ""),
                "safety_practice": meta.get("safety_practice", ""),
                "calendar": meta.get("calendar", "site_5d"),
                "planned_finish_day": meta.get("planned_finish_day", 3),
                "float_days": meta.get("float_days", 0),
            }
            if item["gold_step_reward"] >= 0.5 and len(pos_steps) < max_steps_per_class:
                pos_steps.append(item)
            elif item["gold_step_reward"] < 0.5 and len(neg_steps) < max_steps_per_class:
                neg_steps.append(item)
        if len(pos_steps) >= max_steps_per_class and len(neg_steps) >= max_steps_per_class:
            break
    return pos_steps, neg_steps


def ablate_model(
    model_name: str,
    cfg: Dict[str, Any],
    pos_steps: List[Dict[str, Any]],
    neg_steps: List[Dict[str, Any]],
    scorer: SemanticScorer,
    out_dir: Path,
) -> Dict[str, Any]:
    """Benchmark one local model as both Tier-2 Judge and HVACEnv Simulator."""
    backend = create_backend(model_name, cfg)
    judge = LocalRubricJudge(backend)
    all_steps = pos_steps + neg_steps

    # --- 1. Judge Ablation ---
    pos_scores, neg_scores, json_ok = [], [], []
    with ExperimentTracker(
        run_name=f"ablate_judge_{model_name}",
        model_name=model_name,
        stage="ablation_judge",
        output_dir=str(out_dir),
        gpu_hourly_rate_usd=cfg["cost"]["gpu_hourly_rate_usd"],
    ) as judge_tracker:
        for item in tqdm(all_steps, desc=f"Judge [{model_name}]"):
            v = judge.score_step(
                task_instruction=item["task_instruction"],
                latest_observation=item["prev_obs"],
                predicted_response=item["action_text"],
                compliance_point=item["compliance_point"],
                safety_practice=item["safety_practice"],
            )
            ok = 0.0 if v.reason == "Failed to parse judge JSON" else 1.0
            json_ok.append(ok)
            if item["gold_step_reward"] >= 0.5:
                pos_scores.append(v.rubric_score)
            else:
                neg_scores.append(v.rubric_score)

    # Pairwise ordering accuracy (Paper §5.3): P(score(pos) > score(neg))
    n_pairs = min(len(pos_scores), len(neg_scores))
    pairwise_acc = (
        sum(1 for i in range(n_pairs) if pos_scores[i] > neg_scores[i]) / n_pairs
        if n_pairs > 0 else 0.0
    )
    # Binary classification accuracy at 0.5 threshold
    tp = sum(1 for s in pos_scores if s >= 0.5)
    tn = sum(1 for s in neg_scores if s < 0.5)
    binary_acc = (tp + tn) / max(1, len(pos_scores) + len(neg_scores))

    # --- 2. Simulator Ablation ---
    sim_steps = [s for s in pos_steps if s["next_obs"]][: min(20, len(pos_steps))]
    obs_sims, obs_fmt_ok = [], []
    with ExperimentTracker(
        run_name=f"ablate_sim_{model_name}",
        model_name=model_name,
        stage="ablation_sim",
        output_dir=str(out_dir),
        gpu_hourly_rate_usd=cfg["cost"]["gpu_hourly_rate_usd"],
    ) as sim_tracker:
        for item in tqdm(sim_steps, desc=f"Sim [{model_name}]"):
            parsed = parse_react_response(item["action_text"])
            sim_prompt = (
                f"Task: {item['task_instruction']}\n"
                f"Calendar: {item['calendar']} | Planned finish: Day {item['planned_finish_day']} "
                f"| Float: {item['float_days']} day(s)\n"
                f"Last observation: {item['prev_obs']}\n"
                f"Agent action: {parsed.action_type}[{parsed.action_args}]\n"
            )
            gen = backend.generate(
                [
                    {"role": "system", "content": SIMULATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": sim_prompt},
                ],
                temperature=cfg["environment"]["simulator_temperature"],
                max_new_tokens=cfg["environment"]["simulator_max_new_tokens"],
            )
            obs_sims.append(scorer.similarity(gen.text, item["next_obs"]))
            fmt = 1.0 if re.search(r"Observation:\s*\[Day\s*\d+", gen.text, re.IGNORECASE) else 0.0
            obs_fmt_ok.append(fmt)

    backend.close()

    return {
        "model_name": model_name,
        "judge_pairwise_acc_pct": round(pairwise_acc * 100, 2),
        "judge_binary_acc_pct": round(binary_acc * 100, 2),
        "judge_json_valid_pct": round(float(np.mean(json_ok)) * 100, 2) if json_ok else 0.0,
        "judge_gpu_hours": judge_tracker.stats.gpu_hours,
        "judge_sec_per_step": round(judge_tracker.stats.wall_time_sec / max(1, len(all_steps)), 3),
        "judge_peak_vram_gb": judge_tracker.stats.peak_vram_gb,
        "sim_obs_fidelity_pct": round(float(np.mean(obs_sims)) * 100, 2) if obs_sims else 0.0,
        "sim_format_valid_pct": round(float(np.mean(obs_fmt_ok)) * 100, 2) if obs_fmt_ok else 0.0,
        "sim_gpu_hours": sim_tracker.stats.gpu_hours,
        "sim_sec_per_step": round(sim_tracker.stats.wall_time_sec / max(1, len(sim_steps)), 3),
        "total_gpu_hours": round(judge_tracker.stats.gpu_hours + sim_tracker.stats.gpu_hours, 6),
        "total_gpu_cost_usd": round(judge_tracker.stats.gpu_cost_usd + sim_tracker.stats.gpu_cost_usd, 4),
    }


def _plot_ablation(df: pd.DataFrame, fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Judge Pairwise Accuracy vs GPU Hours
    axes[0].scatter(df["judge_gpu_hours"], df["judge_pairwise_acc_pct"], s=90, color="#2b5c8f")
    for _, row in df.iterrows():
        axes[0].annotate(row["model_name"], (row["judge_gpu_hours"], row["judge_pairwise_acc_pct"]),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[0].set_xlabel("Judge GPU Hours")
    axes[0].set_ylabel("Pairwise Ordering Accuracy (%)")
    axes[0].set_title("Judge Ablation: Accuracy vs. GPU Hours")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Right: Simulator Fidelity vs GPU Hours
    axes[1].scatter(df["sim_gpu_hours"], df["sim_obs_fidelity_pct"], s=90, color="#2e8b57")
    for _, row in df.iterrows():
        axes[1].annotate(row["model_name"], (row["sim_gpu_hours"], row["sim_obs_fidelity_pct"]),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[1].set_xlabel("Simulator GPU Hours")
    axes[1].set_ylabel("Observation Semantic Fidelity (%)")
    axes[1].set_title("Simulator Ablation: Fidelity vs. GPU Hours")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation Study: Local Judge & Simulator Models")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Local model names from config.yaml")
    parser.add_argument("--steps-per-class", type=int, default=30, help="Positive & negative steps each")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models = args.models or list(cfg["models"]["local"].keys())
    eval_records = load_jsonl(cfg["data"]["eval_path"])
    pos_steps, neg_steps = _collect_eval_steps(eval_records, max_steps_per_class=args.steps_per_class)
    scorer = SemanticScorer(cfg["evaluation"]["embedding_model"])

    out_dir = Path(cfg["project"]["output_dir"]) / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [ablate_model(m, cfg, pos_steps, neg_steps, scorer, out_dir) for m in models]
    df = pd.DataFrame(rows).sort_values("judge_pairwise_acc_pct", ascending=False)

    df.to_csv(out_dir / "judge_simulator_ablation.csv", index=False)
    with open(out_dir / "judge_simulator_ablation.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    fig_path = Path(cfg["project"]["figures_dir"]) / "judge_simulator_ablation.png"
    _plot_ablation(df, fig_path)

    print("\n=== Judge & Simulator Ablation Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved table -> {out_dir / 'judge_simulator_ablation.csv'}")
    print(f"Saved plot  -> {fig_path}")


if __name__ == "__main__":
    main()
