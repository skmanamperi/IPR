"""Unified evaluator ensuring identical testing settings across ICL, SFT, and IPR."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from src.evaluation.metrics import (
    SemanticScorer,
    compute_outcome_reward,
    compute_step_reward,
)
from src.models.backends import BaseBackend
from src.utils.data import (
    build_chat_messages,
    extract_prediction_windows,
    filter_expert_trajectories,
    load_jsonl,
)
from src.utils.tracker import ExperimentTracker


def evaluate_model(
    backend: BaseBackend,
    model_name: str,
    stage: str,
    cfg: Dict[str, Any],
    k_actions: Optional[int] = None,
    split: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate any model (ICL, SFT, IPR, or GPT-5.x) under identical settings.

    For each test trajectory, selects the next `k_actions` (default 4, user-extendable)
    starting at the first disruption step (if present) and evaluates:
      1. Average Outcome Reward (Paper Table 2)
      2. Average Step Reward (Paper Fig. 4 / §5.4)
      3. Next-k Action-Type Accuracy
      4. Argument Semantic Similarity
      5. ReAct Format Compliance Rate
    """
    eval_cfg = cfg["evaluation"]
    k = k_actions if k_actions is not None else eval_cfg["k_actions"]
    use_split = split or eval_cfg["split"]
    limit = max_samples if max_samples is not None else eval_cfg.get("max_samples")

    data_path = cfg["data"]["test_path"] if use_split == "test" else cfg["data"]["eval_path"]
    records = load_jsonl(data_path, max_samples=limit)

    one_shot_ex = None
    if eval_cfg.get("one_shot", True):
        train_pos = filter_expert_trajectories(load_jsonl(cfg["data"]["train_path"], max_samples=20))
        one_shot_ex = train_pos[0] if train_pos else None

    scorer = SemanticScorer(eval_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
    weights = eval_cfg.get("reward_weights")
    out_dir = Path(cfg["project"]["output_dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{stage}_{model_name.replace('/', '_')}_k{k}_{use_split}"
    preds_path = out_dir / f"{run_name}_preds.jsonl"

    # Resume from existing predictions if a previous run was interrupted
    completed_ids = set()
    outcome_rewards: List[float] = []
    step_rewards: List[float] = []
    action_type_accs: List[float] = []
    arg_sims: List[float] = []
    format_rates: List[float] = []
    detailed_preds: List[Dict[str, Any]] = []
    if preds_path.exists():
        for prev in load_jsonl(str(preds_path)):
            completed_ids.add(prev["task_id"])
            detailed_preds.append(prev)
            outcome_rewards.append(float(prev["outcome_reward"]))
            for s in prev.get("steps", []):
                step_rewards.append(float(s["step_reward"]))
                action_type_accs.append(float(s["action_type_match"]))
                arg_sims.append(float(s["arg_similarity"]))
                format_rates.append(1.0 if float(s["step_reward"]) > 0 or s.get("format_valid", 1.0) else 0.0)
        if completed_ids:
            print(f"[Resume] Loaded {len(completed_ids)} completed tasks from {preds_path}")

    with ExperimentTracker(
        run_name=run_name,
        model_name=model_name,
        stage=stage,
        output_dir=str(out_dir),
        gpu_hourly_rate_usd=cfg["cost"]["gpu_hourly_rate_usd"],
        api_pricing=cfg["cost"]["openai_pricing_per_1m_tokens"],
    ) as tracker:
        with open(preds_path, "a", encoding="utf-8") as pred_f:
            for rec in tqdm(records, desc=f"Eval {run_name}"):
                if rec["task_id"] in completed_ids:
                    continue
                _, window = extract_prediction_windows(rec, k_actions=k)
                if not window:
                    continue

                traj_steps = []
                step_logs = []
                for conv_idx, gold_turn in window:
                    messages = build_chat_messages(
                        rec["conversations"],
                        up_to_turn_idx=conv_idx,
                        one_shot_example=one_shot_ex,
                    )
                    gen = backend.generate(
                        messages,
                        temperature=eval_cfg["temperature"],
                        max_new_tokens=eval_cfg["max_new_tokens"],
                    )
                    tracker.add_tokens(gen.prompt_tokens, gen.completion_tokens)

                    res = compute_step_reward(
                        pred_text=gen.text,
                        gold_text=gold_turn["value"],
                        scorer=scorer,
                        weights=weights,
                        gold_step_reward=float(gold_turn.get("step_reward", 1.0)),
                    )
                    traj_steps.append(res)
                    step_rewards.append(res.step_reward)
                    action_type_accs.append(res.action_type_match)
                    arg_sims.append(res.arg_similarity)
                    format_rates.append(res.format_valid)
                    step_logs.append({
                        "conv_idx": conv_idx,
                        "prediction": gen.text,
                        "gold": gold_turn["value"],
                        "step_reward": round(res.step_reward, 4),
                        "action_type_match": res.action_type_match,
                        "arg_similarity": round(res.arg_similarity, 4),
                        "format_valid": res.format_valid,
                    })

                out_r = compute_outcome_reward(traj_steps)
                outcome_rewards.append(out_r)
                row = {
                    "task_id": rec["task_id"],
                    "reward_type": rec.get("meta", {}).get("reward_type"),
                    "outcome_reward": round(out_r, 4),
                    "steps": step_logs,
                }
                detailed_preds.append(row)
                pred_f.write(json.dumps(row) + "\n")
                pred_f.flush()

    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "stage": stage,
        "split": use_split,
        "k_actions": k,
        "num_trajectories": len(outcome_rewards),
        "avg_step_reward": round(float(np.mean(step_rewards)) * 100, 2) if step_rewards else 0.0,
        "avg_outcome_reward": round(float(np.mean(outcome_rewards)) * 100, 2) if outcome_rewards else 0.0,
        "action_type_accuracy": round(float(np.mean(action_type_accs)) * 100, 2) if action_type_accs else 0.0,
        "arg_semantic_similarity": round(float(np.mean(arg_sims)) * 100, 2) if arg_sims else 0.0,
        "format_valid_rate": round(float(np.mean(format_rates)) * 100, 2) if format_rates else 0.0,
        "gpu_hours": tracker.stats.gpu_hours,
        "api_cost_usd": tracker.stats.api_cost_usd,
        "total_cost_usd": tracker.stats.total_cost_usd,
    }

    with open(out_dir / f"{run_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
