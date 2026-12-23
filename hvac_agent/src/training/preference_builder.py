"""Stage 2b: Construct Outcome-Level (D_t) and Step-Level (D_s) Contrastive Pairs.

Mirrors Paper §3.3 ("Step-wise Trajectory Construction"):
- Outcome pairs D_t = {(u, e_n^w, e_m^l)} comparing positive vs. negative trajectories.
- Step pairs D_s = {(e_{t-1}, e_{t:n}^w, e_{t:m}^l)} where the agent's explored action
  a_hat_t has step reward lower than expert a_t by margin > tau.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from src.evaluation.metrics import SemanticScorer
from src.models.backends import BaseBackend
from src.training.reward_estimator import estimate_step_reward_mc
from src.utils.data import build_chat_messages, filter_expert_trajectories, load_jsonl


def _format_prompt_str(messages: List[Dict[str, str]]) -> str:
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)


def build_offline_outcome_pairs(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build outcome-level contrastive pairs D_t from positive vs. neg_outcome tasks
    matching on activity type so DPO contrasts valid vs. failed schedules.
    """
    pos_by_act: Dict[str, List[Dict[str, Any]]] = {}
    neg_by_act: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        act = r.get("meta", {}).get("activity", "HVAC")
        rt = r.get("meta", {}).get("reward_type")
        if rt == "positive":
            pos_by_act.setdefault(act, []).append(r)
        elif rt == "neg_outcome":
            neg_by_act.setdefault(act, []).append(r)

    pairs: List[Dict[str, Any]] = []
    for act, negs in neg_by_act.items():
        poss = pos_by_act.get(act, [])
        if not poss:
            continue
        for i, neg in enumerate(negs):
            pos = poss[i % len(poss)]
            prompt_msgs = build_chat_messages(pos["conversations"], up_to_turn_idx=1)
            chosen_resp = "\n".join(
                c["value"] for c in pos["conversations"][1:] if c["from"] == "gpt"
            )
            rejected_resp = "\n".join(
                c["value"] for c in neg["conversations"][1:] if c["from"] == "gpt"
            )
            pairs.append({
                "pair_type": "outcome",
                "task_id": pos["task_id"],
                "prompt": _format_prompt_str(prompt_msgs),
                "chosen": chosen_resp,
                "rejected": rejected_resp,
                "reward_w": 1.0,
                "reward_l": 0.0,
            })
    return pairs


def build_step_contrastive_pairs(
    policy_backend: BaseBackend,
    scorer_backend: BaseBackend,
    cfg: Dict[str, Any],
    iteration: int = 1,
    max_trajectories: Optional[int] = 100,
) -> str:
    """Explore along expert trajectories with the current policy, score with MC,
    and save combined D_t + D_s contrastive dataset for IPR training.
    """
    ipr_cfg = cfg["ipr"]
    tau = float(ipr_cfg["reward_threshold_tau"])
    n_mc = int(ipr_cfg["mc_num_samples"])
    mc_temp = float(ipr_cfg["mc_temperature"])
    max_toks = int(cfg["evaluation"]["max_new_tokens"])

    all_train = load_jsonl(cfg["data"]["train_path"])
    outcome_pairs = build_offline_outcome_pairs(all_train)

    expert_records = filter_expert_trajectories(all_train)
    if max_trajectories is not None:
        expert_records = expert_records[:max_trajectories]

    sem_scorer = SemanticScorer(cfg["evaluation"]["embedding_model"])
    weights = cfg["evaluation"]["reward_weights"]

    step_pairs: List[Dict[str, Any]] = []
    for rec in tqdm(expert_records, desc=f"IPR Iter {iteration} MC Exploration"):
        convs = rec["conversations"]
        gpt_indices = [i for i, c in enumerate(convs) if c["from"] == "gpt"]
        # Focus exploration on disruption steps (or every 3rd step) for efficiency
        disruption_steps = rec.get("meta", {}).get("disruption_steps") or []
        target_positions = set(
            min(len(gpt_indices) - 1, max(0, s - 1)) for s in disruption_steps
        )
        if not target_positions:
            target_positions = set(range(0, len(gpt_indices), max(1, len(gpt_indices) // 3)))

        for pos in sorted(target_positions):
            conv_idx = gpt_indices[pos]
            gold_text = convs[conv_idx]["value"]
            prompt_msgs = build_chat_messages(convs, up_to_turn_idx=conv_idx)

            # Paper §4.1: base agent explores at temperature = 0
            gen = policy_backend.generate(prompt_msgs, temperature=0.0, max_new_tokens=max_toks)
            cand_text = gen.text

            r_expert = estimate_step_reward_mc(
                scorer_backend, convs, conv_idx, gold_text, gold_text,
                sem_scorer, num_samples=n_mc, temperature=mc_temp,
                max_new_tokens=max_toks, reward_weights=weights,
            )
            r_cand = estimate_step_reward_mc(
                scorer_backend, convs, conv_idx, cand_text, gold_text,
                sem_scorer, num_samples=n_mc, temperature=mc_temp,
                max_new_tokens=max_toks, reward_weights=weights,
            )

            # Paper §3.3: keep contrastive pair if r_s(s_t, a_t) - r_s(s_t, a_hat_t) > tau
            if (r_expert - r_cand) > tau:
                step_pairs.append({
                    "pair_type": "step",
                    "task_id": rec["task_id"],
                    "step_idx": pos + 1,
                    "prompt": _format_prompt_str(prompt_msgs),
                    "chosen": gold_text,
                    "rejected": cand_text,
                    "reward_w": round(r_expert, 4),
                    "reward_l": round(r_cand, 4),
                })

    out_dir = Path(cfg["project"]["output_dir"]) / "ipr_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"iter_{iteration}_pairs.jsonl"
    combined = outcome_pairs + step_pairs
    with open(out_path, "w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row) + "\n")

    print(
        f"[IPR Iter {iteration}] Saved {len(outcome_pairs)} outcome pairs + "
        f"{len(step_pairs)} step pairs -> {out_path}"
    )
    return str(out_path)
