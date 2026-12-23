"""Stage 2a: Monte Carlo Step-Level Reward Estimation (Paper §3.2, Eq. 3-5).

Estimates r_s(s_t, a_t) = (1/N) sum_{i=1}^N r_o(u, e^(i)) by sampling N=5
continuations from the fixed SFT scorer at temperature=1.0, and computes the
Step Reward Estimation Accuracy (Paper §5.3) against ground-truth step_rewards.
"""

from typing import Any, Dict, List

import numpy as np

from src.evaluation.metrics import SemanticScorer, compute_step_reward
from src.models.backends import BaseBackend
from src.utils.data import build_chat_messages


def estimate_step_reward_mc(
    scorer_backend: BaseBackend,
    conversations: List[Dict[str, Any]],
    step_conv_idx: int,
    candidate_action_text: str,
    gold_action_text: str,
    semantic_scorer: SemanticScorer,
    num_samples: int = 5,
    temperature: float = 1.0,
    max_new_tokens: int = 256,
    reward_weights: Dict[str, float] | None = None,
) -> float:
    """Estimate step reward r_s(s_t, a_t) via Monte Carlo sampling (N rollouts).

    When `step_conv_idx` is the final assistant turn (t == n), returns the
    direct step reward without extra rollouts (Eq. 5 in the paper).
    """
    direct = compute_step_reward(
        pred_text=candidate_action_text,
        gold_text=gold_action_text,
        scorer=semantic_scorer,
        weights=reward_weights,
    ).step_reward

    # Check if there is a next assistant turn after step_conv_idx
    remaining_gpt = [
        i for i in range(step_conv_idx + 1, len(conversations))
        if conversations[i]["from"] == "gpt"
    ]
    if not remaining_gpt or num_samples <= 1:
        return direct

    # Build prefix ending with the candidate action + next environment observation
    next_obs_idx = step_conv_idx + 1
    prefix = list(conversations[:step_conv_idx]) + [
        {"from": "gpt", "value": candidate_action_text},
    ]
    if next_obs_idx < len(conversations) and conversations[next_obs_idx]["from"] == "human":
        prefix.append(conversations[next_obs_idx])

    next_gold_text = conversations[remaining_gpt[0]]["value"]
    messages = build_chat_messages(prefix)

    rollout_rewards: List[float] = []
    for _ in range(num_samples):
        gen = scorer_backend.generate(
            messages, temperature=temperature, max_new_tokens=max_new_tokens
        )
        r_next = compute_step_reward(
            pred_text=gen.text,
            gold_text=next_gold_text,
            scorer=semantic_scorer,
            weights=reward_weights,
        ).step_reward
        # Combine immediate action quality and expected continuation outcome
        rollout_rewards.append(0.5 * direct + 0.5 * r_next)

    return float(np.mean(rollout_rewards))
