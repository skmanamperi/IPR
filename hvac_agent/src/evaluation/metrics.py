"""IPR-aligned step reward, outcome reward, and next-k action accuracy metrics.

Two-tier evaluation design:
- Tier 1 (Primary, Zero-Weight Multiplicative — WebShop Eq. 11 analog):
    r_s(s_t, a_t) = 1[format_valid] * 1[action_type_match] * CosSim(args_pred, args_gold)
  Eliminates arbitrary hand-picked weights and prevents reward hacking.
- Tier 2 (Optional Zero-Cost Local LLM Rubric Judge): see `src/evaluation/llm_judge.py`.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.data import ParsedAction, parse_react_response


class SemanticScorer:
    """Computes cosine similarity between predicted and gold action arguments.

    Uses sentence-transformers if available, with a fast token-F1 fallback so
    evaluation never crashes in offline environments.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
        except Exception:
            self._model = None

    def similarity(self, pred_args: str, gold_args: str) -> float:
        if not pred_args or not gold_args:
            return 0.0
        if self._model is not None:
            embs = self._model.encode([pred_args, gold_args], normalize_embeddings=True)
            return float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))
        p_toks = set(pred_args.lower().split())
        g_toks = set(gold_args.lower().split())
        if not p_toks or not g_toks:
            return 0.0
        inter = len(p_toks & g_toks)
        prec = inter / len(p_toks)
        rec = inter / len(g_toks)
        return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


@dataclass
class StepEvalResult:
    action_type_match: float
    arg_similarity: float
    format_valid: float
    step_reward: float  # Zero-weight multiplicative r_s(s_t, a_t) in [0, 1]


def compute_step_reward(
    pred_text: str,
    gold_text: str,
    scorer: SemanticScorer,
    weights: Optional[Dict[str, float]] = None,  # kept for backward compatibility; unused in multiplicative mode
    gold_step_reward: float = 1.0,
) -> StepEvalResult:
    """Compute zero-weight multiplicative step reward (WebShop Eq. 11 analog).

    On positive expert steps (gold_step_reward >= 0.5):
        r_s = 1[format_valid] * 1[action_type_match] * CosSim(args_pred, args_gold)
    On known error steps (gold_step_reward < 0.5, i.e., neg_step):
        r_s = 1[format_valid] * (1 - 1[action_type_match])
        (rewards avoiding the known erroneous action type while keeping valid format).
    """
    pred: ParsedAction = parse_react_response(pred_text)
    gold: ParsedAction = parse_react_response(gold_text)

    type_match = 1.0 if (pred.action_type and pred.action_type == gold.action_type) else 0.0
    arg_sim = scorer.similarity(pred.action_args, gold.action_args)
    fmt_ok = 1.0 if pred.format_valid else 0.0

    if gold_step_reward < 0.5:
        step_reward = float(fmt_ok * (1.0 - type_match))
    else:
        step_reward = float(np.clip(fmt_ok * type_match * arg_sim, 0.0, 1.0))

    return StepEvalResult(
        action_type_match=type_match,
        arg_similarity=arg_sim,
        format_valid=fmt_ok,
        step_reward=step_reward,
    )


def compute_outcome_reward(
    step_results: List[StepEvalResult],
    step_pass_threshold: float = 0.5,
) -> float:
    """Binary trajectory-level outcome reward r_o(u, e_n) in {0.0, 1.0} (IPR paper).

    Returns 1.0 if and only if ALL steps in the horizon are correct
    (step_reward >= step_pass_threshold, which already requires valid format
    and correct action type) so the sequence completes successfully; otherwise 0.0.
    """
    if not step_results:
        return 0.0
    all_correct = all(s.step_reward >= step_pass_threshold for s in step_results)
    return 1.0 if all_correct else 0.0


def compute_step_reward_estimation_accuracy(
    pairs: List[Tuple[float, float, float, float]],
) -> float:
    """Paper Section 5.3 metric: ratio of contrastive pairs whose estimated
    step-reward ordering (est_w > est_l) agrees with ground-truth (gt_w > gt_l).
    Each tuple is (est_w, est_l, gt_w, gt_l).
    """
    if not pairs:
        return 0.0
    correct = sum(
        1 for est_w, est_l, gt_w, gt_l in pairs
        if (est_w > est_l and gt_w > gt_l) or (est_w < est_l and gt_w < gt_l)
    )
    return correct / len(pairs)
