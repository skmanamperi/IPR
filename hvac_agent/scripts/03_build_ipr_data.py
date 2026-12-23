"""CLI Script 03: Build IPR Monte Carlo step-level + outcome contrastive pairs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.backends import create_backend
from src.training.preference_builder import build_step_contrastive_pairs
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Build IPR Contrastive Pairs")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--policy-adapter", type=str, required=True)
    parser.add_argument("--scorer-adapter", type=str, required=True, help="Fixed SFT adapter")
    parser.add_argument("--iteration", type=int, default=1)
    parser.add_argument("--max-trajectories", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = args.model or cfg["models"]["selected_base_model"]

    policy = create_backend(model_name, cfg, adapter_path=args.policy_adapter)
    scorer = (
        policy
        if args.policy_adapter == args.scorer_adapter
        else create_backend(model_name, cfg, adapter_path=args.scorer_adapter)
    )
    try:
        build_step_contrastive_pairs(
            policy_backend=policy,
            scorer_backend=scorer,
            cfg=cfg,
            iteration=args.iteration,
            max_trajectories=args.max_trajectories,
        )
    finally:
        policy.close()
        if scorer is not policy:
            scorer.close()


if __name__ == "__main__":
    main()
