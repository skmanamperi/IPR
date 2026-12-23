"""CLI Script 04: Run one IPR Mixture Trajectory Optimization iteration and evaluate."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import evaluate_model
from src.models.backends import create_backend
from src.training.ipr_trainer import run_ipr_iteration
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: IPR Mixture Trajectory Optimization")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--prev-adapter", type=str, required=True)
    parser.add_argument("--pairs-path", type=str, required=True)
    parser.add_argument("--iteration", type=int, default=1)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = args.model or cfg["models"]["selected_base_model"]

    new_adapter = run_ipr_iteration(
        cfg=cfg,
        base_model_name=model_name,
        prev_adapter_path=args.prev_adapter,
        pairs_jsonl_path=args.pairs_path,
        iteration=args.iteration,
    )
    print(f"IPR iter {args.iteration} adapter saved to: {new_adapter}")

    if not args.skip_eval:
        backend = create_backend(model_name, cfg, adapter_path=new_adapter)
        try:
            summary = evaluate_model(
                backend, model_name=model_name, stage=f"ipr_iter_{args.iteration}", cfg=cfg
            )
            print(f"IPR Iter {args.iteration} Evaluation:", summary)
        finally:
            backend.close()


if __name__ == "__main__":
    main()
