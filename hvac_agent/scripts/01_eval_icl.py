"""CLI Script 01: Evaluate all candidate base models (local + GPT-5.x) via ICL."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import evaluate_model
from src.models.backends import create_backend
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: ICL Base Model Selection")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Subset of model names to evaluate")
    parser.add_argument("--k-actions", type=int, default=None, help="Next-k actions to predict (default from config)")
    parser.add_argument("--split", type=str, default=None, choices=["eval", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    candidates = args.models or (
        list(cfg["models"]["local"].keys()) + list(cfg["models"].get("openai", []))
    )

    results = []
    for name in candidates:
        print(f"\n=== Evaluating ICL baseline: {name} ===")
        backend = create_backend(name, cfg)
        try:
            summary = evaluate_model(
                backend=backend,
                model_name=name,
                stage="icl",
                cfg=cfg,
                k_actions=args.k_actions,
                split=args.split,
                max_samples=args.max_samples,
            )
            results.append(summary)
            print(summary)
        finally:
            backend.close()

    results.sort(key=lambda x: x["avg_step_reward"], reverse=True)
    print("\n=== ICL Ranking (Primary: Dense Step Reward | Secondary: Binary Outcome) ===")
    for r in results:
        print(
            f"  {r['model_name']:24s} | DenseStep: {r['avg_step_reward']:5.2f}% | "
            f"BinaryOutcome: {r['avg_outcome_reward']:5.2f}% | ActAcc: {r['action_type_accuracy']:5.2f}% | "
            f"Cost: ${r['total_cost_usd']:.4f}"
        )


if __name__ == "__main__":
    main()
