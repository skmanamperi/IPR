"""CLI Script 02: Train SFT base agent on expert HVAC trajectories and evaluate."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluator import evaluate_model
from src.models.backends import create_backend
from src.training.sft_trainer import run_sft
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: SFT Training & Evaluation")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default=None, help="Override selected_base_model")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = args.model or cfg["models"]["selected_base_model"]
    adapter_path = run_sft(cfg, model_name=model_name)
    print(f"SFT adapter saved to: {adapter_path}")

    if not args.skip_eval:
        backend = create_backend(model_name, cfg, adapter_path=adapter_path)
        try:
            summary = evaluate_model(backend, model_name=model_name, stage="sft", cfg=cfg)
            print("SFT Evaluation:", summary)
        finally:
            backend.close()


if __name__ == "__main__":
    main()
