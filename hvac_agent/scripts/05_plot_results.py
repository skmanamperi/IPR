"""CLI Script 05: Generate loss curves and model comparison figures from outputs/."""

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config
from src.visualization.plots import plot_loss_curve, plot_model_comparison


def main() -> None:
    cfg = load_config()
    out_dir = Path(cfg["project"]["output_dir"])
    fig_dir = Path(cfg["project"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Plot all evaluation summaries together
    summary_files = sorted(glob.glob(str(out_dir / "eval" / "*_summary.json")))
    if summary_files:
        summaries = [json.load(open(p, encoding="utf-8")) for p in summary_files]
        out_fig = plot_model_comparison(summaries, str(fig_dir / "model_comparison.png"))
        print(f"Saved model comparison chart -> {out_fig}")

    # 2. Plot all train/eval loss curves (SFT + IPR iterations)
    loss_files = sorted(glob.glob(str(out_dir / "**" / "*_loss.jsonl"), recursive=True))
    for lf in loss_files:
        stem = Path(lf).stem
        out_fig = plot_loss_curve(lf, title=f"Loss Curve — {stem}", out_path=str(fig_dir / f"{stem}.png"))
        print(f"Saved loss curve -> {out_fig}")


if __name__ == "__main__":
    main()
