"""Publication-ready plots: loss curves, model comparisons, and GPU/cost charts."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curve(loss_jsonl_path: str, title: str, out_path: str) -> str:
    """Plot train & eval loss curves from an ExperimentTracker *_loss.jsonl file."""
    steps, train_l, eval_steps, eval_l = [], [], [], []
    with open(loss_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("train_loss") is not None:
                steps.append(row["step"])
                train_l.append(row["train_loss"])
            if row.get("eval_loss") is not None:
                eval_steps.append(row["step"])
                eval_l.append(row["eval_loss"])

    plt.figure(figsize=(8, 4.5))
    if steps:
        plt.plot(steps, train_l, label="Train Loss", linewidth=2, color="#1f77b4")
    if eval_steps:
        plt.plot(eval_steps, eval_l, label="Eval Loss", linewidth=2, marker="o", color="#ff7f0e")
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
    return out_path


def plot_model_comparison(summaries: List[Dict], out_path: str) -> str:
    """Grouped bar chart comparing Avg Outcome Reward, Avg Step Reward, and Action Accuracy."""
    labels = [f"{s['stage']}\n{s['model_name']}" for s in summaries]
    outcome = [s["avg_outcome_reward"] for s in summaries]
    step_r = [s["avg_step_reward"] for s in summaries]
    act_acc = [s["action_type_accuracy"] for s in summaries]

    x = np.arange(len(labels))
    w = 0.25
    plt.figure(figsize=(max(8, len(labels) * 1.6), 5))
    plt.bar(x - w, outcome, w, label="Avg Outcome Reward (%)", color="#2b5c8f")
    plt.bar(x, step_r, w, label="Avg Step Reward (%)", color="#4c9f70")
    plt.bar(x + w, act_acc, w, label="Action-Type Acc (%)", color="#e07a5f")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.ylabel("Score (%)")
    plt.ylim(0, 105)
    plt.title("HVAC Construction Scheduling — Model & Stage Comparison (Same Test Settings)")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
    return out_path
