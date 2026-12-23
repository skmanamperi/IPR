"""Gantt chart visualization comparing planned vs. actual/recovered HVAC schedules."""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def plot_schedule_gantt(activities: List[Dict], out_path: str, title: str = "HVAC Schedule — Planned vs. Actual") -> str:
    """Render a simple Gantt chart for P6/HVAC activity records.

    Each dict in `activities` should contain:
      - task_code (str)
      - planned_duration_days (int)
      - total_float_days (int)
      - actual_finish_day (int)
    """
    fig, ax = plt.subplots(figsize=(9, max(3.5, len(activities) * 0.6)))
    y_pos = range(len(activities))

    for i, act in enumerate(activities):
        planned = act.get("planned_duration_days", 1)
        flt = act.get("total_float_days", 0)
        actual = act.get("actual_finish_day", planned)
        ax.barh(i + 0.15, planned, height=0.28, color="#4a90d9", label="Planned" if i == 0 else "")
        if flt > 0:
            ax.barh(i + 0.15, flt, left=planned, height=0.28, color="#b8d4f0", hatch="//", label="Float" if i == 0 else "")
        color_act = "#2e8b57" if actual <= planned + flt else "#d9534f"
        ax.barh(i - 0.15, actual, height=0.28, color=color_act, label="Actual / Recovered" if i == 0 else "")

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([a.get("task_code", f"Act-{i}") for i, a in enumerate(activities)])
    ax.set_xlabel("Project Days")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
    return out_path
