"""Future integration adapter for Oracle Primavera P6 (XER / XML / JSON).

Maps HVAC scheduling trajectories and predicted next-k recovery actions to/from
Primavera P6 activity records so the IPR agent can be plugged into live P6 schedules.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class P6ActivityRecord:
    task_code: str
    task_name: str
    calendar_name: str
    planned_duration_days: int
    total_float_days: int
    actual_finish_day: int
    wbs_zone: str
    predecessors: List[str] = field(default_factory=list)
    successors: List[str] = field(default_factory=list)
    predicted_next_k_actions: List[Dict[str, str]] = field(default_factory=list)


def trajectory_to_p6_record(
    record: Dict[str, Any],
    predicted_actions: List[Dict[str, str]] | None = None,
) -> P6ActivityRecord:
    """Convert an HVAC dataset trajectory + agent predictions into a P6-ready schema."""
    meta = record.get("meta", {})
    return P6ActivityRecord(
        task_code=meta.get("activity", record.get("task_id", "HVAC-00")),
        task_name=record.get("task_instruction", ""),
        calendar_name=meta.get("calendar", "site_5d"),
        planned_duration_days=int(meta.get("planned_finish_day", 1)),
        total_float_days=int(meta.get("float_days", 0)),
        actual_finish_day=int(meta.get("actual_finish_day", meta.get("planned_finish_day", 1))),
        wbs_zone=meta.get("zone", "General"),
        predicted_next_k_actions=predicted_actions or [],
    )


def export_p6_json(records: List[P6ActivityRecord], out_path: str) -> str:
    """Export P6-compatible JSON payload (ready for P6 Web Services / XER converter)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)
    return str(path)
