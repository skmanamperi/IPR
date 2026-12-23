"""Tier 2 Evaluation: Zero-Cost Local LLM Rubric Judge for Construction Scheduling.

Evaluates whether a predicted action validly handles site disruptions, safety/compliance,
and schedule/float constraints — handling the fact that multiple valid recovery actions
exist in construction scheduling. Uses a local HF model ($0 API cost).
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict

from src.models.backends import BaseBackend


JUDGE_SYSTEM_PROMPT = """You are a senior HVAC construction scheduling reviewer.
Score the agent's proposed Thought + Action against the current site observation and constraints.
Return ONLY a JSON object with three binary (0 or 1) keys and a brief reason:
{
  "disruption_addressed": 0 or 1,
  "safety_and_compliance": 0 or 1,
  "schedule_feasibility": 0 or 1,
  "reason": "<one short sentence>"
}"""


@dataclass
class JudgeVerdict:
    disruption_addressed: int
    safety_and_compliance: int
    schedule_feasibility: int
    rubric_score: float  # Average in [0, 1]
    reason: str


class LocalRubricJudge:
    """Zero-cost local LLM judge (e.g., mistral-7b-instruct when agent is qwen2.5-7b)."""

    def __init__(self, backend: BaseBackend):
        self.backend = backend

    def score_step(
        self,
        task_instruction: str,
        latest_observation: str,
        predicted_response: str,
        compliance_point: str = "",
        safety_practice: str = "",
    ) -> JudgeVerdict:
        user_msg = (
            f"Task: {task_instruction}\n"
            f"Safety practice: {safety_practice or 'Standard site safety'}\n"
            f"Compliance requirement: {compliance_point or 'Standard HVAC codes'}\n\n"
            f"Current site observation:\n{latest_observation}\n\n"
            f"Agent's proposed response:\n{predicted_response}\n\n"
            "Return JSON only."
        )
        gen = self.backend.generate(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_new_tokens=160,
        )
        return self._parse_verdict(gen.text)

    @staticmethod
    def _parse_verdict(text: str) -> JudgeVerdict:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                data: Dict[str, Any] = json.loads(m.group(0))
                d = int(bool(data.get("disruption_addressed", 0)))
                s = int(bool(data.get("safety_and_compliance", 0)))
                f = int(bool(data.get("schedule_feasibility", 0)))
                return JudgeVerdict(
                    disruption_addressed=d,
                    safety_and_compliance=s,
                    schedule_feasibility=f,
                    rubric_score=round((d + s + f) / 3.0, 4),
                    reason=str(data.get("reason", "")),
                )
            except Exception:
                pass
        return JudgeVerdict(0, 0, 0, 0.0, "Failed to parse judge JSON")
