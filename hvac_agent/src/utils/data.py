"""Dataset loading, ReAct parsing, and prompt formatting for HVAC scheduling."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SYSTEM_PROMPT = """You are an expert HVAC construction scheduling agent.
At each step, you observe the current site status, calendar constraints, float, and any unexpected disruptions.
Your goal is to complete the HVAC activity on time while respecting safety, compliance, and trade interfaces.

Available actions:
1. instruct_crew[instructions]
2. check[document, drawing, register, or status]
3. inspect[site condition, work, or material]
4. call[supplier, subcontractor, or stakeholder]
5. talk_to[site personnel or trade]
6. update_program[schedule update or milestone]
7. request[permit, approval, RFI, or resource]
8. measure[dimension, pressure, temperature, or clearance]
9. wait[reason and duration]
10. adjust[sequence, crew allocation, or method]
11. test[system, pressure, or commissioning check]
12. order[material, equipment, or plant]

Respond strictly in ReAct format:
Thought: <your step-by-step reasoning under current uncertainty>
Action: <action_type>[<specific details>]"""


ACTION_REGEX = re.compile(r"Action:\s*([a-zA-Z_]+)\s*\[(.*?)\]", re.DOTALL)
THOUGHT_REGEX = re.compile(r"Thought:\s*(.*?)(?=\n\s*Action:|$)", re.DOTALL)


@dataclass
class ParsedAction:
    thought: str
    action_type: str
    action_args: str
    format_valid: bool
    raw: str


def parse_react_response(text: str) -> ParsedAction:
    """Extract Thought and Action[args] from a model response."""
    thought_m = THOUGHT_REGEX.search(text or "")
    action_m = ACTION_REGEX.search(text or "")
    thought = thought_m.group(1).strip() if thought_m else ""
    if action_m:
        return ParsedAction(
            thought=thought,
            action_type=action_m.group(1).strip().lower(),
            action_args=action_m.group(2).strip(),
            format_valid=bool(thought),
            raw=text,
        )
    return ParsedAction(
        thought=thought,
        action_type="",
        action_args="",
        format_valid=False,
        raw=text or "",
    )


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load HVAC trajectories from a JSONL file."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples is not None and i >= max_samples:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def filter_expert_trajectories(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return only positive expert trajectories (reward == 1.0) for SFT."""
    return [
        r for r in records
        if r.get("reward", 0.0) >= 1.0 and r.get("meta", {}).get("reward_type") == "positive"
    ]


def build_chat_messages(
    conversations: List[Dict[str, Any]],
    up_to_turn_idx: Optional[int] = None,
    one_shot_example: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Convert ShareGPT-style HVAC conversations into OpenAI/HF chat messages.

    If `up_to_turn_idx` is given, slices `conversations[:up_to_turn_idx]` so the
    last message is the human observation right before the assistant turn to predict.
    """
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if one_shot_example is not None:
        # Include a concise 2-turn excerpt from a positive example as one-shot demo
        demo_turns = one_shot_example["conversations"][:4]
        for idx, turn in enumerate(demo_turns):
            role = "user" if turn["from"] == "human" else "assistant"
            prefix = "[Example]\n" if idx == 0 else ""
            messages.append({"role": role, "content": prefix + turn["value"]})

    sliced = conversations[:up_to_turn_idx] if up_to_turn_idx is not None else conversations
    for turn in sliced:
        role = "user" if turn["from"] == "human" else "assistant"
        messages.append({"role": role, "content": turn["value"]})

    return messages


def extract_prediction_windows(
    record: Dict[str, Any],
    k_actions: int = 4,
) -> Tuple[int, List[Tuple[int, Dict[str, Any]]]]:
    """Select the starting turn for next-k action prediction under uncertainty.

    Prioritizes starting right at the first disruption step (if present in meta)
    so we directly test the agent's ability to predict the next k recovery actions
    under uncertainty. Falls back to the midpoint of the trajectory otherwise.
    Returns (start_conv_idx, list of (conv_idx, gpt_turn) of length <= k_actions).
    """
    convs = record["conversations"]
    gpt_indices = [i for i, c in enumerate(convs) if c["from"] == "gpt"]
    if not gpt_indices:
        return 0, []

    disruption_steps = record.get("meta", {}).get("disruption_steps") or []
    if disruption_steps:
        # disruption_steps are 1-indexed step numbers
        start_step = max(0, min(disruption_steps[0] - 1, max(0, len(gpt_indices) - k_actions)))
    else:
        start_step = max(0, (len(gpt_indices) - k_actions) // 2)

    selected = [(idx, convs[idx]) for idx in gpt_indices[start_step : start_step + k_actions]]
    return selected[0][0], selected
