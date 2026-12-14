"""Structured driving actions and a robust parser for model output."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# highway-env DiscreteMetaAction indices
META_ACTIONS = {"LANE_LEFT": 0, "IDLE": 1, "LANE_RIGHT": 2, "FASTER": 3, "SLOWER": 4}

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "meta_action": {"type": "string", "enum": list(META_ACTIONS)},
        "reasoning": {"type": "string", "description": "one short sentence"},
    },
    "required": ["meta_action", "reasoning"],
}


@dataclass
class DrivingAction:
    meta_action: str
    reasoning: str = ""
    valid: bool = True                      # False if the model output had to be repaired
    raw: str = field(default="", repr=False)

    @property
    def index(self) -> int:
        return META_ACTIONS[self.meta_action]


_SYNONYMS = {
    "KEEP_LANE": "IDLE", "KEEP": "IDLE", "MAINTAIN": "IDLE", "CRUISE": "IDLE",
    "LEFT": "LANE_LEFT", "CHANGE_LEFT": "LANE_LEFT", "LANE_CHANGE_LEFT": "LANE_LEFT",
    "RIGHT": "LANE_RIGHT", "CHANGE_RIGHT": "LANE_RIGHT", "LANE_CHANGE_RIGHT": "LANE_RIGHT",
    "ACCELERATE": "FASTER", "SPEED_UP": "FASTER",
    "DECELERATE": "SLOWER", "BRAKE": "SLOWER", "SLOW_DOWN": "SLOWER",
}


def _normalise(name: str) -> str | None:
    key = re.sub(r"[^A-Z_]", "", name.strip().upper().replace(" ", "_").replace("-", "_"))
    if key in META_ACTIONS:
        return key
    return _SYNONYMS.get(key)


def parse_action(text: str) -> DrivingAction:
    """Parse a model reply into a DrivingAction.

    Accepts plain JSON, JSON inside markdown fences or surrounded by prose, and common synonyms.
    Anything unusable falls back to IDLE (keep lane, keep speed) with valid=False.
    """
    candidates = re.findall(r"\{.*?\}", text or "", flags=re.DOTALL)
    for blob in candidates:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "meta_action" in data:
            name = _normalise(str(data["meta_action"]))
            if name:
                return DrivingAction(name, str(data.get("reasoning", ""))[:300], True, text)
    # Last resort: a bare action word somewhere in the reply.
    for word in re.findall(r"[A-Za-z_]+", text or ""):
        name = _normalise(word)
        if name and len(word) > 3:
            return DrivingAction(name, "parsed from free text", False, text)
    return DrivingAction("IDLE", "unparseable model output", False, text)
