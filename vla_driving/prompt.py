"""Prompt construction for a vision-language model."""
from __future__ import annotations

import base64
import io
import json

import numpy as np
from PIL import Image

from .actions import ACTION_SCHEMA

SYSTEM_PROMPT = (
    "You are the decision module of an automated car on a multi-lane highway. "
    "You receive a bird's-eye camera frame (the ego car is the green vehicle, traffic drives left to "
    "right, lane 0 is the top lane) and a driving instruction from the passenger. "
    "Choose ONE high-level action for the next second:\n"
    "LANE_LEFT: change one lane up (towards lane 0)\n"
    "LANE_RIGHT: change one lane down\n"
    "FASTER / SLOWER: change target speed by one step\n"
    "IDLE: keep lane and speed\n"
    "Follow the instruction, but never at the cost of safety. "
    "Reply with JSON only, matching this schema: " + json.dumps(ACTION_SCHEMA)
)


def encode_frame(frame: np.ndarray, max_width: int = 768) -> str:
    """RGB uint8 array -> base64 PNG data URL."""
    img = Image.fromarray(frame)
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(frame: np.ndarray, instruction: str, history: list[str] | None = None) -> list[dict]:
    text = f"Instruction: {instruction}"
    if history:
        text += "\nYour previous actions (oldest first): " + ", ".join(history[-5:])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": encode_frame(frame)}},
            ],
        },
    ]
