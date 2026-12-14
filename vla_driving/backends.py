"""Decision backends: a real vision-language model behind an OpenAI-compatible API, a scripted
stand-in for offline tests, and a wrapper that injects model errors."""
from __future__ import annotations

import json
import random
import urllib.request
from typing import Protocol

import numpy as np

from .instructions import Intent, parse_intent
from .prompt import build_messages
from .scene import SceneState


class Backend(Protocol):
    name: str

    def decide(self, frame: np.ndarray, instruction: str, scene: SceneState, history: list[str]) -> str:
        """Return the raw model reply (expected to contain the action JSON)."""


class OpenAICompatibleBackend:
    """Any server speaking the OpenAI chat-completions API with image inputs: vLLM or SGLang serving
    Qwen2.5-VL or LLaVA, Ollama (`/v1`), LM Studio, or a hosted API.

    Example (local, open weights):
        vllm serve Qwen/Qwen2.5-VL-7B-Instruct
        OpenAICompatibleBackend("http://localhost:8000/v1", "Qwen/Qwen2.5-VL-7B-Instruct")
    """

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 30.0,
                 temperature: float = 0.0, json_mode: bool = True):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.json_mode = json_mode
        self.name = f"VLM ({model})"

    def build_request(self, frame, instruction, history) -> urllib.request.Request:
        body = {
            "model": self.model,
            "messages": build_messages(frame, instruction, history),
            "temperature": self.temperature,
            "max_tokens": 120,
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return urllib.request.Request(f"{self.base_url}/chat/completions",
                                      data=json.dumps(body).encode(), headers=headers, method="POST")

    def decide(self, frame, instruction, scene, history) -> str:
        req = self.build_request(frame, instruction, history)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


class ScriptedBackend:
    """Deterministic stand-in for a well-behaved model, used for CI and as an upper baseline.

    It parses the instruction into an intent and decides from the scene state (which a real model
    would have to infer from the image). It keeps a distance to the car ahead but does not check
    gaps before changing lanes: that is left to the shield.
    """

    name = "scripted"

    def __init__(self, target_speed_tolerance: float = 1.5):
        self.tol = target_speed_tolerance

    def decide(self, frame, instruction, scene, history) -> str:
        intent = parse_intent(instruction)
        own = scene.lanes[scene.ego_lane]
        action, why = "IDLE", "keep lane"

        if intent.kind == "lane":
            target = intent.lane if intent.lane is not None else scene.rightmost
            target = min(max(target, 0), scene.rightmost)
            if scene.ego_lane > target:
                action, why = "LANE_LEFT", f"move towards lane {target}"
            elif scene.ego_lane < target:
                action, why = "LANE_RIGHT", f"move towards lane {target}"
            elif own.front.gap > 40:
                action, why = "FASTER", "lane reached, road ahead is clear"
        elif intent.kind == "speed":
            if scene.ego_speed < intent.speed - self.tol:
                action, why = "FASTER", f"below {intent.speed:.0f} m/s"
            elif scene.ego_speed > intent.speed + self.tol:
                action, why = "SLOWER", f"above {intent.speed:.0f} m/s"
        elif intent.kind == "overtake":
            if own.front.gap < 40:
                left = scene.ego_lane - 1
                right = scene.ego_lane + 1
                if left >= 0:
                    action, why = "LANE_LEFT", "pass the slower vehicle on the left"
                elif right < scene.n_lanes:
                    action, why = "LANE_RIGHT", "left-most lane, pass on the right"
            else:
                action, why = "FASTER", "close the gap to overtake"
        # Basic car-following sense a capable model shows: do not drive into the car ahead.
        closing = -own.front.rel_speed
        if action in ("IDLE", "FASTER") and own.front.gap < 25 and closing > 0:
            action, why = "SLOWER", "slower vehicle close ahead"
        return json.dumps({"meta_action": action, "reasoning": why})


class NoisyBackend:
    """Wraps a backend and reproduces typical model failures at a given rate: a wrong action,
    a malformed reply, or an action that ignores the instruction."""

    def __init__(self, inner: Backend, error_rate: float = 0.3, seed: int = 0):
        self.inner = inner
        self.error_rate = error_rate
        self.rng = random.Random(seed)
        self.name = f"{inner.name} + {int(100 * error_rate)}% errors"

    def decide(self, frame, instruction, scene, history) -> str:
        reply = self.inner.decide(frame, instruction, scene, history)
        if self.rng.random() >= self.error_rate:
            return reply
        kind = self.rng.random()
        if kind < 0.15:
            return "I think the car should probably go somewhere safe."  # unusable text
        wrong = self.rng.choice(["LANE_LEFT", "LANE_RIGHT", "FASTER", "FASTER"])
        return json.dumps({"meta_action": wrong, "reasoning": "hallucinated"})


__all__ = ["Backend", "OpenAICompatibleBackend", "ScriptedBackend", "NoisyBackend", "Intent"]
