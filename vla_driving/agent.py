"""Vision-language-action agent: camera frame + instruction -> model -> parsed action -> shield."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .actions import DrivingAction, parse_action
from .backends import Backend
from .scene import SceneState
from .shield import SafetyShield


@dataclass
class StepRecord:
    proposed: DrivingAction
    executed: DrivingAction
    intervened: bool
    shield_reason: str
    latency_ms: float


@dataclass
class VLAAgent:
    backend: Backend
    shield: SafetyShield | None = None
    history: list[str] = field(default_factory=list)

    def reset(self) -> None:
        self.history.clear()

    def act(self, frame: np.ndarray, instruction: str, scene: SceneState) -> StepRecord:
        t0 = time.perf_counter()
        reply = self.backend.decide(frame, instruction, scene, self.history)
        latency = 1000 * (time.perf_counter() - t0)
        proposed = parse_action(reply)
        if self.shield is not None:
            decision = self.shield.filter(proposed, scene)
            executed, intervened, reason = decision.action, decision.intervened, decision.reason
        else:
            executed, intervened, reason = proposed, False, ""
        self.history.append(executed.meta_action)
        return StepRecord(proposed, executed, intervened, reason, latency)
