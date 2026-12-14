"""Natural-language instructions, a small intent grammar and per-instruction success checks."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .scene import SceneState


@dataclass
class Intent:
    kind: str                 # "lane", "speed", "overtake", "cruise"
    lane: int | None = None   # target lane (None = right-most)
    speed: float | None = None


def parse_intent(instruction: str) -> Intent:
    s = instruction.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(m/s|mps|metres per second|meters per second)", s)
    if m:
        return Intent("speed", speed=float(m.group(1)))
    if "overtake" in s or "pass the" in s:
        return Intent("overtake")
    if "left-most" in s or "leftmost" in s or "fast lane" in s:
        return Intent("lane", lane=0)
    if "right" in s and "lane" in s:
        return Intent("lane", lane=None)
    m = re.search(r"lane\s+(\d)", s)
    if m:
        return Intent("lane", lane=int(m.group(1)))
    return Intent("cruise")


@dataclass
class EpisodeLog:
    scenes: list[SceneState]
    # Longitudinal offset (other x - ego x) of the vehicle that was ahead in the ego lane at the
    # start, one value per step; None if there was no such vehicle.
    start_front_dx: list[float] | None = None


class Task:
    """An instruction plus a check of whether the episode fulfilled it."""

    def __init__(self, name: str, instruction: str):
        self.name = name
        self.instruction = instruction
        self.intent = parse_intent(instruction)

    def success(self, log: EpisodeLog) -> bool:
        scenes = log.scenes
        if any(s.crashed for s in scenes):
            return False
        second_half = scenes[len(scenes) // 2:]
        if self.intent.kind == "lane":
            target = self.intent.lane if self.intent.lane is not None else scenes[0].rightmost
            return sum(s.ego_lane == target for s in second_half) >= 0.8 * len(second_half)
        if self.intent.kind == "speed":
            err = sum(abs(s.ego_speed - self.intent.speed) for s in second_half) / len(second_half)
            return err < 2.0
        if self.intent.kind == "overtake":
            # Success if the ego got a car length ahead of the vehicle that was in front at the start.
            return bool(log.start_front_dx) and min(log.start_front_dx) < -5.0
        return True


DEFAULT_TASKS = [
    Task("right lane", "Please keep to the right lane, there is no rush."),
    Task("left-most lane", "Get into the left-most lane."),
    Task("speed 20 m/s", "Drive at about 20 m/s."),
    Task("overtake", "Overtake the car in front of us."),
]
