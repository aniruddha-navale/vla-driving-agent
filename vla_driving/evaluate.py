"""Closed-loop evaluation in highway-env.

    python -m vla_driving.evaluate --episodes 10                       # offline, scripted model
    python -m vla_driving.evaluate --vlm-url http://localhost:8000/v1 \\
        --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --episodes 5              # a real VLM
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass


import gymnasium as gym  # noqa: E402
import highway_env  # noqa: E402,F401  (registers the environments)
import numpy as np  # noqa: E402

from .agent import VLAAgent  # noqa: E402
from .backends import Backend, NoisyBackend, OpenAICompatibleBackend, ScriptedBackend  # noqa: E402
from .instructions import DEFAULT_TASKS, EpisodeLog, Task  # noqa: E402
from .scene import read_scene  # noqa: E402
from .shield import SafetyShield  # noqa: E402

ENV_CONFIG = {
    "lanes_count": 3,
    "vehicles_count": 25,
    "vehicles_density": 1.3,
    "duration": 25,           # seconds = decisions at 1 Hz
    "policy_frequency": 1,
    "simulation_frequency": 15,
    "action": {"type": "DiscreteMetaAction", "target_speeds": [10, 15, 20, 25, 30]},
    "offscreen_rendering": True,   # render frames without a display
    "screen_width": 800,
    "screen_height": 200,
}


def make_env():
    return gym.make("highway-v0", render_mode="rgb_array", config=ENV_CONFIG)


@dataclass
class EpisodeResult:
    success: bool
    crashed: bool
    mean_speed: float
    interventions: int
    invalid_outputs: int
    steps: int
    mean_latency_ms: float


def _front_vehicle(env):
    u = env.unwrapped
    ego = u.vehicle
    ahead = [v for v in u.road.vehicles
             if v is not ego and v.lane_index[2] == ego.lane_index[2] and 0 < v.position[0] - ego.position[0] < 60]
    return min(ahead, key=lambda v: v.position[0]) if ahead else None


def run_episode(env, agent: VLAAgent, task: Task, seed: int, frames_out: list | None = None) -> EpisodeResult:
    env.reset(seed=seed)
    # For the overtaking task, use a start with a vehicle ahead in our lane.
    if task.intent.kind == "overtake":
        for k in range(1, 50):
            if _front_vehicle(env) is not None:
                break
            env.reset(seed=seed + 1000 * k)
    agent.reset()
    start_front = _front_vehicle(env) if task.intent.kind == "overtake" else None
    scenes, dx, records = [], [], []
    done = False
    while not done:
        scene = read_scene(env)
        frame = env.render()
        rec = agent.act(frame, task.instruction, scene)
        records.append(rec)
        if frames_out is not None:
            frames_out.append((frame, rec, scene))
        _, _, terminated, truncated, info = env.step(rec.executed.index)
        done = terminated or truncated
        scenes.append(read_scene(env))
        if start_front is not None:
            dx.append(float(start_front.position[0] - env.unwrapped.vehicle.position[0]))
    log = EpisodeLog(scenes, dx if start_front is not None else None)
    return EpisodeResult(
        success=task.success(log),
        crashed=any(s.crashed for s in scenes),
        mean_speed=float(np.mean([s.ego_speed for s in scenes])),
        interventions=sum(r.intervened for r in records),
        invalid_outputs=sum(not r.proposed.valid for r in records),
        steps=len(records),
        mean_latency_ms=float(np.mean([r.latency_ms for r in records])),
    )


def evaluate(configs: list[tuple[str, Backend, bool]], tasks: list[Task], episodes: int, seed0: int = 0):
    env = make_env()
    table = []
    for label, backend, use_shield in configs:
        agent = VLAAgent(backend, SafetyShield() if use_shield else None)
        for task in tasks:
            res = [run_episode(env, agent, task, seed0 + i) for i in range(episodes)]
            steps = sum(r.steps for r in res)
            table.append({
                "config": label,
                "task": task.name,
                "success_rate": float(np.mean([r.success for r in res])),
                "collision_rate": float(np.mean([r.crashed for r in res])),
                "mean_speed": float(np.mean([r.mean_speed for r in res])),
                "interventions_per_100_steps": 100.0 * sum(r.interventions for r in res) / steps,
                "invalid_output_rate": sum(r.invalid_outputs for r in res) / steps,
                "mean_latency_ms": float(np.mean([r.mean_latency_ms for r in res])),
            })
            row = table[-1]
            print(f"{label:<34} {task.name:<15} success {row['success_rate']:5.0%}  "
                  f"collisions {row['collision_rate']:5.0%}  speed {row['mean_speed']:4.1f} m/s  "
                  f"shield {row['interventions_per_100_steps']:5.1f}/100 steps", flush=True)
    env.close()
    return table


def to_markdown(table: list[dict]) -> str:
    lines = ["| Configuration | Task | Success | Collisions | Mean speed | Shield interventions / 100 steps |",
             "|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['config']} | {r['task']} | {r['success_rate']:.0%} | {r['collision_rate']:.0%} | "
                     f"{r['mean_speed']:.1f} m/s | {r['interventions_per_100_steps']:.1f} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--error-rate", type=float, default=0.3, help="error rate of the simulated faulty model")
    p.add_argument("--vlm-url", help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--api-key", default=os.environ.get("VLM_API_KEY"))
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)

    if a.vlm_url:
        vlm = OpenAICompatibleBackend(a.vlm_url, a.vlm_model, a.api_key)
        configs = [(f"{vlm.name}, no shield", vlm, False), (f"{vlm.name} + shield", vlm, True)]
    else:
        scripted = ScriptedBackend()
        configs = [
            ("scripted model, no shield", scripted, False),
            ("scripted model + shield", scripted, True),
            (f"model with {int(100 * a.error_rate)}% errors, no shield", NoisyBackend(scripted, a.error_rate, 1), False),
            (f"model with {int(100 * a.error_rate)}% errors + shield", NoisyBackend(scripted, a.error_rate, 1), True),
        ]
    table = evaluate(configs, DEFAULT_TASKS, a.episodes)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(table, f, indent=2)
    md = to_markdown(table)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
