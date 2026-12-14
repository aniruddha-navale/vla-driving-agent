"""Render an annotated strip of camera frames with the model's proposal and the executed action.

    python -m vla_driving.visualize docs/episode.png
"""
from __future__ import annotations

import os
import sys


from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .agent import VLAAgent  # noqa: E402
from .backends import NoisyBackend, ScriptedBackend  # noqa: E402
from .evaluate import make_env, run_episode  # noqa: E402
from .instructions import Task  # noqa: E402
from .shield import SafetyShield  # noqa: E402


def main(out_path: str = "docs/episode.png", seed: int = 7, n_frames: int = 6) -> None:
    env = make_env()
    task = Task("overtake", "Overtake the car in front of us.")
    agent = VLAAgent(NoisyBackend(ScriptedBackend(), 0.3, seed=2), SafetyShield())
    frames: list = []
    res = run_episode(env, agent, task, seed, frames)
    env.close()

    picks = [frames[i] for i in range(0, min(len(frames), 3 * n_frames), 3)][:n_frames]
    w, h = picks[0][0].shape[1], picks[0][0].shape[0]
    band = 46
    canvas = Image.new("RGB", (w, (h + band) * len(picks) + 40), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
        bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    except OSError:
        font = bold = ImageFont.load_default()
    draw.text((8, 10), f'Instruction: "{task.instruction}"   model with 30% injected errors + safety shield',
              fill="black", font=bold)
    y = 40
    for k, (frame, rec, scene) in enumerate(picks):
        canvas.paste(Image.fromarray(frame), (0, y))
        y += h
        line1 = (f"t = {3 * k} s   lane {scene.ego_lane}   {scene.ego_speed:.0f} m/s   "
                 f"model: {rec.proposed.meta_action}" + ("" if rec.proposed.valid else " (unparseable reply)"))
        line2 = (f"executed: {rec.executed.meta_action}" +
                 (f"   <- shield: {rec.shield_reason}" if rec.intervened else "   (accepted)"))
        draw.text((8, y + 4), line1, fill="black", font=font)
        draw.text((8, y + 24), line2, fill=(180, 0, 0) if rec.intervened else (0, 110, 0), font=font)
        y += band
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    canvas.save(out_path)
    print(f"saved {out_path}; episode success={res.success} crashed={res.crashed}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/episode.png")
