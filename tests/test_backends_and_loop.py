import base64
import io
import json

import numpy as np
from PIL import Image

from vla_driving import NoisyBackend, OpenAICompatibleBackend, SafetyShield, ScriptedBackend, VLAAgent
from vla_driving.evaluate import make_env, run_episode
from vla_driving.instructions import Task
from vla_driving.prompt import build_messages


def test_prompt_contains_instruction_and_png_image():
    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    frame[:, :20] = 255
    msgs = build_messages(frame, "Overtake the truck", ["IDLE"])
    assert msgs[0]["role"] == "system" and "meta_action" in msgs[0]["content"]
    text, image = msgs[1]["content"]
    assert "Overtake the truck" in text["text"]
    url = image["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert img.size == (40, 20)


def test_openai_backend_sends_chat_request_and_reads_reply(monkeypatch):
    sent = {}

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        sent["url"] = req.full_url
        sent["auth"] = req.get_header("Authorization")
        sent["body"] = json.loads(req.data)
        reply = {"choices": [{"message": {"content": '{"meta_action": "LANE_LEFT", "reasoning": "slow truck"}'}}]}
        return FakeResponse(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    be = OpenAICompatibleBackend("http://localhost:8000/v1/", "Qwen/Qwen2.5-VL-7B-Instruct", api_key="k")
    out = be.decide(np.zeros((10, 10, 3), np.uint8), "Overtake", None, [])
    assert sent["url"] == "http://localhost:8000/v1/chat/completions"
    assert sent["auth"] == "Bearer k"
    assert sent["body"]["model"] == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert "LANE_LEFT" in out


def test_noisy_backend_corrupts_roughly_the_requested_fraction():
    class Const:
        name = "const"

        def decide(self, *a):
            return '{"meta_action": "IDLE", "reasoning": ""}'

    nb = NoisyBackend(Const(), error_rate=0.3, seed=0)
    replies = [nb.decide(None, "", None, []) for _ in range(2000)]
    changed = sum(r != '{"meta_action": "IDLE", "reasoning": ""}' for r in replies) / len(replies)
    assert 0.25 < changed < 0.35


def test_closed_loop_episode_with_shield_is_collision_free():
    env = make_env()
    agent = VLAAgent(NoisyBackend(ScriptedBackend(), 0.3, seed=1), SafetyShield())
    res = run_episode(env, agent, Task("overtake", "Overtake the car in front of us."), seed=7)
    env.close()
    assert not res.crashed
    assert res.steps > 10
    assert res.interventions > 0


def test_frames_are_rendered_without_a_display():
    env = make_env()
    env.reset(seed=0)
    frame = env.render()
    env.close()
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.mean() > 20  # not a black frame
