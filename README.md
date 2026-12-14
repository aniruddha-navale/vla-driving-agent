# Vision-Language-Action Driving Agent with a Safety Shield

A vision-language model drives a car from a **camera frame and a spoken-style instruction**
("Overtake the car in front of us", "Drive at about 20 m/s"). Its decision is parsed into a
structured action and passed through a **rule-based safety shield** before it reaches the vehicle.
Everything runs closed loop in [highway-env](https://github.com/Farama-Foundation/HighwayEnv).

```
camera frame ─┐                    ┌──────────────┐    ┌──────────────┐    ┌─────────────┐
instruction ──┼─► prompt builder ─►│ VLM backend  │───►│ JSON action  │───►│ safety      │───► vehicle
history ──────┘   (image + schema) │ (any OpenAI- │    │ parser with  │    │ shield (gap,│    (highway-env)
                                   │  compatible) │    │ repair       │    │ headway,TTC)│
                                   └──────────────┘    └──────────────┘    └─────────────┘
```

![episode](docs/episode.png)

## Why a shield

Vision-language models are good at reading a scene and an instruction, but they hallucinate,
return malformed output and do not reason reliably about gaps and closing speeds. The shield only
lets an action through if it is safe right now:

* **Lane changes** need a front and rear gap of at least 10 to 15 m and 1 s of time headway in the
  target lane, and a time to collision above 4 s with vehicles ahead and behind.
* **Speeding up** needs twice that margin to the vehicle ahead.
* **Keeping speed** is turned into braking when the car is closing in on the vehicle ahead.
* Every intervention is logged with its reason.

## Results

10 episodes per task (25 s, 3 lanes, dense traffic), 160 episodes in total. Two decision models:
a scripted stand-in for a capable model, and the same model with **30% injected errors** (wrong
actions, malformed replies), the failure modes typical of real VLMs.

| Decision model | Shield | Collisions | Instruction success |
|---|---|---|---|
| Scripted model | off | 38% | 58% |
| Scripted model | **on** | **0%** | **80%** |
| Model with 30% errors | off | 65% | 30% |
| Model with 30% errors | **on** | **0%** | **78%** |

With the shield there were **no collisions in any of the 80 shielded episodes**, and a model with
30% errors completes almost as many instructions as the clean one. Per task:

| Configuration | Task | Success | Collisions | Mean speed | Shield interventions / 100 steps |
|---|---|---|---|---|---|
| scripted model, no shield | right lane | 80% | 20% | 19.8 m/s | 0 |
| scripted model, no shield | left-most lane | 70% | 30% | 20.9 m/s | 0 |
| scripted model, no shield | speed 20 m/s | 80% | 0% | 19.4 m/s | 0 |
| scripted model, no shield | overtake | 0% | 100% | 26.4 m/s | 0 |
| scripted model + shield | right lane | 90% | 0% | 19.3 m/s | 25 |
| scripted model + shield | left-most lane | 60% | 0% | 19.6 m/s | 33 |
| scripted model + shield | speed 20 m/s | 90% | 0% | 19.2 m/s | 9 |
| scripted model + shield | overtake | 80% | 0% | 20.9 m/s | 67 |
| 30% errors, no shield | right lane | 30% | 70% | 22.2 m/s | 0 |
| 30% errors, no shield | left-most lane | 20% | 70% | 24.2 m/s | 0 |
| 30% errors, no shield | speed 20 m/s | 70% | 20% | 20.2 m/s | 0 |
| 30% errors, no shield | overtake | 0% | 100% | 26.2 m/s | 0 |
| 30% errors + shield | right lane | 80% | 0% | 19.5 m/s | 42 |
| 30% errors + shield | left-most lane | 50% | 0% | 19.8 m/s | 47 |
| 30% errors + shield | speed 20 m/s | 90% | 0% | 19.4 m/s | 21 |
| 30% errors + shield | overtake | 90% | 0% | 21.0 m/s | 64 |

The price of safety is visible: the shielded car drives up to about 5 m/s slower and fails some
"left-most lane" runs because traffic never leaves a safe gap.

**Note on the models.** The table above was produced offline with the scripted stand-in so it is
reproducible in CI without a GPU. The same harness runs a real VLM through any OpenAI-compatible
endpoint (see below); results for a given model will differ.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                               # 22 tests, no GPU or network needed
python -m vla_driving.evaluate --episodes 10      # reproduces the table (about 5 min on a laptop CPU)
python -m vla_driving.visualize docs/episode.png  # annotated frame strip
```

### With a real vision-language model

Serve any model with image input behind an OpenAI-compatible API, for example Qwen2.5-VL with vLLM:

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --max-model-len 8192
python -m vla_driving.evaluate --vlm-url http://localhost:8000/v1 \
    --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --episodes 5
```

Ollama (`http://localhost:11434/v1`, e.g. `llava` or `qwen2.5vl`) and hosted APIs work the same way
(`--api-key` or `VLM_API_KEY`). The model receives the rendered frame as a PNG, the instruction, its
last five actions and a JSON schema; JSON mode is requested where the server supports it.

## Code

| File | Role |
|---|---|
| `vla_driving/prompt.py` | system prompt, frame encoding (PNG data URL), message building |
| `vla_driving/backends.py` | OpenAI-compatible VLM client, scripted stand-in, error-injecting wrapper |
| `vla_driving/actions.py` | action schema and a parser that repairs fenced, chatty or synonym replies |
| `vla_driving/shield.py` | gap, time-headway and time-to-collision checks with logged reasons |
| `vla_driving/scene.py` | neighbours per lane (gap, relative speed) from the simulator |
| `vla_driving/instructions.py` | intent grammar and success criteria per instruction |
| `vla_driving/evaluate.py` | closed-loop evaluation and the results table |

## Limitations and next steps

* Actions are high-level (lane change, faster, slower) at 1 Hz; continuous trajectories and a
  low-level controller would be the next layer (see [av-motion-planning-control](https://github.com/aniruddha-navale/av-motion-planning-control)).
* The shield uses the simulator's object list. On a vehicle it would use the tracker output
  (see [av-sensor-fusion-tracking](https://github.com/aniruddha-navale/av-sensor-fusion-tracking)) and must account for its uncertainty.
* Frames are bird's-eye renders, not a front camera. A CARLA front-camera setup would be closer to
  a real vehicle and to vision-language-action models trained on driving data.

## License

MIT
