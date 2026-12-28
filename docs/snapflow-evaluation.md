# RoboTwin2 SnapFlow reference service

`tools/scripts/eval/serve_snapflow_reference.py` serves one RoboTwin2
`variant: snapflow1` package through the pinned OpenDM transforms. It is a
PyTorch evaluation reference, separate from the Rust ExecutionBundle server.
The loader requires trained target-time weights and runs one-step sampling with
current time 1 and target time 0.

## Start

This requires an existing [legacy OpenDM checkout](../tutorial/installation.en.md) and dexinf with
PyTorch, Transformers, Pillow and Flask dependencies.

```bash
python tools/scripts/eval/serve_snapflow_reference.py \
  --model /runs/robotwin2/checkpoint-00001000 \
  --opendm-source /src/opendm --device cuda \
  --host 0.0.0.0 --port 7891
```

`DEXINF_OPENDM_SOURCE` can replace `--opendm-source`.
`--model_name_or_path` aliases `--model`, and `--task inference` is accepted for
compatibility. Use a local complete student package and leave the
legacy `DM05_INFERENCE_SEED` unset. `GET /health` and `/healthz` report the
loaded identities, dimensions, transform hashes and random-stream seed.

## Observation and action contract

| Field | Contract |
|---|---|
| Images | RGB head, left wrist, right wrist; OpenDM padding/resize/processor at 448×448 |
| Prompt | `Aloha RoboTwin2`, camera labels `Head`, `Left wrist`, `Right wrist` |
| State | 14 finite physical joint/gripper values; public q01/q99 normalization and state tokens |
| History | none |
| Prefix | maximum 1024 tokens |
| Internal action | masked normalized `[1,50,32]`, first 14 dimensions valid |
| HTTP action | denormalized absolute-qpos `[50,14]` |

Clients send physical state and encoded image bytes. They must not normalize,
tokenize or add the observed state to returned absolute actions.

`POST /process_frame` accepts multipart fields `text`, JSON-array `states`, and
three ordered `image` files. Optional `robot_type`, `speed` and `control_mode`
use the public parser. A single request returns
`{"response": [[...], ...]}`. Transport batches contain 1–4 ordered
items; the service validates the whole batch and executes items serially.
Legacy `temperature=1.0` is accepted as ignored metadata.

Closed-loop RoboTwin2 runs are launched from the external
[dexbotic-benchmark](https://github.com/dexmal/dexbotic-benchmark) client with
`api_style: legacy`, `action_mode: absolute`, and `action_horizon: 50`; see the
[evaluation tutorial](../tutorial/evaluation.en.md). This repository does not contain
the simulator loop.

`POST /v1/infer` accepts the OpenDM JSON protocol:

```json
{
  "observation": {
    "images": {"1": "BASE64_PNG_HEAD", "2": "BASE64_PNG_LEFT", "3": "BASE64_PNG_RIGHT"},
    "state": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1],
    "prompt": "pick up the bottle"
  },
  "sampling": {"num_steps": 1, "seed": 17}
}
```

The route returns `actions: [50,14]`; image values are base64-encoded bytes,
not paths. `num_steps` must be 1. A request seed uses a temporary local Torch
generator. Without one, requests advance the process-local model stream;
startup `--seed` initializes that stream once. One process owns one model and
serializes prediction/postprocessing through its model lock.

## Smoke test

```bash
curl --fail http://127.0.0.1:7891/health
curl --fail -H 'Content-Type: application/json' --data @request.json \
  http://127.0.0.1:7891/v1/infer
python -m pytest -q tests/test_snapflow_reference.py
```

Save the JSON request above as `request.json`. Check the student digest,
one-step sampling metadata and a finite `[50,14]`
response before closed-loop evaluation. This reference service does not create
or promote a native bundle.
