# DM1-Flash inference in Docker

[中文](dm1flash.zh-CN.md)

Use `POST /v1/infer` for DM1-Flash. The same Rust/CUDA service supports JSON, multipart and existing long paths.

## Quick start

Use a Linux x86-64 host with Docker, NVIDIA Container Toolkit, a CUDA 12.8-compatible driver, and one RTX 4090, RTX PRO 6000 Blackwell or H100 80GB HBM3. Allow about 20 GiB of host RAM for weight verification.

<a id="download-dm1-flash"></a>

### 1. Pull the image and download the weights

Use the Hugging Face CLI to download the complete model directory, including the weights, configuration, tokenizer, and normalization statistics. [DM1-Flash model repository](https://huggingface.co/Dexmal/DM1-Flash) · [Install the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

The current image accepts both `dm1_flash` (`DM1FlashForCausalLM`) and legacy `dexbotic_dm05_qwen35` configurations. Download the complete directory from a single revision. Pull the image below and recreate the container before using the new configuration for the first time.

```bash
DEXINF_RUNTIME_IMAGE=dexmal/dexinf:runtime-0.1.0
docker pull "$DEXINF_RUNTIME_IMAGE"
hf download Dexmal/DM1-Flash --local-dir ./dm1-flash
DM1_FLASH_DIR="$(realpath ./dm1-flash)"
```

### 2. Start the service

Run these commands in the same terminal.

```bash
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  "$DEXINF_RUNTIME_IMAGE" serve-checkpoint --model /models/dm1-flash --candidate
curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

<a id="gpu-selection"></a>

#### GPU selection

Custom builds need the corresponding CUDA architecture compiled in. This release tests full inference on RTX 4090 and GPU detection on H100. DM1 currently excludes RTX 4090 D, H100 PCIe and H200.

`serve-checkpoint` uses `--target` first, then `DEXINF_DM1_TARGET`, then automatic detection. Normally omit both overrides. To pin a product, append `--target nvidia/rtx4090`, `--target nvidia/h100` or `--target nvidia/pro6000` after `--candidate`. Startup checks product and compute capability, logs the selected target and rejects unsupported or mismatched devices before packaging.

The default is one GPU starting at container ordinal `cuda:0`. Docker's `--gpus` and `CUDA_VISIBLE_DEVICES` control visibility. For two GPUs, change the Docker option above to `--gpus '"device=0,1"'` and append `--dm1-tp 2` after `--candidate`. Both consecutive visible devices starting at `--device cuda:0` must match the same target. Existing `serve --bundle` deployments keep the target in the manifest.

<a id="send-an-inference-request"></a>
<a id="dm1-flash-request"></a>

### 3. Send an inference request

Get `states.json` and the three sample images from the [example directory](examples/dm1flash/). Run this `multipart/form-data` request from the directory containing the files. In a checkout, use `docs/examples/dm1flash`.

```bash
curl -fsS http://127.0.0.1:8000/v1/infer \
  -F mode=no_cot -F robot_type=piperx -F output=tcp \
  -F 'text=pick up the blue block' -F state_space=joint -F 'states=<states.json' \
  -F image=@head.png -F image=@left.png -F image=@right.png
```

The response is JSON. The `actions` field contains 50 TCP targets, with 14 numbers per time step.

## Inference parameters

<a id="process-frame-schema"></a>

### HTTP request and response

`POST /v1/infer` accepts `application/json` and `multipart/form-data`. `POST /process_frame` runs the same handler. Request fields override the following server defaults. For example, pass `-e DEXINF_DM1_DEFAULT_OUTPUT=joint` before the image name in `docker run`.

| Request field | Default | Environment variable |
| --- | --- | --- |
| `mode` | `no_cot` or choose `cot` | `DEXINF_DM1_DEFAULT_MODE` |
| `robot_type` | `piperx` | `DEXINF_DM1_DEFAULT_ROBOT_TYPE` |
| `output` | `tcp` or choose `joint` or `eef` | `DEXINF_DM1_DEFAULT_OUTPUT` |
| `state_space` | `joint`, except `eef` for native EEF output | `DEXINF_DM1_DEFAULT_STATE_SPACE` |

Run this JSON example from the repository root. Send complete state and camera data. Images are Base64 PNG or JPEG strings in camera order. Image data URLs also work.

```python
import base64
import json
from pathlib import Path
import requests

root = Path("docs/examples/dm1flash")
body = {
    "mode": "no_cot", "robot_type": "piperx", "output": "tcp", "state_space": "joint",
    "text": "pick up the blue block",
    "states": json.loads((root / "states.json").read_text()),
    "images": [base64.b64encode((root / f"{view}.png").read_bytes()).decode()
               for view in ("head", "left", "right")],
}
r = requests.post("http://127.0.0.1:8000/v1/infer", json=body, timeout=60)
r.raise_for_status()
print(r.json()["actions"][0])
```

OpenDM clients can send `observation.prompt`, `observation.state`, `observation.robot_type`, `observation.control_mode` and `observation.images` (an object with consecutive keys starting at `"1"`). Use `sampling.seed` for repeatability. DM1 fixes `sampling.num_steps` at 10. DM1 ignores the OpenDM `speed` field. Multipart accepts repeated `image` or `images` files and JSON array text in `states`. Both formats return `actions` and `metadata.latency_ms`. The compatibility field `response` contains the same actions. Standalone servers retain `POST /{mode}/{robot}/{control}/process_frame` and its original response.

| Multipart field | Type | Constraints and purpose |
| --- | --- | --- |
| `text` | String, required | Task instruction, 1–4096 characters after trimming leading and trailing whitespace. |
| `states` | JSON array as text, required | Measured state synchronized with the images. Each element must be a finite number. See the table below for dimensions. In curl, `-F 'states=<states.json'` sends the file contents as a text field. |
| `image` | File, required and repeatable | Send one synchronized PNG or JPEG per camera, in the order below. Limit each image to 8 MiB encoded and 3,686,400 pixels. Decoded RGB for all views together must fit in 32 MiB. |
| `state_space` | Enum, defaults to `joint` | `joint` is the measured joint state, `tcp` is the canonical contact pose, and `eef` is the robot's native end-effector pose. Joint output requires `joint`. TCP output accepts all three. For legacy URLs, specify this field explicitly if joint and TCP dimensions match. |
| `image_keys` | JSON array of strings, optional | For repeated `image` parts, supply the camera names in the table's order. NexArm also accepts reordered parts when all four roles are labeled. |
| `include_joint_commands` | Boolean, defaults to `false` | Set to `true` on a TCP request with explicit `state_space=joint` to also return joint commands. |
| `session_id`, `current_action_step` | String, non-negative integer, optional | Session IDs can contain up to 256 characters. A nonempty ID requires `current_action_step`, counted at 30 Hz. Without a session, the step defaults to 0. |
| `memory_enabled`, `reset_memory` | Booleans, default to `true` and `false` | Set `memory_enabled=false` to infer without stored frames and clear that session’s history. Set `reset_memory=true` to begin a fresh history on this request. |
| `include_ik_diagnostics`, `include_history_diagnostics` | Booleans, default to `false` | The first returns the TCP anchor and relative actions, plus `ik` when IK runs. The second returns history frame ages and pixel SHA-256 hashes. |

| `robot` | Camera order | `joint` dimensions | `tcp` / `eef` dimensions |
| --- | --- | ---: | ---: |
| `dosw1`, `aloha`, `yam`, `arx5`, `piperx` | head, left_wrist, right_wrist | 14 | 14 |
| `so101_nexarm` | head, left_wrist, right_wrist | 12 | 14 |
| `nexarm` | left, right, top, wrist | 6 | 7 |
| `franka` | camera1, camera2, wrist | 8 | 7 |
| `so101` | top, wrist | 6 | 7 |

Use `GET /{robot}/metadata` to look up cameras, action dimensions, units for each arm, and gripper ranges. PiperX joint input lists the left arm, then the right arm. Each arm has six joint angles in radians and a gripper opening in metres. The server uses the measured state to convert the model's relative actions into absolute targets.

For native EEF feedback on the TCP route, send `state_space=eef` and a rotation vector in radians. Use each arm’s native frame from metadata. ARX5 expects the `eef_link` frame for this input.

- **SO101 joint feedback** defaults to `joint_units=lerobot_degrees`. The other values are `urdf_radians` and `lerobot_normalized`. Normalized feedback requires a `calibration` JSON object with one row for each of `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` and `gripper`. Each row needs integer encoder bounds `0 ≤ range_min < range_max ≤ 4095` and `drive_mode` of 0 or 1.
- **SO101 + NexArm joint feedback** requires `joint_units={"left":"lerobot_degrees","right":"urdf_radians"}` and the `calibration_sha256` object from `GET /so101_nexarm/metadata`. The Python example looks up the left-arm digest only for joint feedback on this robot. To require your local SO101 calibration and send a single POST, pass its digest with `--calibration-sha256`. TCP/EEF feedback uses pose values in metres and radians and needs no calibration digest.

A successful request returns HTTP 200 and a JSON body with these fields.

| Response field | Type | Meaning |
| --- | --- | --- |
| `mode`, `robot`, `output` | Strings | The inference mode, robot, and output mode used for the request. |
| `enable_cot` | Boolean | Whether Thinking was enabled. |
| `state_space`, `tcp_frame` | Strings | TCP responses report the input `state_space`. TCP targets use `canonical_contact_in_each_arm_base`. |
| `metadata.latency_ms` | Number | Includes queue time for body-scoped requests. |
| `actions`, `response` | Two-dimensional numeric array | 50 rows, one per time step. Joint output contains joint commands. TCP output uses `[x, y, z, rx, ry, rz, gripper]` per arm, with position in metres and a rotation vector in radians. See metadata for gripper units. Dual-arm rows list the left arm first. |
| `thinking`, `answer` | Strings | Reasoning text and answer for `cot` requests. |
| `tcp_targets` | Two-dimensional numeric array | The TCP targets for joint output. |
| `joint_commands` | Two-dimensional numeric array | Additional joint commands for TCP requests with `include_joint_commands` enabled. |
| `ik_hold_steps`, `policy_steps` | Integer, number | Returned when the server generates joint commands. These give the number of hold steps at the end of the trajectory and the number of model steps the IK planner advanced, respectively. A hold repeats the last usable joint command. If IK finds no solution for the entire trajectory, it holds the measured initial joint state. |

The PiperX TCP response below shows the first row from the quick-start request, rounded to six decimal places. The full `actions` is `50 × 14`.

```json
{
  "mode": "no_cot",
  "robot": "piperx",
  "output": "tcp",
  "enable_cot": false,
  "state_space": "joint",
  "tcp_frame": "canonical_contact_in_each_arm_base",
  "actions": [[0.293911, -0.053864, 0.593578, -0.087076, -0.317631, -0.324660, 0.022809,
                0.329780, -0.007487, 0.593092, -0.044924, -0.317091, -0.144394, 0.036943]]
}
```

Invalid fields, cameras, or state return HTTP 400. Unknown path values return 404. Requests that exceed form limits return 413. A saturated upload queue or legacy query queue returns 429. An unavailable worker or profile returns 503. Legacy query requests time out after 45 seconds with HTTP 504. Error bodies have the form `{"error":"..."}`.

### Legacy query URLs

DM1-Flash accepts `POST /v1/infer?robot={robot}&control={control}&mode={mode}`. `robot` and `control` are required; `mode` is `cot` or `no_cot` (the default). Send `text`, `states`, `state_space`, and repeated `image` parts as described above. The JSON response contains `actions`, `metadata.latency_ms`, `input_tokens`, and `output_tokens`; `actions` contains 50 steps. This endpoint accepts request-local `history_image` parts and does not accept `session_id`.

### Python client

With `--output eef` or `--control eef`, supply native EEF poses in `--states`. The client defaults `--state-space` to `eef` for this output.

Run the client from the repository root. For a live robot, replace the sample inputs with synchronized camera images and measured state.

```bash
python3 examples/dm1flash/infer.py \
  --instruction "pick up the blue block" \
  --states docs/examples/dm1flash/states.json \
  --image docs/examples/dm1flash/head.png --image docs/examples/dm1flash/left.png \
  --image docs/examples/dm1flash/right.png
```

With the Python package installed, use `Client.infer_dm1(text=..., states=..., images=..., transport="json")`. Supply image paths in camera order. Omitted routing options use server defaults.

| Option | HTTP field or role |
| --- | --- |
| `--transport` | Defaults to `multipart`. Also accepts `json`. |
| `--url` | Dexinf base URL, defaults to `http://127.0.0.1:8000`. |
| `--mode`, `--robot`, `--control` | Body fields `mode`, `robot_type`, and `output`. Defaults to `no_cot`, `piperx`, and `tcp`, respectively. |
| `--instruction`, `--state-space` | The `text` and `state_space` fields. The latter defaults to `joint`. |
| `--states`, `--image` | Paths to local state and image files. Use one `--image` per camera. |
| `--joint-units`, `--calibration` | SO101 joint units and the local encoder calibration JSON file required for `lerobot_normalized`. |
| `--calibration-sha256` | Optional left-arm SHA-256 for SO101 + NexArm joint feedback. Supplying it skips the metadata lookup. |
| `--session-id`, `--current-action-step` | Use uploaded history for an episode. Supply the current 30 Hz step with a nonempty ID. |
| `--include-joint-commands` | Include IK commands with TCP output when the measured state is joint feedback. |
| `--include-ik-diagnostics`, `--include-history-diagnostics` | Request the corresponding diagnostic fields in the response. |

### Observation history

The server reads history uploaded via `push_history_frame`. A session belongs to a mode and robot. Send a step number on a 30 Hz clock. Inference selects up to 16 uploaded frames at one-second intervals. An instruction change or a step earlier than the last inference clears stored history.

From the sample image directory, run this PiperX example in Bash. The upload at step 0 is one second old at inference step 30. The response includes `history_steps` and, with diagnostics enabled, `history_ages_s`.

```bash
route=http://127.0.0.1:8000/no_cot/piperx/tcp
images=(-F image=@head.png -F image=@left.png -F image=@right.png)
curl -fsS "$route/start_episode" -d session_id=demo
curl -fsS "$route/push_history_frame" -F session_id=demo -F logical_action_step=0 "${images[@]}"
curl -fsS http://127.0.0.1:8000/v1/infer -F mode=no_cot -F robot_type=piperx -F output=tcp \
  -F session_id=demo -F current_action_step=30 \
  -F include_history_diagnostics=true -F 'text=pick up the blue block' \
  -F state_space=joint -F 'states=<states.json' "${images[@]}"
curl -fsS "$route/end_episode" -d session_id=demo
```

For a multi-view SO101 history upload, use named file parts `image_overview` (top) and `image_wrist` (wrist). For other models, `GET /{mode}/{robot}/{joint|tcp}/health` lists the named history fields and whether single-view uploads are supported.

Use `docker stop --time 180 dexinf-dm1` to stop the service.

## Build from source, then serve

Follow the [quick start](#download-dm1-flash) to download the weights and set `DM1_FLASH_DIR`. If you already have a checkout, start in its root and skip the first two commands. Build the image for your GPU, then package the weights.

```bash
git clone https://github.com/dexmal/dexinf.git
cd dexinf
DM1_TARGET=nvidia/rtx4090
DM1_CUDA_ARCH=89
mkdir -p "$PWD/bundles"

docker build -f Dockerfile.build \
  --build-arg "DM1_CUDA_ARCHITECTURES=$DM1_CUDA_ARCH" -t dexinf:build-0.1.0 .
docker run --rm \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  --mount type=bind,src="$PWD/bundles",dst=/output \
  dexinf:build-0.1.0 build --model /models/dm1-flash --plan dm1/w8a16_graph \
  --target "$DM1_TARGET" --dm1-tp 1 --out /output/dm1-flash
```

| GPU | `DM1_TARGET` | `DM1_CUDA_ARCH` |
| --- | --- | ---: |
| RTX 4090 | `nvidia/rtx4090` | 89 |
| RTX PRO 6000 Blackwell | `nvidia/pro6000` | 120 |
| H100 | `nvidia/h100` | 90 |

`--dm1-tp` sets the number of tensor-parallel GPUs. The example uses one. For another GPU target, rebuild the native library for its architecture and validate the bundle on matching hardware. Assemble the runtime image from the same builder image, then serve the bundle you just built.

```bash
docker build -f Dockerfile.runtime \
  --build-arg DEXINF_BUILD_IMAGE=dexinf:build-0.1.0 -t dexinf:runtime-0.1.0 .
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  --mount type=bind,src="$PWD/bundles/dm1-flash",dst=/bundle,readonly \
  dexinf:runtime-0.1.0 serve --bundle /bundle --host 0.0.0.0 --candidate
curl -fsS --retry 45 --retry-all-errors --retry-delay 3 --retry-max-time 150 \
  http://127.0.0.1:8000/ready
```

`serve-checkpoint` uses the Dexinf packaging tool inside the image to create a temporary bundle before starting the Rust/CUDA service. Both startup commands use `--candidate` to load a newly built candidate bundle. When building a bundle in advance, mount the weights at `/models/dm1-flash` at build time and at runtime. The same image assembly workflow applies to DM05, PI0.5, and multi-GPU targets. [General Docker build guide](docker.md)

<a id="validate-fixed-input-parity"></a>

## Measured performance

[DM1-Flash performance and quality results](performance.md#dm1-flash)
