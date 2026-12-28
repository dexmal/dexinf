# 用 Docker 运行 DM1-Flash 推理

[English](dm1flash.md)

DM1-Flash 默认使用 `POST /v1/infer`。同一个 Rust/CUDA 服务支持 JSON、Multipart 和原有长路径。

## 快速开始

在 Linux x86-64 主机上使用 Docker、NVIDIA Container Toolkit、支持 CUDA 12.8 的驱动和一张 RTX 4090、RTX PRO 6000 Blackwell 或 H100 80GB HBM3，并预留约 20 GiB 主机内存做权重校验。

<a id="download-dm1-flash"></a>

### 1. 拉取镜像和下载权重

用 Hugging Face CLI 下载完整的模型目录，包含权重、配置、tokenizer 和归一化统计。[DM1-Flash 模型仓库](https://huggingface.co/Dexmal/DM1-Flash) · [安装 Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

当前镜像兼容新版 `dm1_flash`（`DM1FlashForCausalLM`）和旧版 `dexbotic_dm05_qwen35` 配置。请从同一版本下载完整目录，避免混用配置文件。首次使用新版配置前，请拉取下方镜像并重新创建容器。

```bash
DEXINF_RUNTIME_IMAGE=dexmal/dexinf:runtime-0.1.1
docker pull "$DEXINF_RUNTIME_IMAGE"
hf download Dexmal/DM1-Flash --local-dir ./dm1-flash
DM1_FLASH_DIR="$(realpath ./dm1-flash)"
```

### 2. 启动服务

在同一个终端运行。

```bash
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  "$DEXINF_RUNTIME_IMAGE" serve-checkpoint --model /models/dm1-flash --candidate
curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

<a id="gpu-selection"></a>

#### GPU 选择

自行构建镜像时需编入目标架构。本次在 RTX 4090 上验证完整推理，在 H100 上验证自动识别。RTX 4090 D、H100 PCIe 和 H200 不在当前 DM1 的支持范围内。

`serve-checkpoint` 按 `--target`、环境变量 `DEXINF_DM1_TARGET`、自动检测的顺序选择配置。通常无需传参。需要固定型号时，在 `--candidate` 后追加 `--target nvidia/rtx4090`、`--target nvidia/h100` 或 `--target nvidia/pro6000`。启动时会校验型号和 compute capability，打印选中的 target。型号不支持或不匹配时，在打包前退出。

默认从容器内 `cuda:0` 开始使用一张卡。Docker 的 `--gpus` 和 `CUDA_VISIBLE_DEVICES` 决定可见设备。双卡示例将上面的 Docker 选项改为 `--gpus '"device=0,1"'`，在 `--candidate` 后追加 `--dm1-tp 2`。从 `--device cuda:0` 开始的连续两个可见设备必须匹配同一 target。已有 `serve --bundle` 仍使用 manifest 指定的 target。

<a id="dm1-flash-request"></a>

### 3. 请求推理

从 [示例目录](examples/dm1flash/) 获取 `states.json` 和三张示例图片。在文件所在目录运行以下 `multipart/form-data` 请求。已有仓库时，进入 `docs/examples/dm1flash` 即可。

```bash
curl -fsS http://127.0.0.1:8000/v1/infer \
  -F mode=no_cot -F robot_type=piperx -F output=tcp \
  -F 'text=pick up the blue block' -F state_space=joint -F 'states=<states.json' \
  -F image=@head.png -F image=@left.png -F image=@right.png
```

该请求返回 JSON，`actions` 是 50 步 TCP 目标，每步 14 个数。

## 推理参数

<a id="process-frame-schema"></a>

### HTTP 请求与响应

`POST /v1/infer` 接受 `application/json` 和 `multipart/form-data`。`POST /process_frame` 使用完全相同的处理函数。请求字段覆盖下列服务默认值。在 `docker run` 的镜像名前用 `-e DEXINF_DM1_DEFAULT_OUTPUT=joint` 这类选项设置默认值。

| 请求字段 | 默认值 | 环境变量 |
| --- | --- | --- |
| `mode` | `no_cot`，可选 `cot` | `DEXINF_DM1_DEFAULT_MODE` |
| `robot_type` | `piperx` | `DEXINF_DM1_DEFAULT_ROBOT_TYPE` |
| `output` | `tcp`，可选 `joint`、`eef` | `DEXINF_DM1_DEFAULT_OUTPUT` |
| `state_space` | `joint`，原生 `eef` 输出默认用 `eef` | `DEXINF_DM1_DEFAULT_STATE_SPACE` |

下面的 JSON 示例在仓库根目录运行。图片按相机顺序使用 PNG 或 JPEG 的 Base64 字符串，也可传图片 data URL。状态和图像必须完整。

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

兼容 OpenDM 的 `observation.prompt`、`observation.state`、`observation.robot_type`、`observation.control_mode` 和 `observation.images`（以 `"1"` 开始连续编号的对象）。`sampling.seed` 可固定随机种子，`sampling.num_steps` 固定为 10。DM1 不使用 OpenDM 的 `speed` 字段。Multipart 上传多个同名 `image` 或 `images` 文件，`states` 为 JSON 数组文本。两种格式均返回 `actions` 和 `metadata.latency_ms`，兼容字段 `response` 与 `actions` 内容相同。普通服务保留 `POST /{mode}/{robot}/{control}/process_frame` 及其原有响应。

| multipart 字段 | 类型 | 约束与用途 |
| --- | --- | --- |
| `text` | 字符串，必填 | 任务指令，去除首尾空白后为 1–4096 个字符。 |
| `states` | JSON 数组文本，必填 | 与图像同步的实测状态，每个元素为有限数值，维数见下表。curl 用 `-F 'states=<states.json'` 把文件内容作为文本字段发送。 |
| `image` | 文件，必填，可重复 | 按下表顺序上传每个相机的一张同步 PNG 或 JPEG。每张编码后最多 8 MiB、最多 3,686,400 个像素，所有视角解码后的 RGB 数据合计最多 32 MiB。 |
| `state_space` | 枚举，默认 `joint` | `joint` 是实测关节状态，`tcp` 是 canonical contact pose，`eef` 是设备的原生末端 pose。关节输出只接受 `joint`。TCP 输出支持三种输入。旧 URL 的关节和 TCP 维数相同时，TCP 请求必须显式提供此字段。 |
| `image_keys` | JSON 字符串数组，可选 | 重复发送 `image` 时，相机名称按下表顺序填写。NexArm 标明全部四个相机名称时也接受重新排序的图像。 |
| `include_joint_commands` | 布尔值，默认 `false` | 对 `output=tcp` 请求传 `state_space=joint` 时，可设为 `true` 同时获取关节命令。 |
| `session_id`、`current_action_step` | 字符串、非负整数，可选 | 会话 ID 最多 256 字符。传入非空 ID 时必须提供 `current_action_step`，按 30 Hz 计。无会话时默认步号为 0。 |
| `memory_enabled`、`reset_memory` | 布尔值，默认分别为 `true` 和 `false` | `memory_enabled=false` 表示本次推理不使用历史帧，并清空该会话历史。`reset_memory=true` 从本次请求重新开始记录。 |
| `include_ik_diagnostics`、`include_history_diagnostics` | 布尔值，默认 `false` | 前者返回 TCP anchor 和相对动作，执行 IK 时额外返回 `ik`。后者返回历史帧年龄和像素 SHA-256。 |

| `robot` | 相机顺序 | `joint` 维数 | `tcp` / `eef` 维数 |
| --- | --- | ---: | ---: |
| `dosw1`、`aloha`、`yam`、`arx5`、`piperx` | head, left_wrist, right_wrist | 14 | 14 |
| `so101_nexarm` | head, left_wrist, right_wrist | 12 | 14 |
| `nexarm` | left, right, top, wrist | 6 | 7 |
| `franka` | camera1, camera2, wrist | 8 | 7 |
| `so101` | top, wrist | 6 | 7 |

用 `GET /{robot}/metadata` 查询相机、动作维数、各臂单位和夹爪范围。PiperX 的关节输入按左臂、右臂排列，每臂为 6 个关节角（弧度）和夹爪开度（米）。服务用这组实测状态将模型预测的相对动作还原成绝对目标。

在 TCP 路由使用 native EEF 观测时，传 `state_space=eef`，姿态用弧度制 rotation vector 表示。每臂的 native frame 见 metadata。ARX5 在这种输入下使用 `eef_link`。

- **SO101 关节观测**默认 `joint_units=lerobot_degrees`，另支持 `urdf_radians` 和 `lerobot_normalized`。使用归一化读数时，需再传 `calibration` JSON 对象。`shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll` 和 `gripper` 各有一条记录，其中编码器范围须为整数且满足 `0 ≤ range_min < range_max ≤ 4095`，`drive_mode` 为 0 或 1。
- **SO101 + NexArm 关节观测**要求 `joint_units={"left":"lerobot_degrees","right":"urdf_radians"}`，同时提供 `GET /so101_nexarm/metadata` 返回的 `calibration_sha256` 对象。Python 示例仅在这个机型使用关节观测时查询左臂标定哈希。可用 `--calibration-sha256` 指定本机 SO101 的标定哈希，直接发送一次 POST。TCP/EEF 观测使用以米和弧度表示的位姿，无需提供标定哈希。

成功时返回 HTTP 200 和 JSON。核心字段如下。

| 响应字段 | 类型 | 含义 |
| --- | --- | --- |
| `mode`、`robot`、`output` | 字符串 | 生效的推理模式、机型和输出方式。 |
| `enable_cot` | 布尔值 | 是否启用 Thinking。 |
| `state_space`、`tcp_frame` | 字符串 | TCP 响应包含输入坐标系 `state_space`。输出 TCP 目标采用 `canonical_contact_in_each_arm_base`。 |
| `metadata.latency_ms` | 数值 | 通过请求体指定参数时包含排队时间。 |
| `actions`, `response` | 数值二维数组 | 50 行，每行是一个时间步。关节输出为关节命令。TCP 输出每臂为 `[x, y, z, rx, ry, rz, gripper]`，位置为米，rotation vector 为弧度，夹爪单位以 metadata 为准。双臂按左臂、右臂排列。 |
| `thinking`、`answer` | 字符串 | `cot` 模式的推理文本和答案。 |
| `tcp_targets` | 数值二维数组 | `joint` 输出对应的 TCP 目标。 |
| `joint_commands` | 数值二维数组 | TCP 请求启用 `include_joint_commands` 时额外返回的关节命令。 |
| `ik_hold_steps`、`policy_steps` | 整数、数值 | 生成关节命令时返回。分别表示尾部保持步数和 IK 规划实际推进的模型步数。保持时沿用最后一条可用关节命令，整段无解时保持实测初始关节状态。 |

快速开始中的 PiperX TCP 响应节选。数值已四舍五入，完整 `actions` 为 `50 × 14`。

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

请求字段、相机或状态有误时返回 HTTP 400。未知路径值返回 404。表单超限返回 413。短路径上传队列或旧版 query 队列已满时返回 429。worker 或推理配置不可用时返回 503。旧版 query 请求超过 45 秒返回 504。接口返回的错误正文形如 `{"error":"..."}`。

### 兼容旧版 query 调用

DM1-Flash 也接受 `POST /v1/infer?robot={robot}&control={control}&mode={mode}`。`robot` 和 `control` 必填，`mode` 为 `cot` 或 `no_cot`（默认）；请求体的 `text`、`states`、`state_space` 和重复 `image` 与上面的说明一致。返回 JSON 使用 `actions`、`metadata.latency_ms`、`input_tokens` 和 `output_tokens`，其中 `actions` 为 50 步动作。此接口通过 `history_image` 随请求传历史，不接受 `session_id`。

### Python 客户端

使用 `--output eef` 或 `--control eef` 时，`--states` 必须提供原生 EEF 位姿。此时 `--state-space` 默认为 `eef`。

在仓库根目录运行。接入机器人时，用同一时刻的实拍图像和实测状态替换示例数据。

```bash
python3 examples/dm1flash/infer.py \
  --instruction "pick up the blue block" \
  --states docs/examples/dm1flash/states.json \
  --image docs/examples/dm1flash/head.png --image docs/examples/dm1flash/left.png \
  --image docs/examples/dm1flash/right.png
```

安装 Dexinf Python 包后可用 `Client.infer_dm1(text=..., states=..., images=..., transport="json")`。按相机顺序提供图片路径列表，省略的路由参数使用服务器默认值。

| 参数 | 对应 HTTP 字段 |
| --- | --- |
| `--transport` | 默认 `multipart`，也支持 `json`。 |
| `--url` | Dexinf 地址，默认 `http://127.0.0.1:8000`。 |
| `--mode`、`--robot`、`--control` | 请求体中的 `mode`、`robot_type` 和 `output`，默认 `no_cot`、`piperx`、`tcp`。 |
| `--instruction`、`--state-space` | `text` 和 `state_space`，后者默认 `joint`。 |
| `--states`、`--image` | 本地状态文件和图像文件。每张图用一个 `--image`。 |
| `--joint-units`、`--calibration` | SO101 关节单位及本地 encoder 标定 JSON 文件。`lerobot_normalized` 需要该文件。 |
| `--calibration-sha256` | SO101 + NexArm 关节观测的可选左臂标定 SHA-256。指定后跳过 metadata 查询。 |
| `--session-id`、`--current-action-step` | 使用此会话上传的历史帧。传入非空 ID 时，同时传入当前 30 Hz 步号。 |
| `--include-joint-commands` | 对实测关节状态请求 TCP 输出时，同时返回 IK 关节命令。 |
| `--include-ik-diagnostics`、`--include-history-diagnostics` | 在响应中加入相应诊断字段。 |

### 历史观测

服务从 `push_history_frame` 上传的图像中选取历史帧。同一会话按推理模式和机型区分，步号按 30 Hz 计。每次推理按一秒间隔最多选取 16 帧。切换指令或使用早于上次推理的步号会清空会话历史。

在示例图片目录用 Bash 运行以下 PiperX 示例。第 0 步上传的图像在第 30 步推理时恰好是一秒前的历史。响应的 `history_steps` 给出入选步号，启用诊断后还会返回 `history_ages_s`。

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

SO101 上传双视角历史时，分别用命名文件字段 `image_overview`（top）和 `image_wrist`（wrist）。各机型可用的历史字段、是否接受单视角上传，可查 `GET /{mode}/{robot}/{joint|tcp}/health`。

用 `docker stop --time 180 dexinf-dm1` 停止服务。

## 从源码构建再启动推理

先按[快速开始](#download-dm1-flash)下载权重并设置 `DM1_FLASH_DIR`。已有 checkout 时，从仓库根目录开始，跳过前两条命令。先构建目标 GPU 对应的镜像，再打包权重。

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

`--dm1-tp` 是 tensor parallel 的 GPU 数，示例使用 1 张。更换目标 GPU 时，用匹配的架构重编原生库，并在对应硬件上验证新 bundle。下面用同一个 builder 组装 runtime 镜像，然后用上一步的 bundle 启动。

```bash
docker build -f Dockerfile.runtime \
  --build-arg DEXINF_BUILD_IMAGE=dexinf:build-0.1.0 -t dexinf:runtime-0.1.1 .
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  --mount type=bind,src="$PWD/bundles/dm1-flash",dst=/bundle,readonly \
  dexinf:runtime-0.1.1 serve --bundle /bundle --host 0.0.0.0 --candidate
curl -fsS --retry 45 --retry-all-errors --retry-delay 3 --retry-max-time 150 \
  http://127.0.0.1:8000/ready
```

`serve-checkpoint` 先用镜像内的 Dexinf 打包工具生成临时 bundle，再启动 Rust/CUDA 服务。两种方式中的 `--candidate` 允许加载新生成的 candidate bundle。提前构建 bundle 时，构建和运行均将权重挂载到 `/models/dm1-flash`。DM05、PI0.5 或多 GPU 目标使用相同的镜像组装流程。[通用 Docker 构建指南](docker.zh-CN.md)

<a id="固定输入对齐"></a>

## 性能实测

[DM1-Flash 性能与质量实测](performance.md#dm1-flash)
