![Dexinf · Native VLA inference](docs/assets/dexinf.svg)

<p align="center">
  <a href="https://hub.docker.com/r/dexmal/dexinf"><img alt="Docker" src="https://img.shields.io/badge/Docker-0.1.0-1678C2"></a>
  <a href="https://huggingface.co/Dexmal/DM1-Flash"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-DM1--Flash-FFCE47"></a>
  <a href="https://www.modelscope.cn/models/Dexmal/DM1-Flash"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-DM1--Flash-6553D7"></a>
  <a href="https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-DM1--Flash-B34056"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-138574"></a>
</p>
<p align="center">
  <a href="README.md">English</a> · 简体中文
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="docs/dm1flash.zh-CN.md#process-frame-schema">HTTP 接口</a> ·
  <a href="https://github.com/dexmal/opendm">OpenDM</a> ·
  <a href="https://www.dexmal.com/blog/dm1-flash">技术博客</a>
</p>

**Dexinf** 在 NVIDIA GPU 上通过原生 Rust 和 CUDA 服务运行视觉语言动作模型。通过 HTTP 发送相机图像、机器人状态和指令，即可获得一段动作序列。支持 DM1-Flash、DM0.5 和 PI0.5。

## 快速开始

### 1. 启动 DM1-Flash

以下命令在仓库根目录运行。需要 Linux x86-64、Docker、NVIDIA Container Toolkit、兼容 CUDA 12.8 的驱动，以及约 20 GiB 主机内存。[安装 CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) · [DM1-Flash 权重](https://huggingface.co/Dexmal/DM1-Flash)

```bash
docker pull dexmal/dexinf:runtime-0.1.1
hf download Dexmal/DM1-Flash --local-dir ./models/dm1-flash
docker run --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$(realpath ./models/dm1-flash)",dst=/models/dm1-flash,readonly \
  dexmal/dexinf:runtime-0.1.1 serve-checkpoint --model /models/dm1-flash --candidate
curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

`serve-checkpoint` 默认自动识别可见 GPU（RTX 4090、H100 80GB HBM3、RTX PRO 6000 Blackwell），使用单卡。可用 `--target nvidia/rtx4090` 显式指定匹配的型号。[GPU 选择与多卡配置](docs/dm1flash.zh-CN.md#gpu-selection)

`--candidate` 允许服务加载尚未附上固定输入 parity 记录的新 bundle。服务仍会校验 bundle 文件和目标 GPU。

### 2. 请求 PiperX 动作

默认调用 `POST /v1/infer`。在请求体中传 `mode`、`robot_type`、`output` 和 `state_space`，支持 JSON 和 Multipart。下面的 PiperX 示例返回 `actions`，共 50 步，每步 14 个数。改用 `mode=cot` 可同时返回推理文本。

```bash
curl -fsS http://127.0.0.1:8000/v1/infer \
  -F mode=no_cot -F robot_type=piperx -F output=tcp \
  -F 'text=pick up the blue block' -F state_space=joint \
  -F 'states=<docs/examples/dm1flash/states.json' \
  -F image=@docs/examples/dm1flash/head.png \
  -F image=@docs/examples/dm1flash/left.png \
  -F image=@docs/examples/dm1flash/right.png
```

[Python 客户端](examples/dm1flash/infer.py) 默认使用同一接口，添加 `--transport json` 可发送 JSON。`POST /process_frame` 与 `POST /v1/infer` 完全等价。旧的 `/no_cot/piperx/tcp/process_frame` 和 query 参数调用继续可用。

运行 `docker stop --time 180 dexinf-dm1` 可停止容器。[九种机型及 HTTP schema](docs/dm1flash.zh-CN.md#process-frame-schema) · [镜像许可证与对应源码](docs/runtime-third-party.md)

## DM0.5 和 PI0.5

| 模型 | 构建与部署 | 权重和产物 |
| --- | --- | --- |
| DM0.5 LIBERO / RoboTwin2 | [推理指南](tutorial/dm05-inference.zh-CN.md) · [旧版构建依赖](tutorial/installation.zh-CN.md#dm05-构建环境) | [LIBERO](https://huggingface.co/Dexmal/DM05-libero) · [RoboTwin2](https://huggingface.co/Dexmal/DM05-robotwin2) |
| PI0.5 LIBERO | [从原始权重构建](tutorial/pi05-inference.zh-CN.md) | 预构建 bundle 和 build inputs 暂未公开 |

### Python 调用

用 `python -m pip install -e .` 安装客户端，按[服务指南](docs/serving.md#start-a-service)
启动 PI0.5 bundle，指定 `--port 8001`，
再从仓库根目录运行示例。请求发送两张 224×224 图像和一组 8 维合成状态，返回 `(10, 7)` 的动作块。
[客户端集成](tutorial/quickstart.zh-CN.md)

<details>
<summary>展开 PI0.5 Python 示例</summary>

```python
import json
from pathlib import Path

from PIL import Image

from dexinf import Client

assets = Path("tutorial/assets")
images = {}
for camera, filename in (
    ("agentview_image", "agentview.jpg"),
    ("robot0_eye_in_hand_image", "wrist.jpg"),
):
    with Image.open(assets / filename) as image:
        images[camera] = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)

with Client("http://127.0.0.1:8001", timeout=60) as client:
    result = client.infer(
        instruction="pick up the black bowl and place it on the plate",
        images=images,
        state=json.loads((assets / "state.json").read_text()),
    )
    print(result.actions.shape)
```

</details>

## 性能

![PI0.5 端到端延迟对比。RTX 4090D 上，Dexinf 的 HTTP 往返 P50 为 32.78 ms，OpenPI/JAX 为 82.91 ms，提速 2.53 倍。图中另列 SGLang 和 FlashRT FP8 的公开数据。](docs/assets/latency.svg)

10 步采样下，Dexinf（seed 7）与 OpenPI/JAX 的 LIBERO 单轮成功率均为 **96.80%**（各 1,936/2,000）。

<details>
<summary>测试数据与说明</summary>

各组均使用 10 步采样。仅在计时范围一致时列出加速比。

| 任务 · GPU | P50 延迟口径 | 基线 | Dexinf | 加速比 |
|---|---|---:|---:|---:|
| PI0.5 LIBERO · RTX 4090D | HTTP 客户端往返 | OpenPI/JAX 82.91 ms | 32.78 ms | **2.53×** |
| [DM0.5 RoboTwin2](docs/performance.md#dm05-on-rtx-4090d) · RTX 4090D | 客户端往返 | OpenDM 112.55 ms | 91.45 ms | **1.23×** |

图中 [SGLang](https://docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5) 和 [FlashRT](https://github.com/flashrt-project/FlashRT/blob/af6b57da071cde3465082409d9a1042f476ed815/docs/thor/pi05.md#4-check-the-result) 的公开数据使用不同硬件和负载，仅供参考。

</details>

[DM1-Flash](docs/performance.md#dm1-flash) · [RTX 4090D 上的 PI0.5](docs/performance.md#pi05-libero-on-rtx-4090d) · [RTX 4090D 上的 DM0.5](docs/performance.md#dm05-on-rtx-4090d) · [H200](docs/performance.md#nvidia-h200-deployment-measurements) · [Jetson AGX Thor](docs/performance.md#jetson-agx-thor)

## 文档

[教程](tutorial/README.md) · [Docker 构建](docs/docker.zh-CN.md) · [原生服务](docs/serving.md) · [蒸馏](tutorial/distillation.zh-CN.md) · [技术文档](docs/README.md)

## 开发

Rust 服务和 GPU 源码位于 `runtime/`。Python 构建工具、训练代码和客户端位于 `dexinf/`。
[架构](docs/architecture.md) · [接入模型](docs/extending.md) · [贡献指南](CONTRIBUTING.md)

## 许可证

代码使用 [Apache-2.0](LICENSE) 许可证。模型权重和数据沿用各自的许可证。
