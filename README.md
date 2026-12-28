![Dexinf · Native VLA inference](docs/assets/dexinf.svg)

<p align="center">
  <a href="https://hub.docker.com/r/dexmal/dexinf"><img alt="Docker" src="https://img.shields.io/badge/Docker-0.1.0-1678C2"></a>
  <a href="https://huggingface.co/Dexmal/DM1-Flash"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging_Face-DM1--Flash-FFCE47"></a>
  <a href="https://www.modelscope.cn/models/Dexmal/DM1-Flash"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-DM1--Flash-6553D7"></a>
  <a href="https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-DM1--Flash-B34056"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-138574"></a>
</p>
<p align="center">
  English · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/dm1flash.md#process-frame-schema">HTTP API</a> ·
  <a href="https://github.com/dexmal/opendm">OpenDM</a> ·
  <a href="https://www.dexmal.com/blog/dm1-flash">Technical blog</a>
</p>

**Dexinf** runs vision-language-action models on NVIDIA GPUs with a native Rust and CUDA server. Send camera images, robot state and an instruction over HTTP to get a sequence of actions. The server supports DM1-Flash, DM0.5 and PI0.5.

## Quick start

### 1. Start DM1-Flash

Run these commands from the repository root on Linux x86-64 with Docker, NVIDIA Container Toolkit, a CUDA 12.8-compatible driver and about 20 GiB of host RAM. [CLI installation](https://huggingface.co/docs/huggingface_hub/guides/cli) · [DM1-Flash weights](https://huggingface.co/Dexmal/DM1-Flash)

```bash
docker pull dexmal/dexinf:runtime-0.1.1
hf download Dexmal/DM1-Flash --local-dir ./models/dm1-flash
docker run --rm -d --name dexinf-dm1 --gpus 'device=0' -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$(realpath ./models/dm1-flash)",dst=/models/dm1-flash,readonly \
  dexmal/dexinf:runtime-0.1.1 serve-checkpoint --model /models/dm1-flash --candidate
curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

`serve-checkpoint` detects the visible GPU (RTX 4090, H100 80GB HBM3 or RTX PRO 6000 Blackwell) and uses one GPU by default. Optionally pin the matching target with `--target nvidia/rtx4090`. [GPU selection and multi-GPU settings](docs/dm1flash.md#gpu-selection)

`--candidate` lets the server load a newly built bundle before its fixed-input parity record is attached. It still verifies the bundle files and target GPU.

### 2. Request PiperX actions

Use `POST /v1/infer` with JSON or multipart. Send `mode`, `robot_type`, `output` and `state_space` in the body. The PiperX example returns 50 rows of 14 values in `actions`. Set `mode=cot` to include generated text.

```bash
curl -fsS http://127.0.0.1:8000/v1/infer \
  -F mode=no_cot -F robot_type=piperx -F output=tcp \
  -F 'text=pick up the blue block' -F state_space=joint \
  -F 'states=<docs/examples/dm1flash/states.json' \
  -F image=@docs/examples/dm1flash/head.png \
  -F image=@docs/examples/dm1flash/left.png \
  -F image=@docs/examples/dm1flash/right.png
```

The [Python client](examples/dm1flash/infer.py) uses the same endpoint. Add `--transport json` for JSON. `POST /process_frame` is an alias for `POST /v1/infer`. The original `/no_cot/piperx/tcp/process_frame` and query URLs remain available.

Stop the container with `docker stop --time 180 dexinf-dm1`. [All nine robot profiles and the HTTP schema](docs/dm1flash.md#process-frame-schema) · [Image licenses and corresponding source](docs/runtime-third-party.md)

## DM0.5 and PI0.5

| Model | Build and serve | Weights and assets |
| --- | --- | --- |
| DM0.5 LIBERO / RoboTwin2 | [Inference guide](tutorial/dm05-inference.en.md) · [Legacy builder requirements](tutorial/installation.en.md) | [LIBERO](https://huggingface.co/Dexmal/DM05-libero) · [RoboTwin2](https://huggingface.co/Dexmal/DM05-robotwin2) |
| PI0.5 LIBERO | [Build from original weights](tutorial/pi05-inference.en.md) | Prebuilt bundles and build inputs are not publicly distributed |

<a id="call-from-python"></a>

### Python client example

Install the client with `python -m pip install -e .`, start the
[PI0.5 service](docs/serving.md#start-a-service) with `--port 8001`,
and run the example from the checkout root. It sends two 224×224 images and a synthetic 8D
state. The response is a `(10, 7)` action chunk. [Client integration](tutorial/quickstart.en.md)

<details>
<summary>Show the PI0.5 Python example</summary>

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

## Performance

![PI0.5 end-to-end latency. Dexinf achieved a 2.53× speedup on RTX 4090D with a 32.78 ms HTTP round trip versus 82.91 ms for OpenPI/JAX. The chart also covers SGLang and FlashRT FP8.](docs/assets/latency.svg)

At 10 sampling steps, Dexinf (seed 7) and OpenPI/JAX each achieved **96.80% LIBERO success** in a single run (1,936/2,000 each).

<details>
<summary>Benchmark details</summary>

All rows use 10 sampling steps. Speedups are shown only where both measurements cover the same operation.

| Workload · GPU | P50 latency | Baseline | Dexinf | Speedup |
|---|---|---:|---:|---:|
| PI0.5 LIBERO · RTX 4090D | HTTP round trip | OpenPI/JAX 82.91 ms | 32.78 ms | **2.53×** |
| [DM0.5 RoboTwin2](docs/performance.md#dm05-on-rtx-4090d) · RTX 4090D | Client round trip | OpenDM 112.55 ms | 91.45 ms | **1.23×** |

The chart includes published results from [SGLang](https://docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5) and [FlashRT](https://github.com/flashrt-project/FlashRT/blob/af6b57da071cde3465082409d9a1042f476ed815/docs/thor/pi05.md#4-check-the-result) for context. Their hardware and workloads differ from the RTX 4090D test.

</details>

[DM1-Flash](docs/performance.md#dm1-flash) · [PI0.5 on RTX 4090D](docs/performance.md#pi05-libero-on-rtx-4090d) · [DM0.5 on RTX 4090D](docs/performance.md#dm05-on-rtx-4090d) · [H200](docs/performance.md#nvidia-h200-deployment-measurements) · [Jetson AGX Thor](docs/performance.md#jetson-agx-thor)

## Documentation

[Tutorials](tutorial/README.md) · [Docker builds](docs/docker.md) · [Native serving](docs/serving.md) · [Distillation](tutorial/distillation.en.md) · [Technical reference](docs/README.md)

## Development

The Rust server and GPU code are under `runtime/`. Python build tools, training code, and the
client are under `dexinf/`. [Architecture](docs/architecture.md) · [Adding a model](docs/extending.md) · [Contributing](CONTRIBUTING.md)

## License

Code is licensed under [Apache-2.0](LICENSE). Model weights and data retain their respective licenses.
