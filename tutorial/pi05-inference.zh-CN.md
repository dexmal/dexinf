# PI0.5 LIBERO 推理

中文 · [English](pi05-inference.en.md)

以下命令从 PI0.5 原始 Orbax 权重构建 RTX 4090D 或 [Jetson Thor](#thor-构建) 的原生推理 bundle。预构建包暂未公开。已有 [4090D 预构建包](../docs/model-cards/pi05-libero-rtx4090d-bundle/README.md#serve)时，可直接启动服务。

## 默认 Rust source-build

先按 [固定环境](../docs/pi05-environment.md)准备 OpenPI、LeRobot、Torch/CUDA 和源码依赖：

```bash
python -m dexinf.models.pi05.checkpoint_download --out /path/to/pi05-libero-orbax
python -m dexinf inspect --model /path/to/pi05-libero-orbax --out ./pi05-identity.json
```

```bash
python -m dexinf optimize --model /path/to/pi05-libero-orbax \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --runtime-source /path/to/this-checkout \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --build-python /path/to/build-env/bin/python \
  --out ./bundles/pi05-libero-rust
```

以上命令同时编译原生 runtime，生成的 `dexinf` binary 位于
`./bundles/pi05-libero-rust/runtime/bin/dexinf`，后续 `serve` 使用这个文件。

默认构建使用 968-token BF16 legacy T10，依赖 LibTorch/CUDA/JPEG；选择 TRT 资产时另需 TensorRT。
4090D 预构建包使用独立的 Euler N=1 / TRT 配置。
已完成的 `candidate` 构建返回退出码 0，仍需独立验收；真实构建保持 `planned` 时返回 2，
并列出缺少的 requirements。显式 `--dry-run` 返回 0，仅打印计划。检查 JSON receipt 与
manifest/bundle 文件，不要把参数错误或缺依赖当成成功。

`optimize` 的通用参数如下；`inspect` 也使用相同的 `--model` 来源规则：

| 参数 | 必填 / 默认值 | 说明 |
| --- | --- | --- |
| `--model` | 必填 | 本地 PI0.5 LIBERO Orbax checkpoint，或由它导出的 base model package。目录需保留 `dexinfer-source-manifest.json`，权重和 norm stats 必须匹配注册的文件清单；上面的下载脚本会准备这些文件。当前 PI0.5 没有注册的 `hf://` 来源。 |
| `--plan` | 必填 | 本文使用 `bf16_mixed`，默认构建 BF16 原生推理路径；显式传入的 TensorRT plans 保留各自产物的精度信息。 |
| `--target` | 必填 | bundle 面向的 GPU 目标，如 `nvidia/rtx4090d` 或 `nvidia/thor`。运行时选择具体 GPU 使用 `serve --device`。 |
| `--runtime-source` | 源码安装时可自动定位 | dexinf 源码仓库根目录，包含 `Cargo.toml` 和 Rust runtime。未传时从当前安装的 dexinf 定位仓库；无法定位时必须显式传入。PI0.5 此路径不读取 `DEXINF_RUNTIME_SOURCE`。 |
| `--out` | 必填 | 输出 bundle 的目录，后续将同一路径传给 `serve --bundle`。`inspect --out` 则是可选的模型身份 JSON 文件路径，与构建输出目录含义不同。 |

## Thor 构建

以下命令在目标 Thor 的 Python 环境、仓库根目录执行。先准备支持 SM110 的
CUDA/PyTorch/TensorRT 和固定 OpenPI/LeRobot 依赖，参见
[Thor 构建说明](../docs/pi05-thor-fp8.zh-CN.md)。权重沿用上文下载的 Orbax checkpoint。

Thor 原权重使用 968 tokens，Euler 默认 10 步，可按[原权重 Euler 步数](#原权重-euler-步数)设置为 1–10 步。544-token/TRT 和 native student 组合仅适用于 RTX 4090D。

BF16：

```bash
python -m dexinf optimize \
  --model /path/to/pi05-libero-orbax \
  --plan bf16_mixed --target nvidia/thor \
  --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --out ./bundles/pi05-libero-thor-bf16
```

混合精度：准备 FlashRT 源码和配对相机校准图像 NPZ；校准数据格式见
[Thor 构建说明](../docs/pi05-thor-fp8.zh-CN.md)。

```bash
python -m dexinf optimize \
  --model /path/to/pi05-libero-orbax \
  --plan thor_fp8 --target nvidia/thor \
  --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --pi05-flashrt-root /path/to/FlashRT \
  --pi05-calibration-images /path/to/calibration-camera-pairs.npz \
  --out ./bundles/pi05-libero-thor-fp8
```

两种构建使用独立输出目录，目录需尚不存在。构建完成后核对 bundle 文件，
再使用下方统一的服务入口。

## 启动服务

将 `BUNDLE_DIR` 设为所选构建的输出目录，按[原生服务指南](../docs/serving.md#start-a-service)启动，再用[客户端示例](quickstart.zh-CN.md)发起请求。新构建使用 `--candidate`。原权重 base bundle 可按[固定输入验证](evaluation.zh-CN.md#pi05-fixed-input-parity)比较 320 个归一化输出和 70 个动作值，挂接记录后即可按普通模式启动。

## 原权重 Euler 步数

```bash
# 加入 optimize 命令：
--pi05-sampling-mode raw_euler_steps --pi05-sampling-steps 2
```

RTX 4090D 和 Thor 均支持 1–10 步。更换步数时使用新的输出目录并重新验证。

<a id="tensorrt-544"></a>

## 544 + TensorRT

```bash
--pi05-prefix-tokens 544 \
--pi05-vision-trt-plan /path/to/vision-plan.json \
--pi05-prefix-trt-plan /path/to/prefix-plan.json
```

544 保留两张真实相机，把文本物理容量限制到 32。plans 必须绑定同一 checkpoint、GPU、
校准与 engine。公共 `optimize` 只消费/校验预建 plans，尚不自动校准和生成最快 assets。

将这些选项与 `--pi05-sampling-mode raw_euler_steps --pi05-sampling-steps 2`
加入首个构建命令，即构建原权重 N=2 + 544/TRT。使用新的输出目录并独立验证。

## Native student

在首个构建命令中同时保留原始 Orbax，并增加固定 student 导出和匹配的 TRT plans：

```bash
--pi05-sampling-mode snapflow1 \
--pi05-student-checkpoint /path/to/fixed-student-export \
--pi05-prefix-tokens 544 \
--pi05-vision-trt-plan /path/to/vision-plan.json \
--pi05-prefix-trt-plan /path/to/prefix-plan.json
```

当前支持固定 30k student；其他 checkpoint 需要单独接入和验证。
详见 [PI0.5 native student](../docs/pi05-native-student.md)。
