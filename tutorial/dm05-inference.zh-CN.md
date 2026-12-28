# DM05 推理

中文 · [English](dm05-inference.en.md)

本文覆盖 RTX 4090D 和 Jetson AGX Thor，先介绍 RTX 4090D 流程，
Thor 见[构建流程](#thor-构建)。构建需要下文环境指南中指定的 OpenDM 源码。

## 从模型构建 bundle

先完成 [Installation 的 DM05 构建环境](installation.zh-CN.md#dm05-构建环境)，固定 OpenDM 并设置
`DEXINF_OPENDM_SOURCE`、`CUDA_ROOT`、`TENSORRT_ROOT` 和
`TENSORRT_LIBRARY_DIR`，再运行下面的模型检查与构建。

用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 下载完整的 checkpoint。

```bash
hf download Dexmal/DM05-libero --revision 25a8e0d38a8eaeaae41a44d7b4a2378fd8ce1088 --local-dir ./models/dm05-libero

python -m dexinf inspect --model ./models/dm05-libero
python -m dexinf optimize \
  --model ./models/dm05-libero \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --runtime-source . \
  --out ./bundles/dm05-libero
```

`optimize` 会编译原生 runtime，并将唯一的 `dexinf` binary 打包到
`./bundles/dm05-libero/runtime/bin/dexinf`；Python 安装步骤本身不生成该文件。
RoboTwin2 使用 `Dexmal/DM05-robotwin2`，revision 为 `bef09062f8d9744b7691d0a5db4e23834e46071e`。下载到单独的目录，并将完整目录传给 `--model`。

上述构建生成 vision engine，Prefix MLP 使用 BF16。内部 Rust 编译为：

```text
cargo build --locked --release -p dexinf-runtime \
  --features native-runtime --bin dexinf
```

HF 模型需安装 `.[hub]`，并固定 revision：

```bash
python -m dexinf optimize --model hf://Dexmal/DM05-libero \
  --revision 25a8e0d38a8eaeaae41a44d7b4a2378fd8ce1088 \
  --plan bf16_mixed --target nvidia/rtx4090d --out ./bundles/dm05-libero
```

`optimize` 的常用参数如下；`inspect` 也使用相同的 `--model` 和 `--revision`：

| 参数 | 必填 / 默认值 | 说明 |
| --- | --- | --- |
| `--model` | 必填 | 输入模型来源，可以是本地 checkpoint / model package 目录，或已注册的 `hf://` 模型地址。本地目录需包含上文列出的模型文件。 |
| `--revision` | HF 来源默认使用注册版本 | 固定 HF 模型的不可变 commit，保证下载内容可复现；本地模型按文件内容识别，不接受此参数。 |
| `--plan` | 必填 | 构建时采用的精度方案。本文使用 `bf16_mixed`：vision 为 FP16 TensorRT engine，Prefix MLP 为 BF16；Thor 量化路径使用 `thor_fp8`，详见 [构建说明](../docs/build.zh-CN.md)。 |
| `--target` | 必填 | bundle 面向的 GPU 目标，如本文的 `nvidia/rtx4090d` 或 Thor 的 `nvidia/thor`。它决定构建架构及兼容性要求；运行时选择具体 GPU 使用 `serve --device`。 |
| `--runtime-source` | 可选，源码安装时可自动定位 | dexinf 源码仓库根目录，需包含 `Cargo.toml` 和原生构建工具。示例中的 `.` 表示在仓库根目录执行；也可通过 `DEXINF_RUNTIME_SOURCE` 设置。 |
| `--out` | 必填 | 输出 bundle 的目录，包含 manifest、模型产物和原生 runtime；启动服务时将同一路径传给 `--bundle`。 |

已完成的 `candidate` 构建返回退出码 0；真实构建仍为 `planned` 时返回 2，并列出缺少的
requirements。显式 `--dry-run` 返回 0，仅打印计划。验收状态通过 JSON 单独表达；检查
manifest/文件，不要用 `|| true` 隐藏错误。精度选择和已验证的 vision engine 复用见 [构建说明](../docs/build.zh-CN.md)。

## Thor 构建

以下命令在目标 Thor 的仓库根目录执行，先按[构建环境](../docs/build.zh-CN.md#构建环境)
准备固定 OpenDM、支持 SM110 的 CUDA/Triton、TensorRT 和 Rust 工具链。

BF16：

```bash
python -m dexinf optimize \
  --model ./models/dm05-libero \
  --plan bf16_mixed --target nvidia/thor \
  --runtime-source . \
  --out ./bundles/dm05-libero-thor-bf16
```

混合精度：先按[Thor FP8 构建说明](../docs/build.zh-CN.md#thor-fp8-构建与组装)，
从同一份 LIBERO chunk-10 checkpoint 导出量化权重包，保留对应的 `.json` sidecar，
并准备 FlashRT 源码。然后构建：

```bash
export FLASHRT_ROOT=/path/to/FlashRT
python -m dexinf optimize \
  --model /path/to/dm05-libero-chunk10 \
  --plan thor_fp8 --target nvidia/thor \
  --thor-quantized-weights /path/to/thor-fp8.pack \
  --runtime-source . \
  --out ./bundles/dm05-libero-thor-fp8
```

两种精度分别构建 bundle，完成后使用下方统一的服务入口。

## 启动服务

RTX 4090D 和 Thor 使用[统一原生服务入口](../docs/serving.md)。将 `BUNDLE_DIR` 设为对应构建的 `--out` 目录。

新 candidate 先显式开发联调：

```bash
BUNDLE_DIR=./bundles/dm05-libero
LD_LIBRARY_PATH="$BUNDLE_DIR/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
"$BUNDLE_DIR/runtime/bin/dexinf" serve \
  --bundle "$BUNDLE_DIR" --candidate \
  --device cuda:0 --host 127.0.0.1 --port 8000
```

`serve` 参数说明：

| 参数 | 必填 / 默认值 | 说明 |
| --- | --- | --- |
| `--bundle` | 必填 | 已构建的 bundle 根目录，对应 `optimize --out`，其中包含 manifest 及运行产物。 |
| `--device` | `cuda:0` | 推理使用的 CUDA 设备，格式为 `cuda:N`，其中 `N` 为设备序号。所选 GPU 需与 bundle 的构建目标兼容。 |

命令前的 `LD_LIBRARY_PATH` 用于找到所选 bundle 的 `runtime/lib` 中的共享库，
并保留原有路径；binary 和 `--bundle` 都使用同一个 `BUNDLE_DIR`。

固定输入 parity/validation 已写入同一个 bundle 后，使用普通入口：

```bash
LD_LIBRARY_PATH="$BUNDLE_DIR/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
"$BUNDLE_DIR/runtime/bin/dexinf" serve \
  --bundle "$BUNDLE_DIR" \
  --device cuda:0 --host 127.0.0.1 --port 8000
```

当前公共 DM05 CLI 可以生成 candidate 和导出 OpenDM 参考，但没有把首次 native fixed-input
对照结果自动挂入 bundle 的通用 attach 命令。按[固定输入比较](../docs/parity.zh-CN.md)生成和审查
参考；其中公共 `export_opendm_reference.py` 当前只覆盖公开的 10-NFE base，DM05Flash student
需要其专用参考/发布流程。在专用流程补齐 sidecar 前保持 `--candidate`。`python -m dexinf validate`
本身要求 parity 已经通过，不能用来创建首次 parity；也不要手工把状态改成 `passed`。

正式 execution bundle 由 Rust server 处理 HTTP，GPU 路径使用 C++/CUDA、TensorRT/AOT。
DM05Flash 按实际输入长度首次 capture CUDA Graph；首次请求和新 shape 不能计入稳态结果。
已经有完整 bundle 时无需再次运行 `optimize`。闭环质量另行评测，不由 `serve` 自动证明。

## 输入约定

| 模型 | image keys | state | actions |
|---|---|---:|---:|
| DM05 LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8D | `10×7` |
| DM05 RoboTwin2 | `head_camera_rgb`, `left_camera_rgb`, `right_camera_rgb` | 14D | `50×14` absolute qpos |

客户端例子见[上手与集成](quickstart.zh-CN.md)。外部 dexbotic-benchmark 客户端负责 LIBERO 原始
相机翻转和 quaternion 到 axis-angle；服务不重复变换。LIBERO 和 RoboTwin2 都通过
`/process_frame` 评测兼容入口调用同一个模型实例，运行方法见[评测与验收](evaluation.zh-CN.md)。
