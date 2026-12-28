# DM0.5 目标 GPU 构建

`python -m dexinf optimize` 用 OpenDM 构建或导入 vision engine，编译 native
runtime，并将执行程序、权重和 engine 打包。LIBERO 使用双相机、10-action
chunk，RoboTwin2 使用三相机、50-action chunk。

| `--plan` | `--target` | 精度 |
| --- | --- | --- |
| `bf16_mixed` | `nvidia/rtx4090d` 或 `nvidia/thor` | FP16 TensorRT vision、BF16 prefix |
| `thor_fp8` | `nvidia/thor` | FP16 TensorRT vision、FP8 prefix QKV/output、NVFP4 prefix MLP、W8A8 suffix |

原始模型使用 10 步采样。SnapFlow 构建需要由 Dexinf 导出的 `model_package`，
其中 `variant=snapflow1`，precision policy 为 `bf16_mixed`。构建器会加载并检查
四个 target-time 参数，然后打包 student 权重。[DM0.5 推理教程](../tutorial/dm05-inference.zh-CN.md)

## 构建环境

以下步骤要求已有固定 revision 的 OpenDM checkout。请按[DM05 构建环境](../tutorial/installation.zh-CN.md#dm05-构建环境)检查依赖，准备目标 GPU 工具链，并设置 `DEXINF_OPENDM_SOURCE`、`CUDA_ROOT`、`TENSORRT_ROOT` 和 `TENSORRT_LIBRARY_DIR`。在 Dexinf 仓库根目录运行下面的命令。

`TENSORRT_ROOT/include` 须包含 `NvInfer.h`，`TENSORRT_LIBRARY_DIR` 须包含
`libnvinfer.so.10`。复用 `--vision-engine` 时，随附的
`vision.engine.json` 必须与 checkpoint、相机数、GPU、TensorRT 和 PyTorch 的
CUDA 版本相符。

以下命令构建 RTX 4090D 的 BF16 bundle。在 Thor 上将 target 改为 `nvidia/thor`。
可先加 `--dry-run` 查看计划。

```bash
python -m dexinf optimize --model ./models/DM05-libero \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --runtime-source . --out ./build/libero-bf16
```

`build-record.json` 记录组件和命令，OpenDM 子进程日志位于 `build-logs/`。
构建返回 `planned` 时检查 `requirements`。完成后，使用 bundle 内的
`runtime/bin/dexinf` 启动，固定输入 parity 待验时加 `--candidate`。[启动服务](serving.md)

## Python 组件构建 API

```python
from dexinf.build import build_model
from dexinf.models import resolve_model

result = build_model(
    resolve_model("./models/DM05-libero"),
    plan="bf16_mixed",
    target="nvidia/rtx4090d",
    out="./build/libero-components",
    opendm_source="./opendm-builder",
)
print(result.to_dict())
```

该接口返回 `BuildResult`。可用 `dry_run=True` 查看所需输入，
或传入 `runtime_source` 构建 native 组件。上方 CLI 负责最终 execution bundle 的组装。

## Thor FP8 构建与组装

在支持 `sm_110a` 和 NVFP4 cuBLASLt 的 Thor 上准备以下输入：

- 与模型定义相符的 checkpoint，LIBERO 的配置为 chunk 10，RoboTwin2 为 chunk 50。
  导出器将 `config.json` 原始字节和权重哈希写入量化包的 sidecar。
- 对应的 prefix MLP 校准 JSON，`format_version=1`、`batch_size=1`、
  `layer_count=34`、`hidden_size=2560`，含每层 `mlp_input` 和 `down_input` 的激活范围。
- `dexinf-thor` 参考实现及其依赖，用于离线权重导出。参考版本和来源见
  [Thor kernels](../runtime/kernels/dm05/cuda/thor/README.md)。
- FlashRT 的 `csrc/attention/flash_attn_2_src/` 目录，其中含
  `flash_attn/flash_fwd_kernel.h` 和 `cutlass/include/`。

```bash
export THOR_WORK="$PWD/build/dm05-thor"
export THOR_CHECKPOINT=/path/to/dm05-libero-chunk10
export THOR_REFERENCE=/path/to/dexinf-thor
export THOR_CALIBRATION=/path/to/prefix-fp4-calibration.json
export FLASHRT_ROOT=/path/to/FlashRT
export THOR_BUNDLE="$THOR_WORK/bundle"

mkdir -p "$THOR_WORK"
python tools/scripts/native/export_dm05_thor_fp8.py \
  --checkpoint "$THOR_CHECKPOINT" --reference "$THOR_REFERENCE" \
  --calibration "$THOR_CALIBRATION" --out "$THOR_WORK/thor-fp8.pack"

python -m dexinf optimize --model "$THOR_CHECKPOINT" \
  --plan thor_fp8 --target nvidia/thor --runtime-source . \
  --thor-quantized-weights "$THOR_WORK/thor-fp8.pack" --out "$THOR_BUNDLE"
```

RoboTwin2 使用自己的 checkpoint 和校准，在导出命令中传 `--chunk-size 50`。
该模型需要三相机 vision engine、896/1024 prefix buckets。构建器在目标机上编译
AOT kernels，先按 SM110 验证各组件，再将基础权重包与 `thor-fp8.pack`、其
`.json` sidecar 及 vision engine 一起组装。[Native builder](../dexinf/build/native_build/runtime.py)

### 诊断共享库

固定输入回放通过 ctypes 加载 `libdm05_runtime.so`。从上一步本地构建留下的
Cargo 输出链接诊断库，确保它与 bundle 中的程序使用同一组静态库。
下面的目录匹配要求所选 bundle 来自一次新的构建。下载的部署包不包含这组编译中间产物。

```bash
export THOR_DIAGNOSTIC_LIBRARY="$THOR_WORK/diagnostics/libdm05_runtime.so"
mkdir -p "$THOR_WORK/diagnostics"
(
  set -e
  cd "$THOR_BUNDLE"/components/native/.native-build/release/build/dexinf-model-dm05-*/out/lib
  c++ -shared -Wl,-z,defs -o "$THOR_DIAGNOSTIC_LIBRARY" \
    -Wl,--whole-archive libdm05_runtime.a -Wl,--no-whole-archive \
    -Wl,--start-group libdm05_aot_bundle.a libdm05_device_weights.a \
    libdm05_cublaslt.a libdm05_tensorrt.a libdm05_weight_pack.a -Wl,--end-group \
    -L"$CUDA_ROOT/lib64" -L"$CUDA_ROOT/lib64/stubs" \
    "$TENSORRT_LIBRARY_DIR/libnvinfer.so.10" \
    -lcudart -lcuda -lcublasLt -lcublas -pthread \
    -Wl,-rpath,"$CUDA_ROOT/lib64" -Wl,-rpath,"$TENSORRT_LIBRARY_DIR"
)
```

CUDA stubs 只用于链接，加载诊断库时需要真实驱动。[ABI 头文件](../runtime/native/dm05/include/dm05_runtime.h)
规定当前版本为 11。使用同一份 `THOR_DIAGNOSTIC_LIBRARY` 进行
[固定输入回放与 HTTP 测量](native-runtime.md#thor-fp8-运行与验证)。
