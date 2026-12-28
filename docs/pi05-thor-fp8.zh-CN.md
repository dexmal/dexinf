# PI0.5 on Jetson AGX Thor

## Thor Rust 服务

PI0.5 LIBERO 在 Thor 上支持 `bf16_mixed` 和 `thor_fp8`。两者使用原始
Orbax checkpoint，保留 18 层 prefix、18 层 action expert 和 10-action chunk。
默认采样为 10 步 Euler，可用 `--pi05-sampling-mode raw_euler_steps
--pi05-sampling-steps N` 选择 1–10 步。构建和启动命令见
[中文教程](../tutorial/pi05-inference.zh-CN.md#thor-构建)或[英文教程](../tutorial/pi05-inference.en.md#thor)。

输入固定为 968 tokens，即三个 256-token 图像槽位和最多 200 个文本 tokens。
两路真实相机参与计算，第三个槽位由 attention mask 屏蔽。Rust runtime 分别捕获
prefix 和 expert CUDA Graph，并在 GPU 上传递 KV。Thor 的 execution bundle
使用 SM110 的库和 engine。4090D 的 compact layout、TRT plans 和 student
构建选项仅适用于对应的 4090D 配置。

| 阶段 | `thor_fp8` 的执行方式 |
| --- | --- |
| 双相机 vision | TensorRT，54 个 MLP Linear 使用 FP8 Q/DQ，attention 和 projector 保留 FP16 |
| Prefix QKV / output | cuBLASLt E4M3，合并 QKV GEMM，共用输入量化结果 |
| Prefix MLP | Block-16 NVFP4，每层有两个经校准的激活范围 |
| Prefix attention | FA2，使用 PI0.5 的双向 mask |
| Expert | INT8 QKV、output 和 MLP，Triton AOT attention，保留 GELU 的 BF16 舍入 |
| Expert normalization | 缓存各时间步的 conditioning 和 AdaRMS modulation |

`thor_fp8` 需要 FlashRT 头文件、TensorRT 和校准图像。校准 NPZ 的
`pixel_values` 为偶数张 NCHW RGB 图像，数值范围为 `[-1,1]`，每相邻两张
组成一对相机输入。构建器使用 LIBERO 指令和 224×224 图像，记录 17 层的
NVFP4 范围、engine 和运行库。更换任务分布后需重新校准并评估动作质量。

已有 Thor Rust 检查覆盖 BF16/FP8 启动、HTTP 推理和固定噪声回放。
Thor 的跨实现数值误差、正式时延和 LIBERO 闭环成功率仍待验证，尤其要检查
NVFP4 prefix MLP 的动作偏差。新 bundle 的固定输入比较与 parity 挂接见
[评测教程](../tutorial/evaluation.zh-CN.md#pi05-fixed-input-parity)。

## Python candidate 诊断

要在 Python 中分别检查 vision export、量化和 native stages，可以从
[LeRobot 的 PI0.5 checkpoint](https://huggingface.co/lerobot/pi05_libero_base/tree/5fcf06fc42b6717e22ab885fd381a096574b12c7)
构建 diagnostic candidate。它采用 OpenPI 的 10-action 配置、tokenizer 和
normalization。转换器校验源权重 SHA-256，将 811 个推理 tensor 转为 BF16，
并校验 effective weight digest。

在 Thor 上使用装有 CUDA 13+ PyTorch、TensorRT、safetensors、Transformers
4.53.2 及 OpenPI 补丁的 Python 环境。OpenPI 源码固定到
`650c5b0283a49c42784fb5055a0507da2c6d347d`。[补丁安装步骤](pi05-environment.md)
中 RTX 4090D 的 Torch wheel 仅适用于 SM89。以下命令从 dexinf 根目录运行。
准备至少 25 GiB 供下载、转换和 vision export 使用，另为每份 bundle 预留约 8 GiB。

```bash
export PI05_WORK="$PWD/build/pi05-thor"
export PI05_OPENPI_DIR=/path/to/pinned-openpi
export FLASHRT_ROOT=/path/to/FlashRT
export PI05_CALIBRATION=/path/to/calibration-camera-pairs.npz
export TMPDIR="$PI05_WORK/tmp"
mkdir -p "$TMPDIR" "$PI05_WORK/checkpoint"

hf download lerobot/pi05_libero_base model.safetensors \
  --revision 5fcf06fc42b6717e22ab885fd381a096574b12c7 \
  --local-dir "$PI05_WORK/checkpoint"
curl -fL https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json \
  -o "$PI05_WORK/checkpoint/norm_stats.json"
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o "$PI05_WORK/checkpoint/paligemma_tokenizer.model"

python -m tools.scripts.pi05_import_hf \
  --checkpoint "$PI05_WORK/checkpoint" \
  --norm-stats "$PI05_WORK/checkpoint/norm_stats.json" \
  --tokenizer "$PI05_WORK/checkpoint/paligemma_tokenizer.model" \
  --out "$PI05_WORK/model"
python -m tools.scripts.pi05_export_candidate_vision \
  --model "$PI05_WORK/model" --openpi "$PI05_OPENPI_DIR" --out "$PI05_WORK/vision"
python -m dexinf.models.pi05.building.verify_vision \
  --artifact "$PI05_WORK/vision/pi05-vision.ts" \
  --fixture "$PI05_WORK/vision/vision-fixture.npz" --out "$PI05_WORK/vision-verify.json"
```

以下构建器编译 16 个 native stage 库、生成双相机 TensorRT engine、校准
NVFP4 并组装 Python candidate。输出目录必须尚不存在。

```bash
python -m dexinf.models.pi05.building.thor \
  --model "$PI05_WORK/model" --vision "$PI05_WORK/vision/pi05-vision.ts" \
  --report "$PI05_WORK/vision/report.json" --flashrt-root "$FLASHRT_ROOT" \
  --calibration-images "$PI05_CALIBRATION" --out "$PI05_WORK/candidate"

python -m tools.scripts.pi05_candidate_native_server \
  --bundle "$PI05_WORK/candidate" --device cuda:0 --host 127.0.0.1 --port 8000
```

`/v1/model` 应返回 `linear_precision: thor_fp8`、`vision_backend: tensorrt`、
`prefix_buckets: [968]` 和 `nvfp4_activation_scaling: calibrated`。已有匹配的组件时，可用 `python -m dexinf.models.pi05.candidate_bundle` 组包，
其中 `--native` 指定 stage 库，`--vision-engine` 和 `--quantization` 指定 engine 和校准文件。

诊断已注册的 SnapFlow student 时，先用 `python -m dexinf.models.pi05.building.student_weights`
的 `--checkpoint`、`--base-candidate` 和 `--out` 导出 student 权重，再将输出目录传给
`candidate_bundle --model`。native 库需要包含 target-time 和单步 update 算子。
[PI0.5 student 的权重与采样约定](pi05-native-student.md)
