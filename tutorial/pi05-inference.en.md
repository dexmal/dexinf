# PI0.5 LIBERO inference

English · [中文](pi05-inference.zh-CN.md)

RTX 4090D and Jetson AGX Thor both produce execution bundles for the shared Rust
service. Start with the English [installation guide](installation.en.md). If you already have the
[prebuilt 4090D bundle](../docs/model-cards/pi05-libero-rtx4090d-bundle/README.md#serve), you can serve it directly. This bundle is not publicly distributed. The commands below build from the original Orbax checkpoint.

## Download and build on RTX 4090D

Prepare the complete [pinned build environment](../docs/pi05-environment.md), including
OpenPI/LeRobot, the installed Transformers patches, the build interpreter, and clean
SentencePiece/libjpeg-turbo sources. Run from the dexinf checkout:

```bash
python -m dexinf.models.pi05.checkpoint_download --out /path/to/pi05-libero-orbax
python -m dexinf inspect --model /path/to/pi05-libero-orbax --out ./pi05-identity.json

python -m dexinf optimize --model /path/to/pi05-libero-orbax \
  --plan bf16_mixed --target nvidia/rtx4090d --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --runtime-source /path/to/this-checkout \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --build-python /path/to/build-env/bin/python \
  --out ./bundles/pi05-libero-rust
```

The downloader uses the registered inventory's object generations, sizes and SHA-256
values and writes `dexinfer-source-manifest.json` only after verification. Keep this
file with the checkpoint. PI0.5 has no registered `hf://` source; the input is the
pinned Orbax directory or its exported base model package.

Use a new output directory for every build. The default is BF16, 968 tokens and the
original ten-step Euler sampler, requiring LibTorch/CUDA/JPEG; TensorRT is additionally
required for explicit TRT assets. The prebuilt 4090D bundle uses the original weights with Euler N=1 and TensorRT.
`--runtime-source` can be autodetected for a source installation; this PI0.5 path does
not read `DEXINF_RUNTIME_SOURCE`. `--build-python` must name the prepared build
environment when it differs from the frontend.

A completed candidate returns exit code 0. A real build still `planned` returns 2;
`--dry-run` intentionally prints a plan and returns 0. Read the JSON receipt and check
bundle files. Candidate status leaves parity and task quality pending.

## Thor

Use an SM110-capable CUDA 13+ PyTorch environment with the same pinned OpenPI/LeRobot
sources and Transformers patches. Keep Pillow 11.2.1 with libjpeg-turbo 3.1.0 / ABI
6.2 and the pinned SentencePiece/libjpeg sources from the
[English environment recipe](../docs/pi05-environment.md#rust-build-and-serving-environment);
its 4090D Torch 2.7.1+cu126 pin does not apply to Thor. Install matching TensorRT C++
headers/libraries and Python bindings for FP8. A Thor PyTorch installation needing
cuDSS may require `/usr/lib/aarch64-linux-gnu/libcudss/13` on the build interpreter's
`LD_LIBRARY_PATH`; the finished native model records its runtime providers.

BF16:

```bash
python -m dexinf optimize --model /path/to/pi05-libero-orbax \
  --plan bf16_mixed --target nvidia/thor --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --runtime-source . \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --build-python /path/to/thor-build-env/bin/python \
  --out ./bundles/pi05-libero-thor-bf16
```

For mixed precision, additionally provide FlashRT FA2/CUTLASS headers and an NPZ
containing `pixel_values`: an even number of NCHW RGB images, adjacent images forming
a camera pair, normalized to `[-1,1]`. Calibration resizes them to 224×224 and uses the
fixed LIBERO prompt set. New task distributions need fresh calibration and quality
validation.

```bash
python -m dexinf optimize --model /path/to/pi05-libero-orbax \
  --plan thor_fp8 --target nvidia/thor --pi05-auto-build \
  --openpi-source /path/to/pinned-openpi \
  --pi05-lerobot-source /path/to/pinned-lerobot \
  --runtime-source . \
  --pi05-sentencepiece-source /path/to/sentencepiece \
  --pi05-libjpeg-source /path/to/libjpeg-turbo \
  --pi05-flashrt-root /path/to/FlashRT \
  --pi05-calibration-images /path/to/calibration-camera-pairs.npz \
  --build-python /path/to/thor-build-env/bin/python \
  --out ./bundles/pi05-libero-thor-fp8
```

Thor public builds use 968 tokens and default to Euler 10. They also support explicit
original-weight Euler 1–10, but reject compact layouts, student exports and SM89 TRT
plans. The 4090D asset-kit/provider-vendoring route is not a Thor packaging shortcut.

## Sampling and optimized assets

Add `--pi05-sampling-mode raw_euler_steps --pi05-sampling-steps 2` to an optimize
command to select an explicit original-weight Euler count from 1 through 10. Every
profile has its own bundle identity and needs validation.

On **4090D**, compact/TRT builds can additionally use:

```text
--pi05-prefix-tokens 544
--pi05-vision-trt-plan /path/to/vision-plan.json
--pi05-prefix-trt-plan /path/to/prefix-plan.json
```

544 preserves both real cameras and limits valid text to 32 tokens. Plans must match
the checkpoint, target, calibration and engines. The public builder consumes verified
prebuilt plans; it does not automatically produce the fastest calibrated assets.

For the supported fixed 30k student on 4090D, retain the original Orbax `--model` and
use `--pi05-sampling-mode snapflow1 --pi05-student-checkpoint /path/to/student-export`,
plus its matching 544-token/TRT plans. Other student checkpoints need separate support
and validation. Training/export contracts are in [Distillation](distillation.en.md)
and the English [native student reference](../docs/pi05-native-student.md).

## Serve and validate

The executable is `<out>/runtime/bin/dexinf`. Set `BUNDLE_DIR` to the selected output
and follow [Native serving](../docs/serving.md), initially with `--candidate`.
The [client guide](quickstart.en.md) prepares the required two 224×224 RGB images and
8D state; the response is a `10×7` action chunk.

For original-weight `base` bundles, the shared
[execution smoke and parity attachment procedure](evaluation.en.md#pi05-fixed-input-parity)
checks complete normalized/final outputs on both targets. Its attachment command
validates an existing passing smoke record; it does not run the model or prove task
quality. Student bundles require student-specific reference evidence. Ordinary startup
can omit `--candidate` only once this exact bundle has the required parity record.

Run closed-loop LIBERO evaluation through the external client described in
[Evaluation](evaluation.en.md), and use [Benchmarking](benchmarking.en.md) for latency.
