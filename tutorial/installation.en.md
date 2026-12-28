# Installation and build environments

English · [中文](installation.zh-CN.md)

To serve DM1-Flash with Docker, follow the [DM1-Flash quick start](../docs/dm1flash.md). The steps below install the Python client and tools for building bundles from source.

## Install the Python tools and client

Run from the checkout on Linux with Python 3.10 or later. PI0.5 source builds use Python 3.11.

```bash
python -m pip install -e .
python -m dexinf --version
python -m dexinf models
```

For `hf://` DM05 sources, install `python -m pip install -e '.[hub]'`. The server executable comes with the built bundle at `runtime/bin/dexinf`. [Native serving](../docs/serving.md)

## DM05 build environment

Build on the target GPU with compatible PyTorch, CUDA, TensorRT, CMake 3.22+, C++20 and Rust 1.97.1. The legacy DM0.5 builder depends on an unpublished OpenDM revision. Continue only if you already have the matching clean checkout. DM1-Flash runs directly from the [Docker image](../docs/dm1flash.md).

```bash
export DEXINF_OPENDM_SOURCE="$PWD/opendm-builder"
```

On RTX 4090D, the OpenDM `fast-infer` extra pins TensorRT 10.8.0.43, ONNX 1.21.0 and Triton 3.6.0. Set the paths to your installed CUDA and TensorRT development files. The TensorRT headers, Python bindings and libraries must match the version used to build the engine.

```bash
python -m pip install -e './opendm-builder[fast-infer]'
export CUDA_ROOT=/usr/local/cuda
export TENSORRT_ROOT=/path/to/tensorrt
export TENSORRT_LIBRARY_DIR=/path/to/tensorrt/lib
```

On Thor, use the [JetPack stack below](#jetson-agx-thor). For distillation, install the training dependencies required by the pinned OpenDM checkout, including Transformers and safetensors, and prepare the training data.

Run `optimize --dry-run` to inspect the plan. If a real build has missing requirements, the CLI lists them and returns exit code 2 with status `planned`. [DM05 build and inference](dm05-inference.en.md)

## PI0.5 build environment

For an original Orbax checkpoint, use the [PI0.5 source-build environment](../docs/pi05-environment.md). It pins OpenPI, LeRobot, Transformers patches and native dependencies. The 4090D stack uses PyTorch 2.7.1+cu126, Pillow 11.2.1 with libjpeg-turbo 3.1.0 (JPEG ABI 6.2), and the CUDA 12.8 compiler. The `pi05` extra supplies SentencePiece. If the build uses a separate Python environment, install the same Dexinf revision there and select it with `--build-python`.

For converted assets, use the smaller [prebuilt asset-kit environment](../docs/pi05-environment.md#host-environment-for-a-prebuilt-pi05-asset-kit).

## Jetson AGX Thor

Build on aarch64 with SM110-capable PyTorch and Triton. JetPack 7.0 provides CUDA 13.0 and TensorRT 10.13. Install OpenDM against that stack so its x86 dependency pins do not override JetPack. [JetPack 7.0](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.0)

```bash
export CUDA_ROOT=/usr/local/cuda
export TENSORRT_ROOT=/usr
export TENSORRT_LIBRARY_DIR=/usr/lib/aarch64-linux-gnu
```

The `thor_fp8` recipe needs `sm_110a`, NVFP4 cuBLASLt and FlashRT FA2/CUTLASS headers. DM05 takes a checkpoint-specific FP4 calibration file and its exported quantized weights. PI0.5 takes paired camera calibration images. For DM05 BF16, omit FP8 assets and FlashRT. [DM05 Thor](dm05-inference.en.md#thor) · [PI0.5 Thor](pi05-inference.en.md#thor)
