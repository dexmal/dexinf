# 安装与构建环境

中文 · [English](installation.en.md)

使用 Docker 推理 DM1-Flash，直接按[快速开始](../docs/dm1flash.zh-CN.md)操作。以下步骤用于安装 Python 客户端和从源码构建 bundle。

<a id="当前源码线"></a>

## 安装 Python 工具和客户端

在 Linux 上从仓库根目录执行，使用 Python 3.10 或更高版本。PI0.5 源码构建使用 Python 3.11。

```bash
python -m pip install -e .
python -m dexinf --version
python -m dexinf models
```

<a id="部署产物"></a>

使用 `hf://` 获取 DM05 时，再运行 `python -m pip install -e '.[hub]'`。服务可执行文件位于构建好的 bundle 内的 `runtime/bin/dexinf`。[启动服务](../docs/serving.md)

## DM05 构建环境

在目标 GPU 上准备配套的 PyTorch、CUDA、TensorRT、CMake 3.22+、C++20 和 Rust 1.97.1。旧版 DM0.5 builder 依赖未公开的 OpenDM revision。以下步骤仅适用于已有对应干净 checkout 的用户。DM1-Flash 可直接使用 [Docker 镜像](../docs/dm1flash.zh-CN.md)。

```bash
export DEXINF_OPENDM_SOURCE="$PWD/opendm-builder"
```

在 RTX 4090D 上，OpenDM 的 `fast-infer` extra 固定了 TensorRT 10.8.0.43、ONNX 1.21.0 和 Triton 3.6.0。将下面的路径改为机器上 CUDA 和 TensorRT 的实际安装位置。TensorRT 头文件、Python 绑定、运行库需与构建 engine 时的版本一致。

```bash
python -m pip install -e './opendm-builder[fast-infer]'
export CUDA_ROOT=/usr/local/cuda
export TENSORRT_ROOT=/path/to/tensorrt
export TENSORRT_LIBRARY_DIR=/path/to/tensorrt/lib
```

Thor 使用[下方 JetPack 环境](#jetson-agx-thor)。运行蒸馏时，再按固定版本的 OpenDM 安装 Transformers、safetensors 等训练依赖并准备训练数据。

用 `optimize --dry-run` 查看计划。实际构建缺少依赖时，CLI 返回状态 `planned`、退出码 2，并列出缺少的 requirements。[DM05 构建与推理](dm05-inference.zh-CN.md)

## PI0.5 环境

从原始 Orbax checkpoint 构建时，请按 [PI0.5 源码构建环境](../docs/pi05-environment.md)安装固定版本的 OpenPI、LeRobot、Transformers 补丁和 native 依赖。RTX 4090D 使用 PyTorch 2.7.1+cu126、Pillow 11.2.1、libjpeg-turbo 3.1.0（JPEG ABI 6.2）和 CUDA 12.8 编译器。`pi05` extra 提供 SentencePiece。单独准备构建环境时，在其中安装相同 revision 的 Dexinf，并用 `--build-python` 指定解释器。

复用已转换的资产时，按 [asset kit 宿主环境](../docs/pi05-environment.md#host-environment-for-a-prebuilt-pi05-asset-kit)准备即可。

<a id="thor-环境补充"></a>

## Jetson AGX Thor

在 aarch64 目标机上构建，使用支持 SM110 的 PyTorch 和 Triton。JetPack 7.0 提供 CUDA 13.0 和 TensorRT 10.13。安装 OpenDM 时保留 JetPack 配套版本。[JetPack 7.0](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.0)

```bash
export CUDA_ROOT=/usr/local/cuda
export TENSORRT_ROOT=/usr
export TENSORRT_LIBRARY_DIR=/usr/lib/aarch64-linux-gnu
```

`thor_fp8` 需要 `sm_110a`、支持 NVFP4 的 cuBLASLt 和 FlashRT FA2/CUTLASS 头文件。DM05 还需要对应 checkpoint 的 FP4 校准文件和导出的量化权重，PI0.5 需要成对相机校准图像。构建 DM05 BF16 时可省略 FP8 资产和 FlashRT。[DM05 Thor 构建](../docs/build.zh-CN.md#thor-fp8-构建与组装) · [PI0.5 Thor 构建](pi05-inference.zh-CN.md#thor-构建)
