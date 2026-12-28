# 构建 Dexinf Docker 镜像

[English](docker.md)

在仓库根目录执行。需要 Linux x86-64 和支持 `--build-context` 的 Docker BuildKit。运行推理及生成 GPU 专用资产时，需要目标 GPU 和 NVIDIA Container Toolkit。

## 1. 构建 builder 镜像

用 [Dockerfile.build](../Dockerfile.build) 构建。镜像包含 Dexinf CLI、打包工具、CUDA 和 Rust 工具链，以及 DM1-Flash 的 RTX 4090 原生程序和库。

```bash
docker build -f Dockerfile.build -t dexinf:build-0.1.0 .
docker run --rm dexinf:build-0.1.0 --version
```

DM1-Flash 的 builder 默认编译 RTX 4090（SM 89）。构建 H100 或 RTX PRO 6000 的 bundle 时，分别传入 `--build-arg DM1_CUDA_ARCHITECTURES=90` 或 `--build-arg DM1_CUDA_ARCHITECTURES=120`。生成的原生库应与 bundle 的 `--target` 对应。组合构建（`docker build .`）及其 `--target builder` 支持相同的架构参数。修改 `Dockerfile.build` 后，运行 `python tools/docker/builder/sync_dockerfile.py` 同步根目录的 `Dockerfile`。

DM1 发布构建使用 CUDA 12.8 的 `nvcc` 和 `ptxas`，Triton 也使用同一套工具。在 Docker 外构建时，请在新的 CMake 构建目录中通过 `-DCMAKE_CUDA_COMPILER=/path/to/cuda-12.8/bin/nvcc` 指定工具链。仅在本地针对其他驱动构建时使用 `-DDEXINF_DM1_CUDA_128=OFF`。

## 2. 用 builder 生成 runtime profiles

runtime 镜像可集成 DM1-Flash、DM05 和 PI0.5 的 profiles。每个 profile 从对应目标 GPU 的完整 schema 2 execution bundle 提取原生程序、共享库和许可证。先准备所需的 bundle。

- **DM1-Flash** 可直接在 builder 中打包。将 `DM1_FLASH_DIR` 设为完整的 [权重目录](model-weights.zh-CN.md#dm1-flash)。
- **DM05** 按 [DM05 构建指南](../tutorial/dm05-inference.zh-CN.md) 生成，需匹配的 OpenDM、TensorRT 和目标 GPU。
- **PI0.5** 可下载 [现成的 execution bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md)，或按 [PI0.5 构建指南](../tutorial/pi05-inference.zh-CN.md) 生成。

```bash
mkdir -p "$PWD/bundles"
docker run --rm \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  --mount type=bind,src="$PWD/bundles",dst=/output \
  dexinf:build-0.1.0 build --model /models/dm1-flash --plan dm1/w8a16_graph \
  --target nvidia/rtx4090 --out /output/dm1
```

以下示例将三个 profile 放到同一个镜像。把 `DM05_BUNDLE` 和 `PI05_BUNDLE` 设为完整 bundle 的绝对路径。只集成部分模型时，可省去其他 bundle 的挂载和参数。`IMAGE_INPUTS` 必须位于实际目录下，工具会创建其中的 `profiles`。

```bash
IMAGE_INPUTS=$(mktemp -d "$(pwd -P)/dexinf-image-inputs.XXXXXX")
docker run --rm --entrypoint python \
  --mount type=bind,src="$PWD/bundles/dm1",dst=/input/dm1,readonly \
  --mount type=bind,src="$DM05_BUNDLE",dst=/input/dm05,readonly \
  --mount type=bind,src="$PI05_BUNDLE",dst=/input/pi05,readonly \
  --mount type=bind,src="$IMAGE_INPUTS",dst=/output \
  dexinf:build-0.1.0 /opt/dexinf/tools/docker/runtime/prepare_profiles.py \
  --out /output/profiles /input/dm1 /input/dm05 /input/pi05
```

## 3. 构建 runtime 镜像

用 [Dockerfile.runtime](../Dockerfile.runtime) 构建。它从已构建的 builder 镜像复制 DM1-Flash 原生程序和库，再加入上一步生成的 profiles。使用能读取本机镜像的默认 Docker builder。镜像包含原生推理 runtime、启动与 bundle 加载所需的字节码、动态库和许可证。模型权重和 TensorRT engine 随模型目录挂载。

```bash
docker build -f Dockerfile.runtime \
  --build-arg DEXINF_BUILD_IMAGE=dexinf:build-0.1.0 \
  --build-context "runtime-profiles=$IMAGE_INPUTS/profiles" \
  -t dexinf:runtime-0.1.1 .
docker run --rm dexinf:runtime-0.1.1 --help
```

从当前源码重新构建 runtime 后，可用 `serve-checkpoint --model /models/dm1-flash --candidate --host 0.0.0.0 --port 8081 --device cuda:0` 指定监听地址、端口和 GPU，用 `-p 8081:8081` 映射容器端口。checkpoint 默认使用 `cot`。`--dm1-mode no_cot` 和 `--dm1-mode nocot` 均选择直接输出 action 的模式。每次启动都会回收此前已停止实例的临时 checkpoint bundle。现有 Docker Hub tag 早于这些参数发布。

启动时，每个容器从 `--bundle` 指定的 `manifest.json` 读取 `family`、`model_id` 和 GPU 目标。若挂载目录只含模型资产，镜像用 `family` 和执行程序的 SHA-256 找内置 profile。

镜像组装流程适用于上述三个模型系列。运行时使用与 profile 匹配的 bundle 和 GPU，例如为 RTX 4090 D 构建的 DM05 bundle 需要 RTX 4090 D。只有 DM1-Flash 提供直接挂载原始权重的入口。启动命令见 [DM1-Flash 推理](dm1flash.zh-CN.md) 和 [execution bundle 部署](serving.md#serve-model-assets-in-docker)。

### 公开发布到 Docker Hub

公开版使用固定的 Ubuntu 24.04 基础镜像，只集成 DM1 profile。用第 2 步生成的 `bundles/dm1` 创建公开版构建上下文。

生成许可清单时，工具从 builder 的 Cargo registry 读取 crate 源码，缺少的 crate 会在线下载。离线生成时，在对应的 `docker run` 命令中将已按当前 `Cargo.lock` 准备好的 registry 挂载到 `/root/.cargo/registry`，并设置 `CARGO_NET_OFFLINE=true`。

```bash
DM1_IMAGE_INPUTS=$(mktemp -d "$(pwd -P)/dexinf-public-inputs.XXXXXX")
docker run --rm --entrypoint python \
  --mount type=bind,src="$PWD/bundles/dm1",dst=/input/dm1,readonly \
  --mount type=bind,src="$DM1_IMAGE_INPUTS",dst=/output \
  dexinf:build-0.1.0 /opt/dexinf/tools/docker/runtime/prepare_profiles.py \
  --out /output/profiles /input/dm1

docker run --rm --entrypoint /bin/sh \
  --mount type=bind,src="$PWD/tools/docker/runtime",dst=/scripts,readonly \
  --mount type=bind,src="$DM1_IMAGE_INPUTS",dst=/output \
  dexinf:build-0.1.0 -ec '
    site=$(python -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
    python /scripts/stage_native_notices.py /opt/dexinf "$site" \
      /usr/share/doc/nlohmann-json3-dev/copyright /output/notices
  '

docker build -f Dockerfile.runtime \
  --build-arg DEXINF_PUBLIC_RUNTIME=1 \
  --build-arg CUDA_RUNTIME_IMAGE=public.ecr.aws/docker/library/ubuntu@sha256:2cdbdced2e493da98397988c0b9d4da21e8d4e4294a9bda51ee17d2df95e246a \
  --build-arg UBUNTU_APT_MIRROR=http://archive.ubuntu.com/ubuntu \
  --build-arg DEXINF_BUILD_IMAGE=dexinf:build-0.1.0 \
  --build-context "runtime-profiles=$DM1_IMAGE_INPUTS/profiles" \
  --build-context "runtime-notices=$DM1_IMAGE_INPUTS/notices" \
  -t dexinf:runtime-0.1.1-dockerhub .
docker run --rm dexinf:runtime-0.1.1-dockerhub --help
```

DM05 和 PI0.5 仍用 `serve --bundle /bundle` 启动，需挂载各自的完整 bundle，其中包含 TensorRT 库和 engine。公开镜像内的第三方许可位于 `/opt/dexinf/licenses/`。[公开镜像许可及 Ubuntu 对应源码](runtime-third-party.md) · [挂载 execution bundle](serving.md#serve-model-assets-in-docker)

在 Docker Hub 概览的拉取命令旁链接公开镜像许可及对应版本的 Ubuntu 源码清单。将 `DOCKERHUB_NAMESPACE` 改为仓库所属的用户名或组织名，推送并核对 registry 返回的 digest。[公开镜像许可](runtime-third-party.md)

```bash
DOCKERHUB_NAMESPACE=your-dockerhub-namespace
PUBLIC_RUNTIME="docker.io/$DOCKERHUB_NAMESPACE/dexinf:runtime-0.1.1"
docker login
docker tag dexinf:runtime-0.1.1-dockerhub "$PUBLIC_RUNTIME"
docker push "$PUBLIC_RUNTIME"
docker buildx imagetools inspect "$PUBLIC_RUNTIME"
```
