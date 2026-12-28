# Build Dexinf Docker images

[中文](docker.zh-CN.md)

Run these commands from the repository root on Linux x86-64 with Docker BuildKit and `--build-context` support. Running inference or generating GPU-specific assets requires the target GPU and NVIDIA Container Toolkit.

## 1. Build the builder image

[Dockerfile.build](../Dockerfile.build) packages the Dexinf CLI, bundle tools, CUDA and Rust toolchains, and the native DM1-Flash executable and library for RTX 4090.

```bash
docker build -f Dockerfile.build -t dexinf:build-0.1.0 .
docker run --rm dexinf:build-0.1.0 --version
```

The builder compiles DM1-Flash for RTX 4090 (SM 89) by default. For H100 or RTX PRO 6000, pass `--build-arg DM1_CUDA_ARCHITECTURES=90` or `--build-arg DM1_CUDA_ARCHITECTURES=120` respectively. Match the compiled native library to the bundle's `--target`. The combined build (`docker build .`) and its `--target builder` accept the same architecture argument. After editing the builder stages in `Dockerfile.build`, run `python tools/docker/builder/sync_dockerfile.py` to update `Dockerfile`.

DM1 release builds require CUDA 12.8 for both `nvcc` and the Triton `ptxas` assembler. When building outside Docker, select the toolkit with `-DCMAKE_CUDA_COMPILER=/path/to/cuda-12.8/bin/nvcc` in a clean CMake build directory. Use `-DDEXINF_DM1_CUDA_128=OFF` only for local builds targeting a different driver.

## 2. Prepare runtime profiles inside the builder

The runtime image can include profiles for DM1-Flash, DM05, and PI0.5. Each profile takes the native executable, libraries, and license notices from a complete schema 2 execution bundle for the target GPU. Prepare the bundles you want to include.

- **DM1-Flash** can be packaged in the builder. Set `DM1_FLASH_DIR` to the complete [weights directory](model-weights.en.md#dm1-flash).
- **DM05** needs matching OpenDM and TensorRT versions and the target GPU. See the [DM05 build guide](../tutorial/dm05-inference.en.md).
- **PI0.5** can use a [prebuilt execution bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md). See the [PI0.5 build guide](../tutorial/pi05-inference.en.md) to build your own.

```bash
mkdir -p "$PWD/bundles"
docker run --rm \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  --mount type=bind,src="$PWD/bundles",dst=/output \
  dexinf:build-0.1.0 build --model /models/dm1-flash --plan dm1/w8a16_graph \
  --target nvidia/rtx4090 --out /output/dm1
```

This example includes all three profiles. Set `DM05_BUNDLE` and `PI05_BUNDLE` to the absolute paths of the complete bundles. To include fewer profiles, omit the corresponding mounts and arguments. The tool creates `profiles` under the mounted output directory.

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

## 3. Build the runtime image

[Dockerfile.runtime](../Dockerfile.runtime) copies the DM1-Flash executable and library from the builder image and adds the generated profiles. Use the default Docker builder with access to the local image store. The image contains the native runtime, bytecode for startup and bundle loading, shared libraries, and license notices. Mount model weights and TensorRT engines at deployment time.

```bash
docker build -f Dockerfile.runtime \
  --build-arg DEXINF_BUILD_IMAGE=dexinf:build-0.1.0 \
  --build-context "runtime-profiles=$IMAGE_INPUTS/profiles" \
  -t dexinf:runtime-0.1.1 .
docker run --rm dexinf:runtime-0.1.1 --help
```

With a runtime rebuilt from this checkout, `serve-checkpoint --model /models/dm1-flash --candidate --host 0.0.0.0 --port 8081 --device cuda:0` selects the native listening address, port and GPU. Map the same container port with `-p 8081:8081`. The checkpoint default mode is `cot`. Both `--dm1-mode no_cot` and `--dm1-mode nocot` select action-only mode. Each launch reclaims temporary checkpoint bundles from earlier stopped instances. The existing Docker Hub tag predates these options.

Each container reads `family`, `model_id`, and the GPU target from the manifest selected by `--bundle`. For asset-only bundles, the image looks up the built-in profile by family and executable SHA-256.

The same assembly flow supports all three families. Each deployment still needs assets and hardware that match its profile. For example, a DM05 bundle built for RTX 4090 D requires an RTX 4090 D. DM1-Flash can also be served directly from its weights. See [DM1-Flash inference](dm1flash.md) and [serving execution bundles](serving.md#serve-model-assets-in-docker).

### Publish to Docker Hub

The public image uses a pinned Ubuntu 24.04 base and includes only DM1 profiles. Use `bundles/dm1` from step 2 to prepare its build context.

The notice generator reads crate sources from the builder's Cargo registry and downloads missing crates. To run it offline, mount a registry populated for this checkout's `Cargo.lock` at `/root/.cargo/registry` and set `CARGO_NET_OFFLINE=true` on the `docker run` that generates the notices.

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

Serve DM05 and PI0.5 with `serve --bundle /bundle` by mounting their complete execution bundles, including TensorRT libraries and engines. Dexinf, PyTorch, and NVIDIA license notices are in `/opt/dexinf/licenses/`. [Public image terms and Ubuntu corresponding source](runtime-third-party.md) · [Mount an execution bundle](serving.md#serve-model-assets-in-docker)

Link the public image terms and matching Ubuntu source inventory next to the pull command in the Docker Hub overview. Set `DOCKERHUB_NAMESPACE` to the repository owner, then push and check the registry digest. [Public image terms](runtime-third-party.md)

```bash
DOCKERHUB_NAMESPACE=your-dockerhub-namespace
PUBLIC_RUNTIME="docker.io/$DOCKERHUB_NAMESPACE/dexinf:runtime-0.1.1"
docker login
docker tag dexinf:runtime-0.1.1-dockerhub "$PUBLIC_RUNTIME"
docker push "$PUBLIC_RUNTIME"
docker buildx imagetools inspect "$PUBLIC_RUNTIME"
```
