# Offline builder image layer

This Dockerfile adds dexinf to a caller-selected, immutable GPU build image.
It does not claim to install or validate CUDA, TensorRT, OpenDM, or native build
dependencies. The base image must already contain compatible PyTorch/CUDA and
the pinned OpenDM `fast-infer` dependencies described in the [DM0.5 build guide](../../../docs/build.zh-CN.md#构建环境).

```bash
docker build -f tools/docker/builder/Dockerfile \
  --build-arg BASE_IMAGE="$BUILDER_BASE_IMAGE_DIGEST" \
  -t dexinf-builder .
docker run --rm --gpus 'device=0' \
  -v "$OPENDM_CHECKOUT:/opt/opendm:ro" \
  -v "$MODEL_ROOT:/models:ro" \
  -v "$OUTPUT_ROOT:/output" dexinf-builder \
  optimize --model /models/DM05-libero --plan bf16_mixed \
  --target nvidia/rtx4090d \
  --out /output/libero
```

This legacy build requires a clean checkout of the unpublished OpenDM revision pinned by the builder, including its Git metadata. No checkpoint,
credentials or generated engine is baked into the image.
This image layer has CPU command/contract tests; its real GPU build has not yet
been validated as a released image.
