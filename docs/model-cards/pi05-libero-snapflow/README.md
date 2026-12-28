---
tags:
  - robotics
  - vision-language-action
  - snapflow
  - safetensors
---

# PI0.5 LIBERO SnapFlow

A one-step distilled PI0.5 model for LIBERO, derived from the
[OpenPI `pi05_libero` checkpoint](https://github.com/Physical-Intelligence/openpi#model-checkpoints).
It uses the `gemma_2b` vision-language model and `gemma_300m` action expert.
SnapFlow trains the action path with current-time and target-time conditioning; inference uses `snapflow1`, NFE 1.

## Model details

| Item | Value |
|---|---|
| Task | LIBERO language-conditioned manipulation |
| Inputs | Two 224×224 RGB views: `agentview_image`, `robot0_eye_in_hand_image`; instruction and 8D state |
| Outputs | 10×7 physical actions; 10×32 internal action tensor |
| Checkpoint precision | BF16 mixed precision; preserve FP32 conditioning and action tensors |
| Weight size | 7,481,488,672 bytes |
| Sampling | SnapFlow, NFE 1 |

## Download

This package is not publicly distributed. If you already have it, place the complete package at `./models/pi05-libero-snapflow`, then check the included manifest.

```bash
(cd ./models/pi05-libero-snapflow && sha256sum -c SHA256SUMS)
```

`model.safetensors` SHA-256:

```text
65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b
```

The package includes `model.safetensors`, `config.json`, `manifest.json`, normalization assets,
`package.json`, and `SHA256SUMS`. It contains checkpoint weights, not an executable bundle.

## Build and use

Prepare the original LIBERO Orbax checkpoint and matching vision/prefix TensorRT plans using the
[PI0.5 build tutorial](../../../tutorial/pi05-inference.en.md).
Add these options to its source-build command:

```bash
--pi05-sampling-mode snapflow1 \
--pi05-student-checkpoint ./models/pi05-libero-snapflow \
--pi05-prefix-tokens 544 \
--pi05-vision-trt-plan /path/to/vision-plan.json \
--pi05-prefix-trt-plan /path/to/prefix-plan.json
```

The current builder requires the original Orbax checkpoint as `--model`; the distilled export is
passed separately as `--pi05-student-checkpoint`. The original-weight RTX 4090D bundle is a separate artifact.
[Measured performance and task quality](../../performance.md) describe specific deployments; a rebuilt bundle needs its own validation.

## Intended use and limitations

Use the supplied LIBERO normalization and camera/action conventions. The 544-token profile accepts
at most 32 valid text tokens. Other checkpoints or deployment targets need separate engine builds and evaluation.

## License and attribution

Source weights come from [OpenPI](https://github.com/Physical-Intelligence/openpi) and include a Gemma-based backbone.
See `LICENSE_GEMMA.txt` and `NOTICE.txt` for the included Gemma terms and attribution.
Upstream model terms remain applicable; the dexinf code license does not replace them.
