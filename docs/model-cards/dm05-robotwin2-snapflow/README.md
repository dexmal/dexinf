---
base_model: Dexmal/DM05-robotwin2
license: gemma
tags:
  - robotics
  - vision-language-action
  - snapflow
  - safetensors
---

# DM05 RoboTwin2 SnapFlow

A one-step distilled DM05 model for RoboTwin2, derived from
[Dexmal/DM05-robotwin2](https://huggingface.co/Dexmal/DM05-robotwin2). DM05 combines a Gemma 3 vision-language backbone with a continuous-action expert.
SnapFlow reduces action sampling to one function evaluation (`snapflow1`, NFE 1).

## Model details

| Item | Value |
|---|---|
| Task | RoboTwin2 language-conditioned robot manipulation |
| Inputs | Three RGB views at 448×448: `head_camera_rgb`, `left_camera_rgb`, `right_camera_rgb`; instruction and 14D state. |
| Outputs | 50×14 absolute joint-position actions; 32 padded action dimensions internally. |
| Checkpoint precision | BF16 |
| Weight size | 11,662,629,984 bytes |
| Sampling | SnapFlow, NFE 1 |

## Download

This package is not publicly distributed. If you already have it, place the complete package at `./models/dm05-robotwin2-snapflow`, then check the included manifest.

```bash
(cd ./models/dm05-robotwin2-snapflow && sha256sum -c SHA256SUMS)
```

`model.safetensors` SHA-256:

```text
d7cfe7655a749253b7a02d00be000b3dd6dad434a231bc8707deacc64682aa4c
```

The package includes the checkpoint, configuration, tokenizer/processor, normalization statistics,
model manifest, `package.json`, and `SHA256SUMS`. TensorRT engines and the serving binary are built separately.

## Loading

This is a dexinf `model_package` export with the `frozen_initial` SnapFlow teacher recipe.
The current dexinf `optimize` adapter does not accept this recipe directly as `--model`; use a matching SnapFlow implementation.
For currently buildable base checkpoints, follow the [DM05 guide](../../../tutorial/dm05-inference.en.md).

[Measured performance and task quality](../../performance.md) describe the corresponding validated deployments.

## Intended use and limitations

Use the matching RoboTwin2 camera order, state/action convention, and supplied normalization statistics.
Changes to the embodiment, observations, or task distribution require further evaluation.

## License

The [upstream model card](https://huggingface.co/Dexmal/DM05-robotwin2) declares the Gemma license;
[Gemma terms](https://ai.google.dev/gemma/terms) apply to the derived weights.
See `LICENSE_GEMMA.txt` and `NOTICE.txt` in the package. The dexinf code license does not replace model or dataset terms.
