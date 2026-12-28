---
license: gemma
tags:
  - robotics
  - vision-language-action
  - snapflow
  - safetensors
---

# DM05 LIBERO SnapFlow

A one-step distilled DM05 checkpoint for LIBERO; the preserved manifest records its teacher and training provenance.
[DM05 LIBERO](https://huggingface.co/Dexmal/DM05-libero) provides model-family background.
DM05 combines a Gemma 3 vision-language backbone with a continuous-action expert.
SnapFlow reduces action sampling to one function evaluation (`snapflow1`, NFE 1).

## Model details

| Item | Value |
|---|---|
| Task | LIBERO language-conditioned robot manipulation |
| Inputs | Two RGB views at 448×448: `agentview_image`, `robot0_eye_in_hand_image`; instruction and 8D state. |
| Outputs | 10×7 physical actions; 32 padded action dimensions internally. |
| Checkpoint precision | BF16/FP32 mixed tensors; retain the saved tensor dtypes |
| Weight size | 13,389,466,800 bytes |
| Sampling | SnapFlow, NFE 1 |

## Download

This package is not publicly distributed. If you already have it, place the complete package at `./models/dm05-libero-snapflow`, then check the included manifest.

```bash
(cd ./models/dm05-libero-snapflow && sha256sum -c SHA256SUMS)
```

`model.safetensors` SHA-256:

```text
f9fb5059f5c9dfb8a3e3c667dd6724294df36a28ec55311eaef4e5d60384ca6e
```

The package includes the checkpoint, configuration, tokenizer/processor, normalization statistics,
model manifest, `package.json`, and `SHA256SUMS`. TensorRT engines and the serving binary are built separately.

## Loading

This is an OpenDM SnapFlow checkpoint export (SnapFlow schema 2), requiring a matching
[OpenDM](https://github.com/dexmal/opendm) implementation with SnapFlow support.
The current dexinf `optimize` adapter requires a current model-package recipe and cannot load this export directly as `--model`.
For currently buildable base checkpoints, follow the [DM05 guide](../../../tutorial/dm05-inference.en.md).

[Measured performance and task quality](../../performance.md) describe the corresponding validated deployments.

## Intended use and limitations

Use the matching LIBERO camera order, state/action convention, and supplied normalization statistics.
Changes to the embodiment, observations, or task distribution require further evaluation.

## License

The [upstream model card](https://huggingface.co/Dexmal/DM05-libero) declares the Gemma license;
[Gemma terms](https://ai.google.dev/gemma/terms) apply to the derived weights.
See `LICENSE_GEMMA.txt` and `NOTICE.txt` in the package. The dexinf code license does not replace model or dataset terms.
