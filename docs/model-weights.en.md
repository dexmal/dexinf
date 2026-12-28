# Model weights and deployment assets

[中文](model-weights.zh-CN.md)

Use the complete checkpoint directory, including the configuration, tokenizer and normalization statistics. Bundles also include target-specific native libraries and engines.

| Model | Original weights | Build and serve |
| --- | --- | --- |
| DM1-Flash | [Hugging Face](https://huggingface.co/Dexmal/DM1-Flash) | [Docker guide](dm1flash.md) |
| DM05 LIBERO | [Hugging Face](https://huggingface.co/Dexmal/DM05-libero) | [DM05 guide](../tutorial/dm05-inference.en.md) |
| DM05 RoboTwin2 | [Hugging Face](https://huggingface.co/Dexmal/DM05-robotwin2) | [DM05 guide](../tutorial/dm05-inference.en.md) |
| PI0.5 LIBERO | [OpenPI checkpoint](../tutorial/pi05-inference.en.md#download-and-build-on-rtx-4090d) | [PI0.5 guide](../tutorial/pi05-inference.en.md) |

<a id="dm1-piperx"></a>

## DM1-Flash

Use the [Hugging Face download step](dm1flash.md#download-dm1-flash). Keep `model.safetensors`, `config.json`, `tokenizer.json`, and `norm_stats.json` together. For a prebuilt execution bundle, mount the weights at the path recorded in its manifest. The historical `dm1-3view-120k` model uses a separate checkpoint.

## Distilled models and prebuilt assets

The following packages are not publicly distributed. The model cards describe their formats and dependencies.

- DM05 SnapFlow for [LIBERO](model-cards/dm05-libero-snapflow/README.md) and [RoboTwin2](model-cards/dm05-robotwin2-snapflow/README.md). These exports require a matching SnapFlow implementation.
- [PI0.5 SnapFlow](model-cards/pi05-libero-snapflow/README.md). Build with `--pi05-student-checkpoint` and the original Orbax checkpoint.
- PI0.5 LIBERO RTX 4090D [build inputs](model-cards/pi05-libero-rtx4090d-build-inputs/README.md) and [execution bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md). Both use the original weights and Euler NFE 1.

## Weight identity

| Weights | File | SHA-256 |
|---|---|---|
| DM1-Flash | `model.safetensors` | `50308caf259a0daad51c87037279b4915ab5099d3d8410747f6a2d73c6fbdd3c` |
| DM05 LIBERO original | `model.safetensors` | `575d0d8e0f75822e95f7adf3a5e62a7c331da0b82e6fc3efeea19ef1b927353f` |
| DM05 LIBERO distilled | `model.safetensors` | `f9fb5059f5c9dfb8a3e3c667dd6724294df36a28ec55311eaef4e5d60384ca6e` |
| DM05 RoboTwin2 original | `model.safetensors` | `74e8dbb475148080e35ede3f6823322eb6a0b061c8f843a932a4c4ce879bd282` |
| DM05 RoboTwin2 distilled | `model.safetensors` | `d7cfe7655a749253b7a02d00be000b3dd6dad434a231bc8707deacc64682aa4c` |
| PI0.5 LIBERO distilled | `model.safetensors` | `65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b` |
| PI0.5 RTX 4090D build inputs / bundle | `candidate/model/weights.safetensors` / `model/weights.safetensors` | `edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029` |

Weight licenses are listed on the model cards. [Performance and quality](performance.md)
