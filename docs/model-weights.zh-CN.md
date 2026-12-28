# 模型权重与部署资产

[English](model-weights.en.md)

下载完整的 checkpoint 目录，保留配置、tokenizer 和归一化统计。Bundle 还包含目标 GPU 对应的原生库和 engine。

| 模型 | 原权重 | 构建与推理 |
| --- | --- | --- |
| DM1-Flash | [Hugging Face](https://huggingface.co/Dexmal/DM1-Flash) | [Docker 指南](dm1flash.zh-CN.md) |
| DM05 LIBERO | [Hugging Face](https://huggingface.co/Dexmal/DM05-libero) | [DM05 指南](../tutorial/dm05-inference.zh-CN.md) |
| DM05 RoboTwin2 | [Hugging Face](https://huggingface.co/Dexmal/DM05-robotwin2) | [DM05 指南](../tutorial/dm05-inference.zh-CN.md) |
| PI0.5 LIBERO | [OpenPI checkpoint](../tutorial/pi05-inference.zh-CN.md) | [PI0.5 指南](../tutorial/pi05-inference.zh-CN.md) |

<a id="dm1-piperx"></a>

## DM1-Flash

按 [Hugging Face 下载步骤](dm1flash.zh-CN.md#download-dm1-flash) 获取权重，把 `model.safetensors`、`config.json`、`tokenizer.json` 和 `norm_stats.json` 保存在同一目录。使用提前构建的 bundle 时，按其 manifest 中记录的路径挂载权重。历史模型 `dm1-3view-120k` 使用单独的 checkpoint。

## 蒸馏模型和预构建资产

下列资产暂未公开。格式和依赖见各 model card。

- DM05 SnapFlow 的 [LIBERO](model-cards/dm05-libero-snapflow/README.md) 和 [RoboTwin2](model-cards/dm05-robotwin2-snapflow/README.md) 模型需配套的 SnapFlow 实现。
- [PI0.5 SnapFlow](model-cards/pi05-libero-snapflow/README.md) 通过 `--pi05-student-checkpoint` 加载，构建时同时需要原始 Orbax checkpoint。
- PI0.5 LIBERO RTX 4090D 的 [build inputs](model-cards/pi05-libero-rtx4090d-build-inputs/README.md) 和 [execution bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md) 均使用原权重和 Euler NFE 1。

## 权重身份

| 权重版本 | 文件 | SHA-256 |
|---|---|---|
| DM1-Flash | `model.safetensors` | `50308caf259a0daad51c87037279b4915ab5099d3d8410747f6a2d73c6fbdd3c` |
| DM05 LIBERO 原权重 | `model.safetensors` | `575d0d8e0f75822e95f7adf3a5e62a7c331da0b82e6fc3efeea19ef1b927353f` |
| DM05 LIBERO 蒸馏模型 | `model.safetensors` | `f9fb5059f5c9dfb8a3e3c667dd6724294df36a28ec55311eaef4e5d60384ca6e` |
| DM05 RoboTwin2 原权重 | `model.safetensors` | `74e8dbb475148080e35ede3f6823322eb6a0b061c8f843a932a4c4ce879bd282` |
| DM05 RoboTwin2 蒸馏模型 | `model.safetensors` | `d7cfe7655a749253b7a02d00be000b3dd6dad434a231bc8707deacc64682aa4c` |
| PI0.5 LIBERO 蒸馏模型 | `model.safetensors` | `65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b` |
| PI0.5 RTX 4090D build inputs / bundle | `candidate/model/weights.safetensors` / `model/weights.safetensors` | `edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029` |

权重许可见各 model card。[性能实测](performance.md)
