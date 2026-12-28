# 蒸馏工作流

中文 · [English](distillation.en.md)

## 先选模型族

| 模型 | 训练入口 | 部署入口 |
|---|---|---|
| DM05 | `python -m dexinf distill` | `select → export → optimize → serve` |
| PI0.5 | `python -m dexinf.distill.pi05_runner` | 原始 Orbax + `--pi05-student-checkpoint` → Rust bundle |

## DM05

下面的 LIBERO 命令假定已经由固定 OpenDM/LIBERO 数据管线生成真实 prepared batches 和
`manifest.json`。公共 `python -m dexinf prepare-data` 目前只实现 RoboTwin2 原始 JSONL/video 适配，
不能从 LIBERO 原始数据自动生成这里的 manifest。训练环境还需安装与固定 OpenDM 兼容的
PyTorch、Transformers 和 safetensors；项目基础依赖或通用 extra 不包办这组 pins。

```bash
python -m dexinf distill --model /path/to/DM05-libero \
  --recipe dm05-libero/snapflow \
  --data ./data/libero-prepared/manifest.json \
  --run-dir ./runs/dm05flash-libero
```

使用 `select` 绑定候选与独立 confirmation 记录，再用 `export --variant snapflow1` 导出。
数据、recipe、DDP/FSDP 和 warm start 见 [distillation.md](../docs/distillation.md)。RoboTwin2 原始
数据索引见 [robotwin2-data.md](../docs/robotwin2-data.md)。generic CLI 当前构造 DM05 adapter。

```bash
python -m dexinf select --run-dir ./runs/dm05flash-libero \
  --quality-baseline /path/to/DM05-libero \
  --protocol dm05-libero/selection-confirmation \
  --selection-records ./eval/candidate-*.json \
  --confirmation-record ./eval/selected-confirmation.json \
  --baseline-record ./eval/baseline-confirmation.json \
  --out ./runs/dm05flash-libero/selection.json

python -m dexinf export --selection ./runs/dm05flash-libero/selection.json \
  --variant snapflow1 --out ./models/dm05flash-libero

python -m dexinf optimize --model ./models/dm05flash-libero \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --out ./bundles/dm05flash-libero
```

RoboTwin2 从原始 JSONL/video 建 manifest 后可用 DDP 训练。先复制内置基础
`dexinf/models/dm05/recipes/dm05-robotwin2--snapflow.json`，只把
`distributed` 改为 `ddp`；所有字段及约束见
[`SnapFlowRecipe`](../dexinf/distill/config.py)：

```bash
python -m dexinf prepare-data --model /path/to/DM05-robotwin2 \
  --jsonl-dir ./data/robotwin2.0 --image-dir ./data/robotwin2.0/video \
  --opendm-source /path/to/pinned-opendm \
  --batch-size 8 --world-size 8 \
  --sampling frame-replacement --sampling-seed 42 \
  --out ./data/robotwin2-manifest.json

torchrun --standalone --nproc-per-node=8 -m dexinf distill \
  --model /path/to/DM05-robotwin2 \
  --recipe ./robotwin2-ddp.json \
  --data ./data/robotwin2-manifest.json \
  --run-dir ./runs/dm05flash-robotwin2
```

精度策略、manifest 和配方边界见上述参考文档。

## PI0.5

```bash
python -m dexinf.distill.pi05_runner \
  --source /path/to/official-converted-checkpoint \
  --data /path/to/libero-data \
  --data-manifest /path/to/manifest.json \
  --definition dexinf/models/pi05/definitions/pi05-libero.json \
  --recipe docs/examples/pi05-libero-snapflow-online2.json \
  --run-dir /path/to/new-run --max-updates 100
```

这是独立 runner，不是 generic `python -m dexinf distill`。先跑短 probe，检查导出/重载和固定输入，再单独
安排完整训练与闭环评测。通用方法与 PI0.5 固定 recipe 约束见
[One-step distillation](../docs/distillation.md)，native 接入见
[pi05-native-student.md](../docs/pi05-native-student.md)。
