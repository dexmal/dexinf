# Distillation workflow

English · [中文](distillation.zh-CN.md)

Training produces candidate student weights. Export, native fixed-input parity,
closed-loop quality and measured service latency are separate steps.

| Family | Training entry | Deployment path |
| --- | --- | --- |
| DM05 | `python -m dexinf distill` | Select → export → optimize → bundle executable |
| PI0.5 | `python -m dexinf.distill.pi05_runner` | Original Orbax + fixed student export → Rust bundle |

## DM05 LIBERO

Prepare the [DM05 training environment](installation.en.md#dm05-build-environment)
and real prepared batches from the pinned OpenDM/LIBERO data pipeline. Public
`prepare-data` currently supports **RoboTwin2 raw JSONL/video only**; it cannot create
a LIBERO manifest from raw episodes.

The prepared manifest has `kind: snapflow_prepared_batches` and binds source model,
dataset/transform revisions, norm/processor assets and batch hashes. Each batch must
contain `input_ids`, `attention_mask`, `token_type_ids`, `pixel_values`, `action` and
`action_mask`. Actions are normalized `[B,chunk,32]`; unused dimensions are zero and
masked. The complete English [data and method contract](../docs/distillation.md)
specifies camera order, tokenization, quantile normalization and episode-tail behavior.

```bash
python -m dexinf distill --model /path/to/DM05-libero \
  --recipe dm05-libero/snapflow \
  --data ./data/libero-prepared/manifest.json \
  --run-dir ./runs/dm05flash-libero
```

Use a new run directory. Exports retain source/recipe/data identities but contain no
optimizer/RNG resume state. `--init-from` is a verified weights-only warm start with a
fresh optimizer and step counter; it is not exact resume.

Evaluate candidates with the [external closed-loop client](evaluation.en.md), retaining
identity-bound records. Bind selection and an independent confirmation run before
exporting:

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
  --runtime-source . --out ./bundles/dm05flash-libero
```

`select` consumes real evaluation records; it does not automatically submit evaluations.
`export` cannot turn an original model into a trained student by changing `--variant`.
Deploy the resulting candidate through [Native serving](../docs/serving.md), retaining
its student-specific parity/quality requirements.

## DM05 RoboTwin2 raw data and distributed training

Stage the nested task/setting/episode JSONL and matching videos, then generate OpenDM's
absolute-path `index_cache.json`. Never replace indexed files during training. Prepare
a manifest that matches launch batch size and world size:

```bash
python -m dexinf prepare-data --model /path/to/DM05-robotwin2 \
  --jsonl-dir ./data/robotwin2.0 --image-dir ./data/robotwin2.0/video \
  --opendm-source /path/to/pinned-opendm \
  --batch-size 8 --world-size 8 \
  --sampling frame-replacement --sampling-seed 42 \
  --out ./data/robotwin2-manifest.json
```

Copy `dexinf/models/dm05/recipes/dm05-robotwin2--snapflow.json` to
`./robotwin2-ddp.json` and change `distributed` to `ddp`. Keep other recipe/data
constraints consistent, then launch:

```bash
torchrun --standalone --nproc-per-node=8 -m dexinf distill \
  --model /path/to/DM05-robotwin2 --recipe ./robotwin2-ddp.json \
  --data ./data/robotwin2-manifest.json --run-dir ./runs/dm05flash-robotwin2
```

Replacement sampling requires an explicit seed; balanced
`task-setting-episode-replacement` additionally requires nested RoboTwin2 data. DDP
and FSDP1 require matched per-rank microbatches and reject uneven input instead of
silently dropping it. Validate the target CUDA/distributed environment first. The
English [raw-data guide](../docs/robotwin2-data.md) specifies transforms, sampling,
50-step absolute actions and the six-tensor loader.

## PI0.5 fixed recipe

Use the [pinned OpenPI/LeRobot environment](../docs/pi05-environment.md), a verified
original PyTorch conversion with its normalization assets, and the fully staged
`physical-intelligence/libero` dataset. Its data manifest must record a fixed 40-character
revision and file paths/sizes; verify object hashes during staging. The dataset reader
uses the official transforms and episode-clamped future actions, preserving all
10×32 targets. It is not a generic raw-data downloader.

```bash
JAX_PLATFORMS=cpu python -m dexinf.distill.pi05_runner \
  --source /path/to/official-converted-checkpoint \
  --data /path/to/libero-data --data-manifest /path/to/manifest.json \
  --definition dexinf/models/pi05/definitions/pi05-libero.json \
  --recipe docs/examples/pi05-libero-snapflow-online2.json \
  --run-dir /path/to/new-run --max-updates 100
```

This is a dedicated runner, not generic `python -m dexinf distill`. It requires a
single GPU, global batch 4, accumulation 1, mixed branches, AdamW with FP32 master
parameters, TF32 disabled and uniform time sampling. JAX remains on CPU for data
utilities. The frozen prefix and four target-time tensors are part of the export
contract. `--max-updates` is bounded to `[2, recipe.steps]`; the supplied formal recipe
uses 30,000 updates. A short probe checks bootstrap, export/reload and fixed-noise
outputs; it does not establish closed-loop quality.

Every invocation starts from the original conversion. Student exports contain complete
weights and assets, not optimizer/RNG/sampler resume state. The current public native
student build accepts only the registered fixed 30k student and its matching assets;
a newly trained export does not automatically acquire native-build support or parity.
Follow the [PI0.5 inference guide](pi05-inference.en.md#sampling-and-optimized-assets)
and English [native student contract](../docs/pi05-native-student.md) for that boundary.
