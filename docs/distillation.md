# One-step SnapFlow distillation

`dexinf` owns the SnapFlow loss, training loop and portable student export. The
DM05 runner loads the model through a pinned OpenDM checkout; PI0.5 has a
separate PyTorch runner because its data and checkpoint contracts differ.
Training produces student candidates. Native parity and closed-loop quality
remain separate release gates.

## DM05 CLI and Python API

Install dexinf, PyTorch, Transformers, safetensors and the
[pinned OpenDM checkout](../tutorial/installation.en.md) in one environment. A DM05 run accepts prepared safetensors
batches, or RoboTwin2 JSONL/video through the raw-data adapter.

```bash
python -m dexinf distill \
  --model ./models/DM05-libero \
  --recipe dm05-libero/snapflow \
  --data ./data/libero-prepared/manifest.json \
  --run-dir ./runs/libero-snapflow
```

Use `DM05-robotwin2`, `dm05-robotwin2/snapflow` and matching data for
RoboTwin2. The equivalent API is:

```python
from dexinf.models import resolve_model, load_recipe
from dexinf.distill import run_distillation

source = resolve_model("./models/DM05-libero")
run = run_distillation(
    source,
    load_recipe("dm05-libero/snapflow"),
    "./data/libero-prepared/manifest.json",
    "./runs/libero-snapflow",
    device="cuda",
)
```

The run directory must not already exist. It contains `run.json`,
`metrics.jsonl` and complete `checkpoint-*` model packages. Exports bind the
source, recipe, dataset manifest and implementation hashes, but contain no
optimizer/RNG state. `--init-from` is a verified weights-only warm start with a
fresh optimizer and step counter; exact resume is intentionally unsupported.

## Method contract

The schema-v2 DM05 method is:

1. Strictly load the base checkpoint, add only the target-time input/output
   projections, seed their initialization, and zero the output projection so
   bootstrap velocity is unchanged.
2. Freeze the VLM. Train the action expert, action projections, existing time
   MLP and target-time MLP. Reuse one frozen visual/text prefix per microbatch.
3. Sample action-shaped noise and time `t`. Flow matching uses
   `x_t=(1-t)*action+t*noise`, conditioning `(t,t)` and target `noise-action`.
4. Shortcut targets come from two detached online-model half steps. The
   student predicts the one-step velocity with current time 1 and target 0.
5. Apply the recipe's velocity clip and action mask to teacher updates,
   predictions and targets. Normalize each sample loss by its valid elements,
   then mix flow-matching and shortcut losses with the recipe weight.
6. One-NFE inference computes `noise - clipped(F(noise,1,0))`, applies the
   mask, then crops and denormalizes through the model definition.

The implementation records suffix invocations and sample-equivalents
separately. Mixed or homogeneous branch plans must represent `fm_fraction`
exactly in every optimizer window, including a short epoch tail.

## Prepared-data contract

Every safetensors batch contains exactly these tensors:

| Tensor | Requirement |
|---|---|
| `input_ids`, `attention_mask`, `token_type_ids` | `[B,L]` integer/bool token inputs |
| `pixel_values` | finite `[B*cameras,3,448,448]`, sample-major camera order |
| `action` | finite normalized `[B,chunk,32]` |
| `action_mask` | bool or 0/1, broadcastable to `action`, nonempty per sample |

The manifest has `kind: snapflow_prepared_batches` and binds `model_id`, source
model hash, immutable dataset/transform revisions, preprocessing geometry,
normalization assets and every batch file hash. LIBERO uses two cameras, 8D
state, `chunk=10` and 7 physical action dimensions. RoboTwin2 uses three
cameras, tokenized 14D state, `chunk=50` and 14 action dimensions. Remaining
internal dimensions are zero and masked. Producers must reproduce the public
transform, camera order, prompt/tokenization, q01/q99 normalization and episode
tail policy; structural validation alone cannot prove those values correct.

RoboTwin2 raw-data preparation and its six-tensor loader are documented in
[robotwin2-data.md](robotwin2-data.md).

## Distributed launch

Copy the packaged recipe JSON, change only the intended fields such as
`distributed`, and pass its path to the same command:

```bash
torchrun --standalone --nproc-per-node=2 -m dexinf distill \
  --model ./models/DM05-robotwin2 --recipe ./robotwin2-ddp.json \
  --data ./data/robotwin2-manifest.json --run-dir ./runs/robotwin2-ddp
```

`ddp` synchronizes every microstep and detects unused parameters. `fsdp1`
keeps the frozen VLM outside sharding, wraps the action expert, and gathers
full exported state. Prepared batch count must be a multiple of world size and matching
ranks must receive equal microbatches; uneven input is rejected rather than
dropped. Validate CUDA DDP/FSDP1 on the target environment before production.

Optional recipe fields are defined and validated in
[`dexinf/distill/config.py`](../dexinf/distill/config.py):

| Area | Fields |
|---|---|
| loss/branches | `fm_fraction`, `shortcut_weight`, `branch_mode`, `velocity_clip` |
| execution | `batch_size`, `gradient_accumulation_steps`, `distributed`, `precision_policy` |
| optimizer | `optim`, `learning_rate`, `weight_decay`, `max_grad_norm`, optimizer-specific fields |
| schedule/export | `steps`, `warmup_steps`, `scheduler`, `export_every`, `seed` |

## PI0.5 runner

PI0.5 uses its dedicated fixed-recipe runner:

```bash
python -m dexinf.distill.pi05_runner \
  --source ./models/pi05-converted --data ./data/libero \
  --data-manifest ./data/libero/manifest.json \
  --definition dexinf/models/pi05/definitions/pi05-libero.json \
  --recipe docs/examples/pi05-libero-snapflow-online2.json \
  --run-dir ./runs/pi05-snapflow --max-updates 100
```

The current runner requires single-GPU, global batch 4, mixed branches, AdamW
with FP32 master parameters, TF32 disabled and uniform time sampling; it rejects
recipe drift before loading data. The prefix remains frozen and the four
target-time tensors are required in every student export. Exports are complete
weights-only packages and are not resumable optimizer checkpoints. Native
sampling/loading details are in [pi05-native-student.md](pi05-native-student.md).

Evaluate an exported student with the corresponding reference service before
native packaging. See [SnapFlow reference evaluation](snapflow-evaluation.md)
for RoboTwin2 and the [evaluation tutorial](../tutorial/evaluation.en.md) for the
release evidence layers.
