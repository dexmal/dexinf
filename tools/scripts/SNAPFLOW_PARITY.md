# Fixed-noise RoboTwin student comparison

Run these diagnostics in the pinned OpenDM/Torch/CUDA/TensorRT environment. Use
an actual dexinf `model_package` student and its `bf16_mixed` ExecutionBundle.
The exporter loads the real `ReferencePolicy` and `DM05DistillationAdapter`,
including trained target-time weights and the one-step sampler. It substitutes
only `Gemma3Model.get_image_features` with OpenDM's `DM05VisionTensorRTRunner`.
Both implementations therefore use the bundle's same FP16 vision engine bytes;
the remaining Python computation uses the student's BF16 weights.

```bash
python tools/scripts/export_snapflow_reference.py \
  --opendm-source /opendm --model /student --bundle /bundle \
  --request /input/request.json --noise-bf16 /output/student-noise.bf16 \
  --output /output/student-reference
```

`--request` is the captured dataset request with `text`, `states` (14 floats),
and `images` (three relative PNG/JPEG paths in Head/Left wrist/Right wrist order).
Alternatively use `--requests DIR --split validation --limit N` with its
`index.json`. Nondefault robot/speed/control metadata is rejected because the
native wire does not carry these overrides. Omitting `--noise-bf16` generates
CPU BF16 noise with `--seed` and saves the exact 3200 bytes to `noise.bf16`.
Do not regenerate that noise on CUDA from the same integer seed.

`--bundle` validates its inventory and binds the exact source content, precision
plan, engine and manifest byte digest. The optional `--vision-engine` alone is
useful before assembly, but cannot bind a later native result to the same source.
Python 3.10 needs `tomli` to read the bundle TOML (included in the tested builder
image). No engines are built and no inventoried bundle assets are changed.

The exported case includes original images/request, named-camera
`native-request.json`, input IDs/masks/types, processor float32 pixels, exact
FP16 vision input/output, normalized state, action mask, full normalized FP32
50×32 actions, and denormalized absolute 50×14 qpos. The FP16 vision input comes
directly from processor pixels, avoiding ReferencePolicy's usual intermediate
BF16 pixel cast. This is a diagnostic vision substitution, so these results must
be distinguished from the all-PyTorch reference used for closed-loop quality.

Each case's `manifest.json` also uses the existing Rust `verify-golden` format.
For that CPU-only command, write a temporary TOML containing the following
fields. The two empty runtime paths satisfy the legacy config parser and are
not read by `verify-golden`:

```toml
model_dir = "/student"
weight_pack = ""
vision_engine = ""
```

Then run:

```bash
cargo run --offline -p dexinf-runtime --bin dexinf -- verify-golden \
  --model /student \
  --golden-dir /output/student-reference/case-000 \
  --norm-stats /student/norm_stats.json
```

Run native inference with the exported request and exact exported noise. Create
a new empty directory for every diagnostic invocation; native dumps use exclusive
file creation. The dump increases graph work and is unsuitable for latency
measurement.

```bash
mkdir /output/student-native-dump
DM05_DEBUG_DUMP_DIR=/output/student-native-dump \
  /bundle/runtime/bin/dexinf infer \
  --bundle /bundle --candidate --device cuda:0 \
  --request /output/student-reference/case-000/native-request.json \
  --noise-bf16 /output/student-reference/noise.bf16 \
  --out /output/student-native-actions.json

python tools/scripts/compare_snapflow_reference.py \
  --reference /output/student-reference --case case-000 \
  --native-actions /output/student-native-actions.json \
  --native-dump /output/student-native-dump \
  --out /output/student-comparison.json
```

The CPU comparator checks noise, response shape/case/model and bound bundle
identity. It requires ABI10 `action_output.json` metadata and validates the
sampling mode, dtype, exact filenames, shape and byte lengths of both actions
and velocity. Public SnapFlow must provide actual `action_a.f32` and
`linear_update.f32` files; BF16 files or mixed output formats are rejected.
Historical ABI9 dumps without this metadata require an explicit
`--legacy-bf16-dump` option. That option cannot override existing metadata.

It reports full and effective normalized errors, auxiliary BF16 bit mismatches,
and denormalized qpos errors. The main comparison uses the unmodified FP32
`normalized_actions.npy`: the public output projection executes `linear_fp32`
even when weights and noise are BF16. `rounded_reference_actions.bf16` is an
explicit artificial cast, used only in `rounded_reference_auxiliary`; it must
never replace the primary reference. Native FP32 values are also artificially
rounded only for this auxiliary bit comparison; the record reports both
rounding errors separately. Signed zeros compare numerically equal but differ
in that auxiliary bit count. Masked dimensions must be zero in both implementations.
It does not select tolerances, certify closed-loop quality, or write parity PASS.
The native dump itself carries no request signature; retain its unique directory
and command provenance with the comparison record. Native bucket padding and
AOT attention can differ numerically from eager Python; inspect the first
persistent divergence before deciding whether any observed error is acceptable.

For a small boundary audit, add `--layer-boundaries` to a new exporter invocation.
This observes the actual first prefix and suffix layers, selected KV/suffix
layers 0/1/last, conditioning and final suffix hidden state. It preserves the
attention backend and input length. The CPU observer test checks unchanged
full FP32 actions and hook cleanup. Exported `boundaries.json` records the
original tensor dtype, shape and hash.

```bash
python tools/scripts/compare_snapflow_boundaries.py \
  --boundaries /output/student-boundaries/case-000/boundaries \
  --native-dump /output/student-native-dump \
  --prefix-length 880 --bucket 896 --out /output/boundary-comparison.json
```

The comparator crops the native bucket on its sequence axis before comparison.
For the recorded 880-token/b896 case, `diagnose_prefix_qkv.py` consumes the exact
native prenorm tensor, checks packed QKV bits against actual source projections,
and compares isolated Torch projection layouts and reduction settings.
`diagnose_cublaslt_qkv.py` builds a separate copy of the frozen ABI9 GEMM smoke,
records the selected algorithm/split-K/reduction scheme, and tests reduction
preferences only in that diagnostic executable. Neither tool changes production
runtime math or establishes complete model parity.
