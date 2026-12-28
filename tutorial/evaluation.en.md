# Evaluation and release evidence

English · [中文](evaluation.zh-CN.md)

Keep four evidence layers tied to the same bundle: artifact/provider integrity,
fixed-input numerical parity, closed-loop task quality, and release latency. A
completed candidate build establishes none of the later layers. Historical records
cannot validate rebuilt bytes.

## PI0.5 fixed-input parity

For an original-weight `base` bundle on 4090D or Thor, use fixtures from the same model,
sampling profile and noise protocol. Compare all 320 normalized and 70 final action
values, then inspect the complete passing record:

```bash
python -m tools.diagnostics.pi05_rust_execution_smoke \
  --bundle ./bundles/pi05-libero \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32 \
  --out ./eval/pi05-candidate-smoke --port 18095

python -m tools.diagnostics.pi05_rust_attach_parity \
  --bundle ./bundles/pi05-libero \
  --smoke ./eval/pi05-candidate-smoke \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32

python -m tools.diagnostics.pi05_rust_execution_smoke \
  --bundle ./bundles/pi05-libero \
  --fixtures /path/to/policy-reference-fixtures \
  --normalized-reference /path/to/expected.normalized.f32 \
  --out ./eval/pi05-ordinary-start-smoke --port 18095 --require-parity
```

Attachment validates an existing passing smoke record and writes sidecars; it does not
run the model or modify manifest/model/binary bytes. These helpers support `base`, not
`snapflow1`. A student needs a student-specific reference and validation record. Do
not handwrite `passed` or substitute an unrelated bundle's evidence.

## DM05 fixed-input checks

The public OpenDM exporter covers the registered original 10-NFE base model and
requires an existing matching vision engine, real saved request JSON/PNG files and
an `index.json`:

```bash
python tools/scripts/export_opendm_reference.py \
  --opendm-source /path/to/pinned-opendm \
  --model /path/to/DM05-libero --requests /path/to/saved-requests \
  --vision-engine /path/to/vision.engine \
  --limit 4 --output ./eval/opendm-reference
```

It records complete inputs, BF16 noise, normalized actions, denormalized actions and
source/engine identities. Compare tokens, masks, pixels and noise before comparing
all normalized dimensions and physical action dimensions. An export only marks the
reference complete. DM05 has no general public command that attaches the first native
comparison; students require their own reference/release procedure. Keep candidate
startup until matching parity sidecars exist. A few fixed inputs do not replace a
closed-loop quality evaluation.

## External closed-loop client

This repository supplies model serving, fixed-input checks and result import. Run
LIBERO and RoboTwin2 environment loops with
[dexbotic-benchmark](https://github.com/dexmal/dexbotic-benchmark). The commands below
use the checked client revision; retain the actual commit, final config, image digest,
bundle SHA-256, seeds and raw per-episode outputs for every result:

```bash
git clone https://github.com/dexmal/dexbotic-benchmark.git
cd dexbotic-benchmark
git checkout a95078624bd6d6ba5922071a5dd347d0d604ee8c
git submodule update --init --recursive
```

Start the selected bundle using [Native serving](../docs/serving.md), with
`--host 0.0.0.0 --port 7891` for the benchmark setup, and wait for `/ready`. Keep
`--candidate` when parity is pending; it does not bypass identity or input checks.
Use the client's **`api_style: legacy`**, which sends multipart `/process_frame`.
Its `v1` JSON format is not dexinf's identity-bound `/v1/infer` contract.

| Evaluation | Client config | Required settings |
| --- | --- | --- |
| DM05 LIBERO | `evaluation/configs/libero/example_dm05_libero.yaml` | Two cameras, `send_state: true`, `replan_step: 10` |
| PI0.5 LIBERO | `evaluation/configs/libero/example_pi0_libero.yaml` | Two cameras, `send_state: true`, `replan_step: 5` |
| DM05 RoboTwin2 | `evaluation/configs/robotwin2/example_robotwin2.yaml` | Three cameras, `action_mode: absolute`, `action_horizon: 50` |

Copy the config for each run, retain `api_style: legacy`, and set
`base_url: http://localhost:7891`. RoboTwin2's supplied example defaults to relative
8-step actions; change those values to absolute/50 before using dexinf.
The external client handles camera flips, resize, quaternion-to-axis-angle conversion,
environment reset and action execution. PI0.5's multipart adapter only resizes its
256×256 client images to 224×224; it does not repeat state/camera transforms.

### LIBERO

In the external checkout, run its recommended client image:

```bash
docker run --rm --gpus all --network host \
  -v "$PWD:/workspace" -w /workspace \
  docker.io/dexmal/dexbotic_benchmark:latest \
  bash /workspace/scripts/env_sh/libero.sh \
  /workspace/evaluation/configs/libero/example_dm05_libero.yaml
```

For PI0.5 use `example_pi0_libero.yaml`. Run all required suites separately:
`libero_spatial`, `libero_goal`, `libero_object`, `libero_10`. A task/episode smoke tests
wiring, not the full quality protocol. Record the resolved image digest even when the
command uses `latest`. Keep the timestamped results under the client's `output_dir`.

### RoboTwin2

Stage the assets according to the external client's instructions, then run:

```bash
docker run --rm --gpus all --network host \
  -v /path/to/assets:/app/assets \
  -v /path/to/assets:/app/RoboTwin/assets \
  -v "$PWD/evaluation:/app/evaluation" \
  -v "$PWD/scripts:/app/scripts" \
  -v "$PWD/result_test:/app/result_test" \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  docker.io/dexmal/dexbotic_benchmark:latest \
  bash scripts/env_sh/robotwin2.sh \
  evaluation/configs/robotwin2/example_robotwin2.yaml
```

### Import a quality record

Run these commands from the dexinf checkout after fixed-input parity passes.
`--reference` selects the model package used to build the candidate bundle.
`--quality-baseline` selects the original model evaluated on the same scenes.

**RoboTwin2 run exports.** Save full one-step candidate and ten-step baseline results as `eval/candidate-run.json` and `eval/baseline-run.json`. Each export must include 48 completed shards and per-episode outcomes. The
[protocol manifest](../dexinf/evaluation/protocols/robotwin2-dexinfer-confirmation-20260915-v1.json)
fixes the evaluator, baseline, 50 tasks, two settings and 100 seeds per setting.

```bash
python -m dexinf validate --bundle ./bundles/dm05flash-robotwin2 \
  --reference ./models/dm05flash-robotwin2 --quality-baseline ./models/DM05-robotwin2 \
  --suite robotwin2-full --candidate-run-json eval/candidate-run.json \
  --baseline-run-json eval/baseline-run.json --out eval/robotwin2-quality.json
```

The command writes a portable quality record to `--out` and imports it into
the bundle. To re-import it, use `--record eval/robotwin2-quality.json` in place
of the two run exports and `--out`. Earlier receipts with the original protocol
manifest SHA or evaluator path are accepted. The installed receipt stores the
evaluator path hash.

**Existing records.** For LIBERO, supply a schema 1 `quality_record` with the
bundle, reference and baseline identities and both sets of 2,000 matched
per-episode outcomes. A summary success rate alone cannot supply them.

```bash
python -m dexinf validate --bundle ./bundles/dm05flash-libero \
  --reference ./models/dm05flash-libero --quality-baseline ./models/DM05-libero \
  --suite libero-full --record eval/native-libero-full.json
```

Inspect `validation/quality.json` for the installed receipt and `validation/status.json`
for its decision. The CLI returns 0 for a pinned RoboTwin2 result within the
2.0 percentage-point observed-decline tolerance. An otherwise valid LIBERO or
unpinned RoboTwin2 record returns 2: equal or better success counts are saved as
`imported_pending_protocol`, lower counts as `failed`. PI0.5 task evidence is
kept separately. [Performance and quality](../docs/performance.md)
