# Performance and quality

Latency is batch 1 and concurrency 1. `Model` and `API`/`Client` are distinct boundaries and must not
be subtracted unless sampled in the same request. Results apply to the listed model and bundle.

## DM1-Flash

Single **H100** (TP1), 50 action steps per request. These model timings come from the [DM1 PiperX TCP replay](#dm1-piperx-tcp).

| Mode | Model P50 | Model P95 |
|---|---:|---:|
| **No Thinking** (`no_cot`) | **81.92 ms** | **83.89 ms** |
| Thinking (`cot`) | 816.23 ms | 928.60 ms |

Each mode matched saved reference outputs on all 28 requests. Percentiles use 26 requests after excluding the first request of each clip.

### Functional checks

On one RTX 4090 (TP1), the [DM1-Flash example client](../examples/dm1flash/infer.py) sent synthetic observations to `dexmal/dexinf:runtime-0.1.0` for nine robots, Thinking on and off and both action spaces. All 36 requests returned 50 finite action rows of the expected width. The [history example](dm1flash.md#observation-history) reported a 1.0 s age for the frame uploaded at step 0 and used at step 30. Separate checks covered sparse history and mixed camera resolutions.

On RoboDojo `align_blocks`, all eight fixed observations matched through X5A IK. In a separate four-episode run with fixed seeds, all episodes reached an end condition and one completed the task. The run used the Dexinf policy and had no paired reference rollout.

## DM1 PiperX TCP

The PiperX TCP replay used the `dm1/w8a16_graph` plan. Each bundle fixes the mode and tensor parallelism (TP).
Thinking on (`cot`) generates reasoning tokens before predicting actions. Thinking off (`no_cot`) skips text generation.

**Model latency in ms.** The timer covers the native `predict` call. It excludes request
queueing, image decoding, prompt encoding, output text decoding, and action denormalization.
Each mode replays 14 requests from each of two clips, with three camera views and 16 history
frames per view. Percentiles use 26 requests after dropping the first request from each clip.

| GPU | TP | Thinking off P50 / P95 | Thinking on P50 / P95 | Matches per mode |
|---|---:|---:|---:|---|
| RTX 4090 | 1 | 204.76 / 207.87 | 1222.09 / 1583.44 | 28/28 · Same host |
| RTX 4090 | 2 | 151.27 / 153.95 | 805.39 / 980.43 | 0/28 · Same host |
| RTX 4090 | 4 | 142.72 / 143.74 | 826.62 / 1070.42 | 0/28 · Same host |
| RTX 4090 | 8 | 138.61 / 141.10 | 1023.51 / 1412.41 | 0/28 · Same host |
| RTX PRO 6000 | 1 | 116.99 / 118.49 | 893.93 / 1122.62 | 28/28 · Same host |
| RTX PRO 6000 | 2 | 105.31 / 108.03 | 694.32 / 860.33 | 0/28 · Same host |
| RTX PRO 6000 | 4 | 90.20 / 90.81 | 582.00 / 699.66 | 28/28 · Same host |
| H100 | 1 | 81.92 / 83.89 | 816.23 / 928.60 | 28/28 · Saved outputs |
| H100 | 2 | 73.34 / 74.67 | 667.32 / 807.44 | 28/28 · Saved outputs |
| H100 | 4 | 60.81 / 61.16 | 485.84 / 634.58 | 28/28 · Saved outputs |
| H100 | 8 | 53.50 / 54.60 | 500.67 / 612.88 | 28/28 · Saved outputs |

The match count includes all 28 requests for each mode. We compared
generated token IDs and normalized FP32 actions exactly. `no_cot` produces no text tokens.

- **RTX 4090 and RTX PRO 6000** ran the original engine and native service on the same host
  and ordered GPUs. Six of 14 configurations matched, including the denormalized action check.
  Eight differed on actions. RTX PRO 6000 TP8 was not measured.
- **H100** matched saved reference outputs on 224 of 224 requests. The reference engine was
  not rerun on that host.

These fixed-input replays measure numerical agreement. For a new bundle, rerun the original engine
and native service on the same host with matching weights, inputs, and GPU order. [Evaluation](../tutorial/evaluation.en.md)

## PI0.5 LIBERO on RTX 4090D

| Configuration | NFE | Model P50 | HTTP API P50 | Closed-loop success |
|---|---:|---:|---:|---:|
| Original weights, native Euler N=1 | 1 | 16.85 ms | 18.54 ms | 5,782/6,000 (96.37%) |
| Original weights, native Euler N=2 | 2 | 18.49 ms | 20.00 ms | 5,793/6,000 (96.55%) |
| Distilled model | 1 | 17.49 ms | 18.95 ms | 5,792/6,000 (96.53%) |
| Original weights, native legacy | 10 | 31.21 ms | 32.75 ms | 5,784/6,000 (96.40%) |

The distilled latency row selects a complete phase independently for each boundary (17.49/18.95 ms after rounding); Model and API come from different phases. Its quality
column is the separate three-seed pooled result, 5,792/6,000 (96.53%); the highest individual seed
was 1,933/2,000 (96.65%) and is not the pooled rate. The two-run P50 means for the distilled model were 17.495 ms
Model and 19.028 ms API.

Each quality result covers 40 LIBERO tasks, 50 initial states, and three policy-noise seeds. Each
timing phase used 50 warmups followed by 1,000 samples. The original N=1 values are means of two phase
P50 values.

## DM05 on RTX 4090D

| Task | Configuration | NFE | Model P50 | Client P50 | Closed-loop success |
|---|---|---:|---:|---:|---:|
| LIBERO | Original weights, OpenDM upstream baseline | 10 | 67.97 ms | 82.96 ms | 1,970/2,000 (98.50%) |
| LIBERO | Distilled model, native | 1 | 42.92 ms | 47.35 ms | 1,969/2,000 (98.45%) |
| RoboTwin2 | Original weights, OpenDM upstream baseline | 10 | 93.29 ms | 112.55 ms | 9,341/10,000 (93.41%) |
| RoboTwin2 | Original weights, native | 10 | 85.19 ms | 91.45 ms | — |
| RoboTwin2 | Distilled model, native | 1 | 65.36 ms | 71.55 ms | 9,144/10,000 (91.44%) |

The RoboTwin2 original-weight native measurement used 50 warmups and 1,000 serial requests at
batch 1 and concurrency 1, with three real 320×240 PNG images resized to 3×448×448, 14 state values,
and 50×14 actions. `Model` covers prepared CPU input upload through synchronized BF16 action D2H;
it excludes image/token preprocessing, fresh-noise generation, and final FP32 conversion and
denormalization. `Client` covers localhost pre-encoded multipart send through full JSON, identity,
and finite-action validation. No closed-loop quality run was performed.

The RoboTwin2 aggregate contains 5,000 clean and 5,000 randomized episodes. The distilled model scored
4,580/5,000 (91.60%) clean and 4,564/5,000 (91.28%) randomized. Its paired 200k-scene original
control was 9,285/10,000 (92.85%); the 93.41% historical baseline used a different scene cohort.

## NVIDIA H200 deployment measurements

These measurements compare original-weight NFE 10 deployments with one-step distilled models and therefore
combine distillation, fewer sampling steps, and runtime changes.
The upstream runtimes are OpenDM fast for DM05 and OpenPI/JAX for PI0.5.
Public `optimize` builds support RTX 4090D and Thor for PI0.5 and DM05 LIBERO / RoboTwin2;
the NVIDIA H200 results use separate target-specific deployment artifacts, and the public `optimize`
adapters do not build these SM90 deployments.

| Task | Upstream original Model / API P50 | dexinf distilled (Model / API P50) | API speedup |
|---|---:|---:|---:|
| DM05 LIBERO | 35.62 / 48.53 ms | 17.69 / 21.57 ms | 2.25x |
| DM05 RoboTwin2 | 46.04 / 61.62 ms | 26.26 / 32.99 ms | 1.87x |
| PI0.5 LIBERO | 43.34 / 48.81 ms | 9.57 / 11.31 ms | 4.31x |

Each endpoint was measured twice with 50 warmups and 1,000 requests. The table selects the complete
round with the lower Model P50; it does not mix statistics across rounds. No closed-loop quality run
was performed as part of this NVIDIA H200 measurement.

## Jetson AGX Thor

These historical timings predate the current Rust release. Closed-loop simulation results on the corresponding Thor mixed-precision builds are summarized below; rebuilt current-release bundles still require fresh validation. All latencies below are in milliseconds.

### DM0.5

| Task | FP8 model | NFE | Model P50 | Client P50 |
| --- | --- | ---: | ---: | ---: |
| LIBERO | Original, Euler | 10 | 87.78 | 93.09 |
| LIBERO | Distilled | 1 | 48.55 | 55.27 |
| RoboTwin2, 896-token bucket | Original, Euler | 10 | 166.11 | 174.28 |
| RoboTwin2, 896-token bucket | Distilled | 1 | 81.69 | 89.25 |

### PI0.5 LIBERO

The staged optimization timings used original weights. The JAX entries are historical user measurements. Each speedup compares the stage P50 to the JAX P50 in this run. The one-step configuration exercised the execution path with the original weights.

| Stage | NFE | Mean | P50 | P95 | P99 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenPI / JAX JIT | 10 | 210.720 | 210.790 | 212.500 | 215.250 | 1.00× |
| Native BF16 with conditioning cache | 10 | 141.175 | 141.039 | 142.255 | 142.996 | 1.49× |
| Direct GPU feature handoff and shape specialization | 10 | 126.872 | 126.718 | 127.915 | 129.072 | 1.66× |
| TensorRT mixed precision | 10 | 46.544 | 46.634 | 46.885 | 47.354 | 4.52× |
| One-step mixed precision | 1 | 24.834 | 24.869 | 25.066 | 25.324 | 8.48× |

A separate comparison measured the model, policy and GPU forward call at their own boundaries, again with original weights. The ten-step CLI service measured **55.10 ms P50 / 55.59 ms P95** over localhost HTTP, after 50 warmups and 100 timed requests.

| Implementation | NFE | Model mean | Policy mean | GPU forward P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| OpenPI / JAX JIT | 10 | 210.92 | 219.65 | 210.79 / 212.50 |
| OpenPI / JAX JIT | 1 | 137.48 | 145.66 | 137.36 / 138.46 |
| Native BF16 | 10 | 145.95 | 127.34 | 122.97 / 124.10 |
| Native BF16 | 1 | 95.20 | 84.36 | 80.21 / 80.81 |
| Native `thor_fp8` | 10 | 47.70 | 48.43 | 45.81 / 45.98 |
| Native `thor_fp8` | 1 | 25.83 | 26.84 | 24.83 / 24.96 |

### Closed-loop simulation (Thor mixed precision)

Evaluated on the corresponding Thor FP8 / NVFP4 / INT8 builds across the four LIBERO suites (`spatial`, `goal`, `object`, `10`) and 50 RoboTwin2 tasks (`clean` / `random`).

| Model & Benchmark | Upstream (10 steps) | Dexinf (10 steps) | Dexinf-SnapFlow (1 step) |
| --- | ---: | ---: | ---: |
| DM0.5 · LIBERO (4-suite avg) | 98.35% | 98.70% (+0.35 pp) | 98.25% (−0.10 pp) |
| PI0.5 · LIBERO (4-suite avg) | 96.85% | 97.75% (+0.90 pp) | 98.70% (+1.85 pp) |
| DM0.5 · RoboTwin2 (50 tasks, clean / random) | 93.58% / 93.34% | 92.60% / 92.14% | 91.46% / 91.14% |

On LIBERO, both DM0.5 and PI0.5 show no accuracy degradation under Thor mixed precision (small differences are within normal evaluation variance). On RoboTwin2, the 50-task clean/random average shifts from 93.46% to 92.37% (−1.09 pp) with Dexinf and 91.30% (−2.16 pp) with Dexinf-SnapFlow.

[DM0.5 Thor build](../tutorial/dm05-inference.en.md#thor) · [PI0.5 Thor build](../tutorial/pi05-inference.en.md#thor)

## Reproducing measurements

Follow [Benchmarking](../tutorial/benchmarking.en.md) and record the GPU, bundle manifest hash, model
identity, NFE, precision, batch/concurrency, warmups, samples, and exact stop points. Follow
[Evaluation](../tutorial/evaluation.en.md) for fixed-input checks and the external dexbotic-benchmark
closed-loop client. The repository no longer ships a LIBERO environment evaluator. A rebuilt engine
or a different bundle needs its own measurements and cannot inherit the values on this page.
