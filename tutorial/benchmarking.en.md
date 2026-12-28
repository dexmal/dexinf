# Benchmarking

English · [中文](benchmarking.zh-CN.md)

Record the boundary before reporting a number:

- **Model:** prepared CPU inputs, H2D, complete inference, synchronized CPU outputs.
- **API:** connection policy, encoded-image policy, JSON, transport, server processing
  and response parsing.
- **Robot loop:** additionally RGB encoding/acquisition, simulation or sensors, action
  execution and replanning.

Keep hardware, bundle hash, NFE/chunk, precision, batch/concurrency, warmup count,
sample count and P50/P99 with each result. Report cold start, compilation and first
CUDA Graph capture separately, and disable traces during timing. The published PI0.5
matrix used 50 warmups and 1,000 samples per phase, repeated twice; it reported the
arithmetic mean of the two P50s and retained each run's P99. New bundles need their
own measurements.

## Same-request Model and API

To estimate extra API overhead, record Model and API on the same request and synchronize
CPU actions before stopping the model timer. For that nested boundary, API must be at
least Model per request. Subtract per-request samples before computing percentiles;
subtracting independent P50s is invalid. OpenPI/JAX `policy_timing.infer_ms` stops before
synchronized outputs and is not this Model boundary. Keep returned timing names rather
than renaming `policy_wall_ms`, `model_ms` or transport fields.

## HTTP wall-time example

Start the [DM05 LIBERO service](../docs/serving.md). The supplied 320×240 JPEGs and
8D state exercise its HTTP API. For PI0.5, use the [224×224 client example](quickstart.en.md).

From the checkout root, run the [benchmark script](benchmark_http.py).

```bash
python tutorial/benchmark_http.py --url http://127.0.0.1:8000 --samples 1000
```

Each sample starts at JSON serialization, opens a new TCP connection and ends after
the client parses the response. The script reads and base64-encodes the JPEGs and
queries the model before timing. After parsing each response it checks the request and bundle
identity and the finite 10×7 action chunk. It runs one round without warmup and reports client
P50/P99 alongside the server timings.
