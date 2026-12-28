# PI0.5 LIBERO RTX 4090D Bundle

A native serving bundle containing the Rust `dexinf` binary, model assets, TensorRT engines,
and numerical libraries. Deployment does not require Docker or a build toolchain.
This bundle uses original PI0.5 LIBERO weights with Euler NFE 1, not the SnapFlow distilled model.

| Item | Value |
|---|---|
| Target | NVIDIA RTX 4090D, SM 8.9; Linux x86-64 |
| Host ABI | glibc ≥ 2.34, GLIBCXX ≥ 3.4.29, compatible NVIDIA driver |
| Input | Two 224×224 RGB views, instruction, 8D state |
| Output | 10×7 physical actions |
| Prefix | 544 tokens; up to 32 valid text tokens |
| Execution | FP16 vision TensorRT, 17-layer FP8 prefix MLP, static KV, CUDA Graph |
| Sampling | Original weights, Euler NFE 1 (`raw_euler_n1`) |
| Download size | Approximately 15.0 GB |
| Bundle format | Schema 2 execution bundle |

## Download and verify

This package is not publicly distributed. If you already have it, place the complete package at `./bundles/pi05-libero`, then check the included manifest.

```bash
(cd ./bundles/pi05-libero && sha256sum -c SHA256SUMS)
chmod +x ./bundles/pi05-libero/runtime/bin/dexinf
```

The package includes `runtime/bin/dexinf`, `runtime/lib`, `model`, `vision`, `trt`, `licenses`,
`manifest.json`, and `SHA256SUMS`. `model/weights.safetensors` has SHA-256:

```text
edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029
```

## Serve

```bash
BUNDLE_DIR="$PWD/bundles/pi05-libero"
LD_LIBRARY_PATH="$BUNDLE_DIR/runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$BUNDLE_DIR/runtime/bin/dexinf" serve \
  --bundle "$BUNDLE_DIR" --candidate \
  --device cuda:0 --host 127.0.0.1 --port 8001
```

`--candidate` is required because this packaged build has no attached fixed-input parity or quality approval.
The server verifies artifact and numerical-library identities; readiness follows warmup.
For client calls, see the [Python client example](../../../README.md#python-client-example).

## Compatibility and validation

TensorRT engines target RTX 4090D and are not portable across GPU targets. Other targets require a
separate bundle. [Measured latency and quality](../../performance.md) apply to the listed builds;
this download does not inherit another build's validation.

## Licenses

Source weights derive from [OpenPI](https://github.com/Physical-Intelligence/openpi).
Gemma terms and attribution are in `LICENSE_GEMMA.txt` and `NOTICE.txt`; other third-party notices are under `licenses/`.
Retain these files when redistributing. The dexinf code license does not replace model or numerical-library terms.
