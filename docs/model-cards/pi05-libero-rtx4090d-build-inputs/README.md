# PI0.5 LIBERO RTX 4090D Build Inputs

Prebuilt model and native assets for compiling the Rust `dexinf` binary and assembling a PI0.5 bundle.
This package uses the original PI0.5 LIBERO weights with Euler NFE 1; it is not the SnapFlow distilled model.

| Item | Value |
|---|---|
| Target | NVIDIA RTX 4090D, SM 8.9; Linux x86-64 |
| Input | Two 224×224 RGB views, instruction, 8D state |
| Output | 10×7 physical actions |
| Prefix | 544 tokens; up to 32 valid text tokens |
| Execution | FP16 vision TensorRT, 17-layer FP8 prefix MLP, static KV, CUDA Graph |
| Sampling | Original weights, Euler NFE 1 (`raw_euler_n1`) |
| Download size | Approximately 10.8 GB |
| Executable included | No |

## Download and verify

This package is not publicly distributed. If you already have it, place the complete package at `./assets/pi05-libero`, then check the included manifest.

```bash
(cd ./assets/pi05-libero && sha256sum -c SHA256SUMS)
```

The package contains converted weights and normalization, tokenizer/vision assets, native libraries,
TensorRT engines/plans, `assetkit.json`, and `SHA256SUMS`. Weights at
`candidate/model/weights.safetensors` have SHA-256:

```text
edbff781e4e9a2cdbac3298b50edefe091531840be228fdb1f8672aed29dd029
```

## Build

In the dexinf repository, prepare the [pinned host environment](../../pi05-environment.md#host-environment-for-a-prebuilt-pi05-asset-kit):
Rust/Cargo 1.97.1, Torch 2.7.1+cu126, Pillow 11.2.1, and a system linker. Then run:

```bash
python tools/scripts/pi05_build_from_assets.py \
  --inputs ./assets/pi05-libero \
  --runtime-source . \
  --out ./bundles/pi05-libero
```

This compiles Rust and produces `./bundles/pi05-libero/runtime/bin/dexinf`, reusing the existing
weights, native libraries, and TensorRT engines. It does not recalibrate or recompile CUDA stages.
Keep the numerical-library Python environment installed and follow the
[pinned host environment](../../pi05-environment.md#host-environment-for-a-prebuilt-pi05-asset-kit) for the library path and startup command.
For deployment without a compiler, use the [prebuilt bundle](../pi05-libero-rtx4090d-bundle/README.md).

## Compatibility and validation

Use this asset kit on its RTX 4090D target. Rebuilding the Rust binary creates a new bundle;
run fixed-input and task validation for that bundle. [Performance results](../../performance.md)
identify the measured deployments.

## Licenses

Source weights derive from [OpenPI](https://github.com/Physical-Intelligence/openpi).
See `LICENSE_GEMMA.txt` and `NOTICE.txt` for Gemma terms and attribution; retain the included native-library notices.
The dexinf code license does not replace model, TensorRT, or numerical-library terms.
