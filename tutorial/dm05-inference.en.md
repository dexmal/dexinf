# DM05 inference

English · [中文](dm05-inference.zh-CN.md)

Build on RTX 4090D or Jetson AGX Thor after preparing the
[DM05 environment](installation.en.md#dm05-build-environment). Commands below run from
the Dexinf checkout. The build requires the pinned OpenDM source described in the environment guide.

## Download and inspect the original model

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) to download the complete checkpoint.

```bash
hf download Dexmal/DM05-libero --revision 25a8e0d38a8eaeaae41a44d7b4a2378fd8ce1088 --local-dir ./models/dm05-libero
python -m dexinf inspect --model ./models/dm05-libero
```

For RoboTwin2, use `Dexmal/DM05-robotwin2`, revision `bef09062f8d9744b7691d0a5db4e23834e46071e`, and a separate local directory. Pass the full directory as `--model`.

Registered HF sources require `.[hub]`; fix their immutable revision:

```bash
python -m dexinf inspect --model hf://Dexmal/DM05-libero \
  --revision 25a8e0d38a8eaeaae41a44d7b4a2378fd8ce1088
```

Local sources use content identity and do not accept `--revision`.

## RTX 4090D build

First inspect the plan, then repeat without `--dry-run` to build:

```bash
python -m dexinf optimize --model ./models/dm05-libero \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --runtime-source . --out ./bundles/dm05-libero --dry-run

python -m dexinf optimize --model ./models/dm05-libero \
  --plan bf16_mixed --target nvidia/rtx4090d \
  --runtime-source . --out ./bundles/dm05-libero
```

`bf16_mixed` builds an FP16 TensorRT vision engine and uses BF16 prefix MLPs.
The build compiles the Rust runtime and writes `runtime/bin/dexinf` in the output
bundle. `--runtime-source` names the dexinf Cargo/source checkout; DM05 can also use
`DEXINF_RUNTIME_SOURCE`. `--target` selects the build contract, while native
`serve --device cuda:N` selects a compatible GPU at deployment.

A completed `candidate` build exits 0. A real build that remains `planned` exits 2
and lists missing requirements; a deliberate dry run exits 0. Check the JSON receipt
and actual bundle files. Candidate construction does not pass numerical or quality
validation, and errors must not be hidden with `|| true`.

## Thor

Use the Thor environment from [Installation](installation.en.md#jetson-agx-thor).
BF16 uses the same model and a separate output:

```bash
python -m dexinf optimize --model ./models/dm05-libero \
  --plan bf16_mixed --target nvidia/thor \
  --runtime-source . --out ./bundles/dm05-libero-thor-bf16
```

For mixed precision, provide a checkpoint with its defined chunk length (LIBERO 10,
RoboTwin2 50), compatible `dexinf-thor` reference source, and checkpoint-specific
Prefix MLP FP4 calibration. The reference must provide
`opendm.infer.dm05_prefix_mlp_fp4` and `dm05_w8a16`. Calibration JSON uses
`format_version=1`, batch size 1, 34 layers and hidden size 2560, with valid
`mlp_input` and `down_input` activation ranges per layer. The exporter consumes
calibration; it does not collect it. FlashRT must include
`csrc/attention/flash_attn_2_src/flash_attn/flash_fwd_kernel.h` and its CUTLASS headers.

```bash
export FLASHRT_ROOT=/path/to/FlashRT
python tools/scripts/native/export_dm05_thor_fp8.py \
  --checkpoint /path/to/dm05-libero-chunk10 \
  --reference /path/to/dexinf-thor \
  --calibration /path/to/prefix-fp4-calibration.json \
  --out /path/to/new/thor-fp8.pack

python -m dexinf optimize --model /path/to/dm05-libero-chunk10 \
  --plan thor_fp8 --target nvidia/thor \
  --thor-quantized-weights /path/to/new/thor-fp8.pack \
  --runtime-source . --out ./bundles/dm05-libero-thor-fp8
```

Retain `thor-fp8.pack.json`, which binds checkpoint/configuration, calibration,
reference source files and the pack hash. For RoboTwin2 export, add `--chunk-size 50`
and use the matching three-camera checkpoint. Mixed precision uses FP8 prefix
QKV/O, NVFP4 prefix MLP and W8A8 suffix; BF16 is a separate bundle. The English
commands above cover the deployment path; the extended
[build reference](../docs/build.zh-CN.md) contains additional diagnostic details in Chinese.

## Start and call the service

Set `BUNDLE_DIR` to the selected build output, then follow
[Native serving](../docs/serving.md). Its executable is
`$BUNDLE_DIR/runtime/bin/dexinf`; Python does not install a same-named command.
Keep `--candidate` until this exact bundle has a valid fixed-input parity record.
The [client guide](quickstart.en.md) includes a runnable API example.

| Model | Camera keys | State | Actions |
| --- | --- | --- | --- |
| LIBERO | `agentview_image`, `robot0_eye_in_hand_image` | 8 | `10×7` |
| RoboTwin2 | `head_camera_rgb`, `left_camera_rgb`, `right_camera_rgb` | 14 | `50×14` absolute qpos |

The external evaluator handles LIBERO camera flips and quaternion-to-axis-angle
conversion. The service does not repeat those transforms. DM05 resizes/pads images
according to its model contract. The first request for a new compatible shape can
capture a CUDA Graph and must be excluded from steady-state timings.

## Validation limits

The public CLI can build DM05 candidates and export an OpenDM reference, but it has
no general command that attaches the first native parity comparison. The public
reference exporter covers original 10-NFE base models; students need a matching
student-specific reference/release procedure. Keep `--candidate` until that procedure
has produced the required sidecars. `python -m dexinf validate` imports quality only
after parity exists; it cannot create the first parity record.

Use [Evaluation](evaluation.en.md) for evidence and external benchmark steps,
[Benchmarking](benchmarking.en.md) for timing, and
[Distillation](distillation.en.md) for training/exporting a student.
