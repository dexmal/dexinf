# Native Thor kernels

These CUDA sources support the `thor_fp8` build plan on NVIDIA
Jetson Thor. See the [DM05 Thor guide](../../../../../tutorial/dm05-inference.en.md#thor),
[build instructions](../../../../../docs/build.zh-CN.md#thor-fp8-构建与组装) and
[runtime contracts and validation](../../../../../docs/native-runtime.md#thor-fp8-运行与验证).

## Source provenance

The kernels were adapted from the Apache-2.0 `dexinf-thor` reference source.
The recorded reference revision is
`571c2db86480b32d2e356c50e10aed72a93b14ec`, also recorded in
[`dm05_common_kernels.py`](../../dm05_common_kernels.py). This is a provenance
identifier, not a declaration that a reference checkout is bundled here or
that the build verifies its Git revision.

| File | Origin and retained behavior |
| --- | --- |
| `dm05_prefix_norm.cu` | BF16 Gemma RMSNorm extracted from the reference's `opendm/infer/dm05_bigkernel.py`; retains its reduction and rounding order. |
| `dm05_prefix_qknorm_rope.cu` | Prefix QK normalization, RoPE and cache writes from the same module, without Python extension registration. |
| `dm05_prefix_attention_fa2.cu` | Fixed Prefix mask and launch specialization using external FlashAttention-2/CuTe headers; two contiguous 256-token image groups. |
| `dm05_suffix_w8a8.cu` | Reference INT8/W8A8 suffix implementation using the rows-based launch API, with 16-row tiles and masked tail rows supporting M=10 and M=50; retains linear variants 8/9 and gate/up variant 1 used by the runtime. |

RoboTwin2 uses three cameras, chunk 50 and prefix buckets 896/1024. Its prefix
attention uses the Triton AOT `_prefix_image_attention_kernel` in
[`dm05_thor_kernels.py`](../../dm05_thor_kernels.py), which implements
causal-or-same-image visibility from explicit image-group IDs. LIBERO retains
the two-camera FA2 path. Chunk-50 suffix and SnapFlow AOT assets must also be
compiled on SM110; CMake checks their target manifests before linking.

The runtime invokes the retained launch functions on its existing CUDA stream.
The reference source is required separately for offline quantized-weight export
and reference validation. The exporter records hashes of four reference Python
source files in the weight-pack sidecar; this does not attest the complete
reference checkout or external header tree.

## Build dependencies and numerical behavior

[`CMakeLists.txt`](../../../../native/dm05/CMakeLists.txt) expects
`FLASHRT_ROOT/csrc/attention/flash_attn_2_src/flash_attn/flash_fwd_kernel.h`
and the adjacent `cutlass/include/` directory. These headers are external
dependencies. Record their source revisions with each reproducible build.

The Thor CUDA units compile for `compute_110a` / `sm_110a`. Norm/RoPE units
must retain precise arithmetic; CMake enables `--use_fast_math` only for FA2
and W8A8. Generated Triton AOT kernels are built separately and linked with
these CUDA sources. Runtime inference does not import Python or Triton.

The CMake runtime target is static. For Python/ctypes diagnostics, follow the
explicit [shared-library link command](../../../../../docs/build.zh-CN.md#诊断共享库),
then use the ABI 11 [parity and HTTP workflow](../../../../../docs/native-runtime.md#thor-fp8-运行与验证).
That workflow covers 5 buckets × 3 cases × 2 passes with fixed input tensors,
followed by a separate raw-image request check before HTTP timing.

## License attribution

DexInfer and the adapted `dexinf-thor` code use the repository's
[Apache-2.0 license](../../../../../LICENSE). The FA2 wrapper attributes
FlashAttention-2 to Copyright (c) 2023–2024 Tri Dao under BSD-3-Clause.
That short source attribution is not the full third-party license text.

When packaging external FA2/CUTLASS code or binaries incorporating it, include
the license texts, copyright notices and applicable NOTICE files from the
exact dependency revisions used. Preserve upstream attribution and record
local adaptations. Model weights, calibration data and TensorRT engines are
separate inputs; this source license does not grant rights to those artifacts.
