# PI0.5 native SnapFlow student

The native runtime supports the registered PI0.5 SnapFlow student and
original-model Euler sampling. Build using the
[PI0.5 tutorial](../tutorial/pi05-inference.en.md).
The default remains the original ten-step model. Student builds require the original
Orbax checkpoint, the student export, and matching prebuilt vision/prefix TRT plans.
The public builder consumes those plans; calibration is separate.

## Supported sampling contracts

The execution bundle records one of four contracts under
`runtime.pi05.sampling`:

| Mode | Steps | Native update |
| --- | ---: | --- |
| `legacy_euler_t10` | 10 | Historical PI0.5 Euler path. Old bundles omit the new sampling object and retain this behavior. |
| `raw_euler_n1` | 1 | Undistilled model at `t=1`, with the original FP32 separate multiply/add update. |
| `raw_euler_steps` | 1–10 | Undistilled model with explicit bounded N, `dt=-1/N`, and N complete FP32 Euler updates. |
| `snapflow1` | 1 | Trained student at current time 1 and target time 0; clamp the full 10×32 FP32 velocity to `[-20, 20]`, then compute `noise - velocity`. |

`raw_euler_steps` requires `--pi05-sampling-steps` with an integer from 1 through
10. Omitting sampling flags preserves the legacy T10 default.

All modes consume full 10×32 FP32 noise and crop to the seven LIBERO action
dimensions only after sampling. SnapFlow current-time conditioning remains
`SiLU(out(SiLU(in(sinusoid))))`. Its target-time branch is
`out(SiLU(in(sinusoid)))`, with no final SiLU. The two FP32 conditions are
added before generating the 37 AdaRMS modulations. A nonfinite velocity is
propagated to the existing output finite check rather than being hidden by the
clamp.

## Student identity and conversion

The supported student weights have SHA256
`65a8865299389925c1af21924c6b1aa48911ac9f3a006994825c696fba21330b`.
See [model weights](model-weights.en.md) for the download directory and companion files.

`dexinf.models.pi05.building.student_weights` verifies the frozen
checkpoint manifest and extracts an inference inventory of 815 tensors: 689
BF16 and 126 FP32. It excludes only the unused expert `lm_head`; it retains the
source dtype of every other tensor and requires all four trained target-time
parameters as FP32. The candidate loader does not silently cast those FP32
action, time, AdaRMS, norm, or embedding tensors to BF16.

The extractor also proves that the frozen prefix is semantically the original
teacher prefix. The proof covers all 603 prefix tensors: 563 have identical
dtype and bytes, while exactly 40 tensors (37 language norms and three vision
embeddings) equal the exact BF16-to-FP32 expansion. Only after this proof does
`dexinf.models.pi05.building.execution_bundle` compare the vision and prefix TensorRT plans
against the original base effective-weight and calibration identities. Engine,
provider, geometry, calibration, and all 17 prefix-layer checks remain active.

At load time, `dexinf-runtime` validates the bundle sampling object, student
checkpoint record, student verification record, frozen-prefix proof, mixed
weight inventory, and TensorRT provenance. It then selects the additive
`pi05_model_create_configured` ABI. Historical bundles continue to use
`pi05_model_create` and the 811-tensor all-BF16 contract.

## Student arithmetic

The reference-operator student uses C++ ATen AdaRMS and eager attention in the pinned
reference order, dtype and layout. Original T10 and raw N1 retain their CUDA operators.
The trained target-time branch, 37 modulation caches, TRT prefix, noise and one-step
update are unchanged by that operator selection.

The service samples noise by default. `DEXINF_PI05_REQUEST_NOISE_SEED` selects the
request-local evaluation protocol: clients must provide stable request IDs and check
the returned noise hash. Numerical providers must match the bundle's library manifest.

## Validation and release evidence

Published student quality, fixed-input coverage and latency belong in
[Performance and quality](performance.md), together with their exact protocol
and artifact identity; they are not part of this loader contract.

New student bundles need a matching student reference, fixed-input comparison, and
bundle-specific quality record. The repository does not yet provide a general student
smoke-to-attachment command; keep the bundle in candidate mode until validation is attached.
The accepted checkpoint and observed-rate thresholds do not qualify arbitrary students
or establish statistical non-inferiority.
