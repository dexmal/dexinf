# Architecture

Python builds an execution bundle for a specific model and GPU target. The Rust
executable in that bundle verifies its assets, opens the selected device or
tensor-parallel group, and serves the model over HTTP.

```text
checkpoint → Python build adapter → execution bundle
                                        ↓
HTTP → bounded queue → Rust model session → C++ / CUDA / TensorRT
```

## Build and runtime adapters

| Family | Rust feature | Execution | Bundle targets |
| --- | --- | --- | --- |
| [DM0.5](native-runtime.md) | `native-runtime` | TensorRT vision, C++/CUDA and Triton AOT | RTX 4090D, Thor |
| [PI0.5](../tutorial/pi05-inference.en.md) | `pi05-runtime` | LibTorch, CUDA stages and optional TensorRT | RTX 4090D, Thor |
| [DM1-Flash](dm1flash.md) | `dm1` | LibTorch ATen, CUDA and NCCL for tensor parallelism | RTX 4090, H100, RTX PRO 6000 |

A model definition fixes camera order, action shape and checkpoint identity.
A build recipe selects precision and backends. The target describes the GPU
product and compiler architecture. At startup, `--device cuda:N` selects a
visible device compatible with the bundle. PI0.5 also has SM90 stage builds for
H100/H200. To list operations by family, target, recipe and sampling mode, run
`python -m dexinf models --capabilities` on CPU.

| Source | Responsibility |
| --- | --- |
| [Target catalog](../dexinf/targets.json) | GPU identities shared by Python and Rust |
| [Model registry](../dexinf/models/registry.py) and [build dispatch](../dexinf/build/) | Source resolution, recipe selection and family-specific build stages |
| [Artifacts](../dexinf/artifacts/) and [schemas](../dexinf/contracts/schemas/) | File inventory, manifest identity and request formats |
| [Runtime adapters](../runtime/crates/dexinf-runtime/src/adapters/) | Family-specific bundle checks, native loading, metadata and request preparation |
| [Core types](../runtime/crates/dexinf-core/src/lib.rs) and [native code](../runtime/native/) | `ModelSession`, owned requests and results, and C++/CUDA execution |

The builder records engines, weights, libraries, sampling and the executable in
the bundle. A change to those assets produces a new bundle identity. Ordinary
startup requires a matching fixed-input parity record. See the
[artifact contract](artifact-contract.zh-CN.md) and [model adapter guide](extending.md).

## Request ownership

Each configured replica has a dedicated worker that creates, runs and destroys
its model session. Observations and results cross the bounded queue as owned
values. Device buffers, TensorRT contexts, CUDA Graphs and model caches stay
on the worker. CUDA modules belong to their context, and calls sharing a
cuBLASLt handle and workspace must be serialized.

The [session wrapper](../runtime/crates/dexinf-runtime/src/factory.rs) checks
result identity, shape and finite values. An invalid observation leaves the
session usable. A native execution failure retires it.

DM0.5 and PI0.5 accept the Python client's JSON protocol and the multipart
transport used by the external LIBERO/RoboTwin2 evaluator. DM1-Flash has its
own multipart routes. [Client integration](../tutorial/quickstart.en.md) ·
[DM1-Flash HTTP schema](dm1flash.md#process-frame-schema) ·
[Evaluation](../tutorial/evaluation.en.md)
