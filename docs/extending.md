# Adding a model

For a checkpoint that uses an existing family's source format, observation and
action geometry, sampling and loader, add a model definition and extend that
family's validation and tests. For a new implementation, start with the
[CPU adapter example](../examples/model_adapter/README.md).

## Python registration

1. **Resolve the model.** Record the checkpoint identity, camera order,
   state/action dimensions and sampling in its definition. Implement
   `resolve(path, **context) -> ResolvedModel`. For a model package, verify its
   declared family, definition and file inventory. For a raw checkpoint,
   identify the source format unambiguously. Implement `write_package` if the
   family supports portable export.
   [DM0.5 source](../dexinf/models/dm05/source.py) · [PI0.5 source](../dexinf/models/pi05/source.py)
2. **Register the adapter.** Add one `ModelAdapter` descriptor to the
   [built-in registry](../dexinf/models/registry.py). Refer to handlers as
   `module:function` so discovery works without importing Torch or loading a
   GPU library. Declare supported recipes and capabilities, including operation,
   targets, variants, sampling and output artifact kind.
3. **Build the assets.** Use `register_build_arguments` for family-specific
   CLI options, `build_selection` to resolve the model, variant and sampling,
   and `build` to produce the components. `finalize_build` can assemble the
   bundle. List supported options in `build_options` and defaults in
   `option_defaults`. Set `accepts_build_device=True` only if every GPU build
   stage uses `context.device`. Build into a staging directory, inventory the
   resulting files and return the artifact kind that was produced.
   [PI0.5 builder](../dexinf/models/pi05/build.py) · [CPU example](../examples/model_adapter/toy_adapter.py)
4. **Validate the manifest.** Generic loading checks contained paths, sizes and
   hashes. In `validate_bundle(root, manifest)`, check model identity, sampling,
   shapes, precision, target and dependencies. Packaged training or calibration
   JSON goes in `recipe_resources` and the [package data](../pyproject.toml).
   [DM0.5 validator](../dexinf/models/dm05/manifest.py) · [PI0.5 validator](../dexinf/models/pi05/manifest.py)

## Rust native registration

Implement [`ModelSession`](../runtime/crates/dexinf-core/src/lib.rs) in a
`runtime/crates/dexinf-model-<family>/` crate:

```rust
pub trait ModelSession {
    fn capabilities(&self) -> &Capabilities;
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk>;
}
```

Add the model's contract, metadata and loader to the
[runtime adapter table](../runtime/crates/dexinf-runtime/src/adapters/mod.rs).
Keep the contract and metadata available in CPU builds. Gate the loader and
native dependencies with a Cargo feature. The loader takes a `Bundle`, a
`DeviceSelector` and a replica index, then returns a `LoadedModel` with the session and metadata.
See the [PI0.5 adapter](../runtime/crates/dexinf-runtime/src/adapters/pi05/mod.rs)
and the [CPU implementation used in tests](../runtime/crates/dexinf-runtime/src/main_tests.rs).

Use `RuntimeSession` for diagnostic noise or prepared multipart inputs when
needed. Transport hooks prepare owned CPU values. The serving worker owns the
session and its streams, buffers and mutable state. Return `request_validation`
for an invalid observation. A `native_execution` failure retires the session.

## Recipes, kernels and targets

A precision recipe binds the weights, engine or calibration data, tensor
geometry and sampling policy in the bundle. Validate these relationships in
both the builder and runtime. Kernel profiles select scheduling parameters
such as tiles and warps. Keep layout, scales, rounding and sampling in the model
implementation. An ABI change also requires updated bindings and a load-time
symbol or version check.

Add GPU product and compiler facts to [targets.json](../dexinf/targets.json),
including the exact `cuda_arch`. Enable a family capability after its compiler,
kernel inventory, ABI and geometry checks support the target. For shared CUDA
code, the [common library](../runtime/native/common/cuda/) provides context
guards, cuBLASLt handles and GEMM plans. Captured graphs need their handles,
workspaces and scale addresses to stay valid.

## Validation

```bash
python -m pytest -q tests/test_model_dispatch.py tests/test_model_adapter_example.py
python -m dexinf models --capabilities
cargo test -p dexinf-runtime public_infer_dispatches_a_new_family_without_existing_family_features
```

For a new adapter, cover source identification, option ownership, supported and
unsupported capabilities, manifest checks, missing native features and result
identity. On the target GPU, exercise device selection and repeated requests.
Compare fixed-input outputs, task success rate and latency on the assembled
bundle. [Evaluation guide](../tutorial/evaluation.en.md)
