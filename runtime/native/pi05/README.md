# PI0.5 native implementation

`model_libtorch.cc` composes the vision module and 16 native stages. Rust owns the
policy/session through its C ABI. The public entry point is
[`python -m dexinf optimize`](../../../tutorial/pi05-inference.en.md).

| Sources | Operation |
|---|---|
| `text_embedding.cu`, `prefix_layout.cc` | Token embedding and image/text layout |
| `prefix_norm.cu`, `prefix_qkv.cu`, `prefix_rope.cu` | Prefix normalization and Q/K/V |
| `prefix_attention.cu`, `prefix_attention_output.cu` | Prefix attention and projection |
| `prefix_mlp.cu` | Prefix feed-forward block |
| `conditioning.cu`, `adarms.cu` | Time/action conditioning and adaptive normalization |
| `expert_qkv.cu`, `expert_rope.cu` | Action-expert Q/K/V and RoPE |
| `expert_attention.cu`, `expert_attention_output.cu` | Action-expert attention and projection |
| `expert_mlp.cu`, `action_projection.cu` | Expert feed-forward block and final readout |
| `prefix_geometry.h` | Compile-time prefix geometry |
| `stage_api.h` | Frozen stage ABI v1, byte-identical to the 20261024 SM89 kit contract |
| `stage_api_extensions.h` | Additive interfaces for newly built stages, including Thor |
| `image_jpeg.c`, `tokenizer_sentencepiece.cc` | Image decoding and tokenization |

The build inventory, symbols and CUDA targets are defined in
[`native_contract.py`](../../../dexinf/models/pi05/native_contract.py).
`python -m dexinf.models.pi05.building.native` compiles the stages and writes source/library
hashes and commands to `build-manifest.json`. Use its `--dry-run` option to inspect
commands. The default target is SM89; SM90 builds require the matching product record.

## Stage ABI compatibility

`stage_api.h` preserves the exact bytes from source revision
`ea904179e65fb8f909cdc5bfe6ff67d664c7af67`, including declaration order and whitespace.
Its SHA256 is `69f8e483211b4d223d090ab2de55bae4b7c352e7551ae68b5275681e3e71569c`.
The 20261024 SM89 build-input kit uses this v1 contract. Its builder still checks
all four historical ABI files by hash before compiling Rust.

Run `python -m dexinf.models.pi05.building.stage_api` after adding stage exports.
The generator verifies every v1 declaration against current stage definitions
and writes additions to `stage_api_extensions.h`; `--check` verifies both headers.
Removing or changing a v1 declaration fails generation and requires a new ABI
version with matching native assets. Native model builds include and record both
headers. The Rust-only kit build reuses the historical native libraries and does
not require extension symbols from them.

The CPU regression fixture records ABI hashes from the source revision above;
it does not replace full kit validation. To run the existing full CPU check with
the published assets, set `DEXINF_PI05_ASSETKIT` and run
`python -m pytest -q tests/test_pi05_build_from_assets.py`.

## Numerical details

- Prefix geometry, masks, RoPE positions and valid text length must agree across
  stages. The 544-slot profile retains two cameras and 32 physical text slots.
- Conditioning uses cuBLASLt fused-bias epilogues; separate bias addition changes
  FP32 rounding. AdaRMS and residual operations preserve their BF16 boundaries.
- Isolated stage comparisons use identical inputs. Composed comparisons also measure
  propagated upstream error; record these results separately.
- Library/device buffers must outlive captured graphs. Model execution and teardown
  occur on the owning thread. Output storage belongs to the caller.

Full-output comparison, ordinary-start smoke, and closed-loop evaluation are described in
[Evaluation](../../../tutorial/evaluation.en.md). Keep run-specific records outside the source tree.
