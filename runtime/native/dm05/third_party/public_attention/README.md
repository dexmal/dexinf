# Public DM05 prefix attention source closure

This directory contains the exact 273-header compilation closure of the public
reference's PyTorch memory-efficient attention kernel: 35 PyTorch headers and
238 CUTLASS headers (5,360,586 bytes). It is compiled into the native runtime;
neither a Torch installation at build time nor libtorch, c10, or Python at
runtime is required. CUDA toolkit and ordinary C++ toolchain headers remain
build dependencies.

The kernel arithmetic comes from PyTorch commit
`70d99e998b4955e0049d13a98d77ae1b14db1f45`. Its official CUTLASS submodule is
`0d2b201e8c1c4a03efa6e9c468161916e2334725`. Original copyright notices and the
two upstream BSD licenses are retained. `manifest.json` binds every upstream
and installed file by SHA-256.

Some PyTorch wheel headers carry the upstream build's stable-API header guard;
the manifest records that deterministic wrapping. The one configured CMake
macro header is regenerated from its pinned upstream template and the recorded
options. There are no changes to attention arithmetic in these headers.

```bash
python3 rebuild.py --verify
python3 rebuild.py --out /tmp/public-attention-rebuilt --cache /tmp/source-cache
# Once the cache is populated, the same reproduction works without networking:
python3 rebuild.py --out /tmp/public-attention-offline --cache /tmp/source-cache --offline
```

Rebuilding refuses an existing destination and publishes only after all hashes
match. Ordinary CMake builds use these checked-in headers without downloading
source. The caller supplies masks, GQA addressing, streams, and static buffers;
this vendoring alone does not validate those integration boundaries or model
quality.

Sources: [PyTorch](https://github.com/pytorch/pytorch/tree/70d99e998b4955e0049d13a98d77ae1b14db1f45),
[CUTLASS](https://github.com/NVIDIA/cutlass/tree/0d2b201e8c1c4a03efa6e9c468161916e2334725).
