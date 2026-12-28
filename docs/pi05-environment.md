# PI0.5 pinned build and reference environment

Prepare this environment for a source build on **RTX 4090D / SM89**. For an
existing build-inputs package, skip to [asset-kit host setup](#host-environment-for-a-prebuilt-pi05-asset-kit).
For Thor, use the [SM110 instructions](../tutorial/pi05-inference.en.md#thor).

The source build uses the OpenPI `pi05_libero` Orbax checkpoint and pinned
OpenPI, LIBERO and LeRobot sources. Use Linux, Python 3.11, `uv`, Git and Git
LFS. Place the virtual environment on a filesystem that allows execution.
Native stages also need an SM89 GPU and CUDA 12.8 compiler or a pinned CUDA
builder image.

```bash
export PI05_OPENPI_DIR=/path/to/pinned-openpi
export PI05_LEROBOT_DIR=/path/to/pinned-lerobot
export PI05_DEXINF_DIR=/path/to/dexinf

GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules \
  https://github.com/Physical-Intelligence/openpi.git "$PI05_OPENPI_DIR"
git -C "$PI05_OPENPI_DIR" checkout 650c5b0283a49c42784fb5055a0507da2c6d347d
GIT_LFS_SKIP_SMUDGE=1 git -C "$PI05_OPENPI_DIR" submodule update --init --recursive
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/huggingface/lerobot.git \
  "$PI05_LEROBOT_DIR"
git -C "$PI05_LEROBOT_DIR" checkout 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5

cd "$PI05_OPENPI_DIR"
UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 uv pip install \
  --python .venv/bin/python -e .
cd "$PI05_DEXINF_DIR"
UV_LINK_MODE=copy uv pip install \
  --python "$PI05_OPENPI_DIR/.venv/bin/python" -e '.[pi05,train]'
```

OpenPI's PI0.5 PyTorch conversion requires its Transformers 4.53.2 patches.
Apply them only inside this copied virtual environment. `UV_LINK_MODE=copy`
prevents the patch from changing hardlinked files in the shared `uv` cache.

```bash
transformers_dir=$("$PI05_OPENPI_DIR/.venv/bin/python" -c \
  'from pathlib import Path; import transformers; print(Path(transformers.__file__).parent)')
cp -a "$PI05_OPENPI_DIR/src/openpi/models_pytorch/transformers_replace/." \
  "$transformers_dir/"
```

Check the source checkouts, dependency versions and installed patches:

```bash
"$PI05_OPENPI_DIR/.venv/bin/python" - "$PI05_OPENPI_DIR" "$PI05_LEROBOT_DIR" <<'PY'
import sys
from pathlib import Path
import jax, jaxlib, torch, transformers
from dexinf.models import get_definition
from dexinf.models.pi05.upstream import verify_lerobot, verify_libero, verify_upstream

openpi, lerobot = map(Path, sys.argv[1:])
verify_upstream(openpi, get_definition("pi05-libero"))
verify_libero(openpi / "third_party/libero")
verify_lerobot(lerobot)
assert jax.__version__ == jaxlib.__version__ == "0.5.3"
assert torch.__version__.split("+")[0] == "2.7.1"
assert transformers.__version__ == "4.53.2"
patches = openpi / "src/openpi/models_pytorch/transformers_replace"
installed = Path(transformers.__file__).resolve().parent
for source in patches.rglob("*"):
    if source.is_file():
        target = installed / source.relative_to(patches)
        assert target.is_file() and target.read_bytes() == source.read_bytes(), target
print("PI0.5 source, LIBERO, LeRobot and Transformers patch verified")
PY
```

Fetch the Orbax checkpoint following the [PI0.5 tutorial](../tutorial/pi05-inference.en.md).
Pass `"$PI05_OPENPI_DIR/.venv/bin/python"` to `--build-python`. For the JAX
reference, include OpenPI, its client package and LeRobot on the import path:

```bash
export PYTHONPATH="$PI05_OPENPI_DIR/src:$PI05_OPENPI_DIR/packages/openpi-client/src:$PI05_LEROBOT_DIR:${PYTHONPATH:-}"
```

For the JAX correctness reference, use the same pinned environment and paths:

```bash
"$PI05_OPENPI_DIR/.venv/bin/python" -m tools.scripts.serve_pi05_reference \
  --checkpoint /path/to/pi05-libero-orbax \
  --host 127.0.0.1 --port 18005
```

## Rust build and serving environment

The RTX 4090D toolchain uses GCC/G++ 11.4, CMake, Rust/Cargo 1.97.1, CUDA
12.8 for stage compilation, Torch 2.7.1+cu126, and Pillow 11.2.1 with
libjpeg-turbo 3.1.0 (JPEG ABI 6.2). The native tokenizer uses SentencePiece
0.2.1 and the Python reference uses 0.2.0.

Prepare clean third-party checkouts outside the dexinf checkout:

```bash
export PI05_SENTENCEPIECE_DIR=/path/to/clean-sentencepiece
export PI05_LIBJPEG_DIR=/path/to/clean-libjpeg-turbo
git clone https://github.com/google/sentencepiece.git "$PI05_SENTENCEPIECE_DIR"
git -C "$PI05_SENTENCEPIECE_DIR" checkout 31646a467d2051eb904e0b45de3a73e91fe1c1e3
git clone https://github.com/libjpeg-turbo/libjpeg-turbo.git "$PI05_LIBJPEG_DIR"
git -C "$PI05_LIBJPEG_DIR" checkout 20ade4dea9589515a69793e447a6c6220b464535
```

Build a wheel from the `--runtime-source` checkout and install it in both the
OpenPI conversion environment and a lightweight build frontend. Use new, empty
directories outside the checkout.

```bash
export PI05_WHEEL_DIR=/path/to/pi05-wheel
export PI05_FRONT_DIR=/path/to/pi05-front
export PI05_BUILD_PYTHON="$PI05_OPENPI_DIR/.venv/bin/python"
python -m pip install build
python -m build --wheel --outdir "$PI05_WHEEL_DIR" "$PI05_DEXINF_DIR"
export PI05_WHEEL="$PI05_WHEEL_DIR/dexinf-0.1.0-py3-none-any.whl"
uv venv --python 3.11 "$PI05_FRONT_DIR"
UV_LINK_MODE=copy uv pip install --python "$PI05_FRONT_DIR/bin/python" \
  "$PI05_WHEEL[pi05]" 'Pillow==11.2.1'
UV_LINK_MODE=copy uv pip install --python "$PI05_BUILD_PYTHON" \
  --no-deps --reinstall "$PI05_WHEEL"
UV_LINK_MODE=copy uv pip install --python "$PI05_BUILD_PYTHON" \
  'Pillow==11.2.1' 'sentencepiece==0.2.0'
```

The frozen OpenPI CUDA environment above supplies Torch. Before building,
check the actual package variants and the identical dexinf source maps:

```bash
cd "$PI05_WHEEL_DIR"  # Check installed wheels outside the source checkout.
"$PI05_BUILD_PYTHON" - <<'PY'
import torch
from PIL import features
assert torch.__version__ == "2.7.1+cu126", torch.__version__
assert features.version_codec("jpg") == "6.2"
assert features.version_feature("libjpeg_turbo") == "3.1.0"
print("Pinned Torch and JPEG providers verified")
PY
for pi05_python in "$PI05_FRONT_DIR/bin/python" "$PI05_BUILD_PYTHON"; do
  "$pi05_python" -c 'from dexinf.artifacts import canonical_digest; from dexinf.models.pi05.source_identity import source_hashes; print(canonical_digest(source_hashes()))'
done
cargo --version
rustc -vV
g++ --version
cmake --version
```

The two source digests must match. Return to the dexinf checkout and run the
[RTX 4090D build](../tutorial/pi05-inference.en.md#download-and-build-on-rtx-4090d)
with the frontend interpreter. Pass `--build-python "$PI05_BUILD_PYTHON"`,
`--runtime-source "$PI05_DEXINF_DIR"` and the pinned SentencePiece/libjpeg
directories. Leave `LD_LIBRARY_PATH`, Rust compiler wrappers and `CARGO_PROFILE_*`
overrides unset during this build.

Use `--pi05-cargo` to select a Cargo executable. `--pi05-cargo-offline`
requires a populated dependency cache. To compile CUDA stages in Docker, pass
`--pi05-builder-image sha256:<full-image-id>` with the 64-hex local image ID.
LibTorch, CMake and Cargo still run on the host. Keep the numerical libraries
referenced by the resulting bundle available when [starting the service](serving.md).

## Host environment for a prebuilt PI0.5 asset kit

The [RTX 4090D asset kit](model-cards/pi05-libero-rtx4090d-build-inputs/README.md)
includes the C++/CUDA libraries and TensorRT engines. To build the Rust
executable you need Linux x86-64, glibc/libstdc++, Rust/Cargo 1.97.1, a
linker and the numerical libraries used by those assets. A Python environment
can supply the matching Torch and Pillow providers:

```bash
python3.11 -m venv /path/to/pi05-host
/path/to/pi05-host/bin/python -m pip install -e /path/to/dexinf
/path/to/pi05-host/bin/python -m pip install 'Pillow==11.2.1'
/path/to/pi05-host/bin/python -m pip install 'torch==2.7.1' \
  --index-url https://download.pytorch.org/whl/cu126
```

From the dexinf checkout, follow the [asset-kit build command](model-cards/pi05-libero-rtx4090d-build-inputs/README.md#build)
with `/path/to/pi05-host/bin/python`. Leave `LD_LIBRARY_PATH` unset for the
build. The helper locates `torch/lib`, `nvidia/*/lib` and `pillow.libs`, checks
their versions and runs `ldd` on native inputs. Keep this environment installed.
At startup, provide these directories and the bundle's own native libraries:

```bash
PI05_PROVIDER_PATH=$(/path/to/pi05-host/bin/python -c \
  'from dexinf.models.pi05.build_from_assets import discover_provider_library_path; print(discover_provider_library_path())')
LD_LIBRARY_PATH="$PWD/bundles/pi05-libero/runtime/lib:$PI05_PROVIDER_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./bundles/pi05-libero/runtime/bin/dexinf serve \
  --bundle ./bundles/pi05-libero --candidate --device cuda:0 \
  --host 127.0.0.1 --port 8000
```

The [prebuilt bundle](model-cards/pi05-libero-rtx4090d-bundle/README.md#serve)
includes its providers under `runtime/lib`. Producers using `--bundle-providers`
must supply the complete provider set and corresponding licenses.
