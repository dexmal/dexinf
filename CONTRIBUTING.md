# Contributing

Start with the [architecture](docs/architecture.md), the
[extension guide](docs/extending.md) and the guide for the affected model.
Keep changes focused and include the command or observation that reproduces
the problem. Explain the resulting behavior and how you validated it in the pull request.

## CPU checks

Use Linux, Python 3.12, Torch 2.7.1, a C++17 compiler and Rust 1.97.1 for the
CPU suite. Model builds have separate environments in their respective guides.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,pi05,train,style]'
ruff format --check dexinf tools tests examples tutorial
python tools/format_native.py --check
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q
cargo fmt --all -- --check
cargo test --workspace --locked
cargo test --locked -p dexinf-runtime --features dm1
```

The DM1 rank-gate and drafter checks run on CPU:

```bash
checks=$(mktemp -d)
c++ -std=c++17 -pthread -Iruntime/native/dm1 runtime/native/dm1/tests/rank_gate.cc -o "$checks/rank-gate"
timeout 10 "$checks/rank-gate"
c++ -std=c++17 -Iruntime/native/dm1 runtime/native/dm1/tests/drafter.cc -o "$checks/drafter"
timeout 10 "$checks/drafter"
```

For packaging changes, build from an sdist and test the wheel outside the checkout:

```bash
check_dir=$(mktemp -d)
python -m build --outdir "$check_dir/dist"
python -m venv "$check_dir/venv"
"$check_dir/venv/bin/python" -m pip install "$check_dir"/dist/*.whl
(cd "$check_dir" && ./venv/bin/python -m dexinf models)
```

The Python suite reports skips for unavailable upstream models, datasets and GPUs.
Check whether a skipped test covers your change.

## Native changes

Run the relevant `tests/native/` regression on its supported GPU and numerical stack.
For model arithmetic changes, retain same-input reference outputs, compare the full
bundle, and rerun task-quality and latency measurements for that artifact. Report
hardware, NFE, input shape, precision, warmups, sample count and timing interval.

Do not reuse measurements from another build. Add results to the performance summary
only when the source, assets, executable identity and measurement boundary are known.
Keep per-run logs and raw measurements outside the source tree. Keep generated kernels
and their source manifests together; preserve third-party licenses.

## Formatting

Install the pinned formatters and run the checks from the checkout:

```bash
python -m pip install -e '.[style]'
pre-commit install
ruff format dexinf tools tests examples tutorial
cargo fmt --all
python tools/format_native.py
pre-commit run --all-files
```

Python in `dexinf/`, `tools/`, `tests/`, `examples/` and `tutorial/` uses Ruff 0.14.2.
Rust uses rustfmt from the Rust 1.97.1 toolchain,
and handwritten C++/CUDA uses clang-format 18.1.8. Configuration is checked in
as `ruff.toml`, `rustfmt.toml` and `.clang-format`.

Regenerate generated assets with their own tools and preserve upstream formatting in vendored
code. [The native formatter](tools/format_native.py) excludes PI0.5 ABI inputs and the DM05
RMSNorm source whose exact bytes are bound to existing artifacts. The same constraint applies to
the archived SnapFlow evaluator excluded in [ruff.toml](ruff.toml).

## Code and documentation

Put reusable build/validation logic in `dexinf/`; keep command scripts thin. Model
execution belongs in its adapter, while request routing and file checks are shared.
Add abstractions when multiple callers need them.

Register model operations in the Python family adapter and native loading in the
Rust adapter table. Hardware facts belong in `dexinf/targets.json`; a target entry
does not declare a working model recipe. Keep capability queries free of Torch and
CUDA imports, preserve existing artifact schemas, and test dispatch through the
public entry points. Serving uses the bundle's fixed execution plan and assets.

Document commands in `tutorial/`, implementation constraints in `docs/`, and stable
measurements in `docs/performance.md`. Link to an existing explanation instead of repeating it.
Use `<topic>.en.md` and `<topic>.zh-CN.md` for new bilingual guides. The repository README and
the published Docker and DM1-Flash guides keep their original English filenames.
Comments should explain numerical constraints or non-obvious decisions. Avoid progress
journals, assistant review transcripts and claims that are not tied to a reproducible result.
