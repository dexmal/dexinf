# Model adapter example

This standard-library-only example registers a `toy-copy` family for one Python
process and invokes the real public CLI. It creates a model-package manifest,
hashes and validates the inventoried input, resolves family-owned arguments,
checks the declared recipe/target capability, and writes a hashed component
artifact. It does not modify the production `BUILTINS` table.

From the repository root:

```bash
TOY_WORK="$(mktemp -d)"
trap 'rm -rf "$TOY_WORK"' EXIT
TOY_SOURCE="$TOY_WORK/source"
TOY_BUILD="$TOY_WORK/build"

python examples/model_adapter/run.py create-source --out "$TOY_SOURCE"
python examples/model_adapter/run.py inspect --model "$TOY_SOURCE"
python examples/model_adapter/run.py build \
  --model "$TOY_SOURCE" \
  --plan copy \
  --target nvidia/rtx4090d \
  --out "$TOY_BUILD" \
  --toy-scale 3
python - "$TOY_BUILD" <<'PY'
import sys
from dexinf.artifacts import read_json, validate_files

root = sys.argv[1]
manifest = read_json(f"{root}/manifest.json")
validate_files(root, manifest["files"])
print(manifest["kind"], manifest["options"], sorted(manifest["files"]))
PY
```

The final line is:

```text
toy_build_components {'toy_scale': 3} ['toy-component.bin']
```

The completed component build exits with status 0. The JSON receipt says
`"status": "built"` and `"runtime_kind": null`: construction succeeded, but this
component is not a deployable inference runtime or a validated execution bundle.
A real build that remains `planned` returns 2; an intentional dry run returns 0.

The target above is a compatibility identity used by capability dispatch. This
example opens no GPU, provides no inference runtime, and makes no performance or
model-support claim.

This toy family has no Rust adapter and cannot run `serve` or `infer`. For the
native next step, follow the [Rust registration section](../../docs/extending.md#rust-native-registration)
and its verified CPU skeleton test:
`cargo test -p dexinf-runtime public_infer_dispatches_a_new_family_without_existing_family_features`.
