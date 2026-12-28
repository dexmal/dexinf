"""Locate the native source builder for an editable checkout or explicit source."""

import importlib.util
import os
from pathlib import Path


def native_builder_from_source(source=None):
    explicit = source or os.environ.get("DEXINF_RUNTIME_SOURCE")
    root = (
        Path(explicit).expanduser().resolve() if explicit else Path(__file__).resolve().parents[2]
    )
    script = root / "dexinf/build/native_build/runtime.py"
    if not script.is_file() or not (root / "Cargo.toml").is_file():
        if explicit:
            raise ValueError(
                "--runtime-source must point to the dexinf source checkout containing Cargo.toml and the native build package"
            )
        return None
    spec = importlib.util.spec_from_file_location("dexinf_native_source_builder", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_native
