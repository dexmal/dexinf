"""DM05 native builder source selection and package entry points."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

from dexinf.build.native import native_builder_from_source


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dexinf/build/native_build"


def test_formal_native_build_closure_uses_package_implementations():
    for path in [*PACKAGE.glob("*.py"), ROOT / "dexinf/build/native.py"]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("tools"), path
            elif isinstance(node, ast.Import):
                assert all(not name.name.startswith("tools") for name in node.names), path
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "tools/scripts/native" not in node.value, path


def test_source_locator_loads_package_builder_without_tools_directory(tmp_path):
    source = tmp_path / "selected-checkout"
    implementation = source / "dexinf/build/native_build/runtime.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_text((PACKAGE / "runtime.py").read_text())
    (source / "Cargo.toml").write_text("[workspace]\n")
    builder = native_builder_from_source(source)
    assert builder.__globals__["__file__"] == str(implementation)
    assert builder.__code__.co_filename == str(implementation)
    assert not (source / "tools").exists()


def test_source_locator_requires_native_build_package(tmp_path):
    (tmp_path / "Cargo.toml").write_text("[workspace]\n")
    with pytest.raises(ValueError, match="native build package"):
        native_builder_from_source(tmp_path)


@pytest.mark.parametrize(
    "module,args",
    [
        ("runtime", ["--help"]),
        ("prefix_rmsnorm", ["--help"]),
        ("robotwin_aot", ["--output-dir", "unused", "--dry-run"]),
        ("snapflow_aot", ["--output-dir", "unused", "--dry-run"]),
    ],
)
def test_native_module_cli_outside_checkout(tmp_path, module, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "dexinf.build.native_build." + module, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout
    assert not (tmp_path / "unused").exists()


def test_native_profile_hash_uses_public_file_hash():
    from dexinf.artifacts import hash_file
    from dexinf.build.native_build.kernel_profiles import load_device_kernel_profile

    path = ROOT / "runtime/kernels/dm05/profiles/nvidia-thor-bf16.json"
    assert load_device_kernel_profile(path).sha256 == hash_file(path)
