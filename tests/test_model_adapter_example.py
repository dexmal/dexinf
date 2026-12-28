import json
from pathlib import Path
import subprocess
import sys

from dexinf.artifacts import read_json, validate_files


def run_example(*args):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "examples/model_adapter/run.py", *map(str, args)],
        cwd=root,
        text=True,
        capture_output=True,
    )


def test_toy_adapter_registration_is_process_local():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "dexinf", "models", "--capabilities"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    families = {item["family"] for item in json.loads(result.stdout)["models"]}
    assert "toy-copy" not in families


def test_importing_toy_adapter_does_not_import_torch():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import examples.model_adapter.toy_adapter; "
            "assert 'torch' not in sys.modules",
        ],
        cwd=root,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_toy_adapter_runs_real_cli_dispatch_and_writes_verified_component(tmp_path):
    source = tmp_path / "source"
    out = tmp_path / "build"
    created = run_example("create-source", "--out", source)
    assert created.returncode == 0, created.stderr

    inspected = run_example("inspect", "--model", source)
    assert inspected.returncode == 0, inspected.stderr
    assert json.loads(inspected.stdout)["definition"]["family"] == "toy-copy"

    built = run_example(
        "build",
        "--model",
        source,
        "--plan",
        "copy",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        out,
        "--toy-scale",
        "3",
    )
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    assert receipt["status"] == "built"
    assert receipt["artifact_kind"] == "toy_build_components"
    assert receipt["runtime_kind"] is None
    manifest = read_json(out / "manifest.json")
    validate_files(out, manifest["files"])
    assert manifest["options"] == {"toy_scale": 3}
    assert (out / "toy-component.bin").read_text().endswith("scale=3\n")


def test_toy_adapter_rejects_invalid_family_option_without_output(tmp_path):
    source = tmp_path / "source"
    assert run_example("create-source", "--out", source).returncode == 0
    result = run_example(
        "build",
        "--model",
        source,
        "--plan",
        "copy",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        tmp_path / "build",
        "--toy-scale",
        "0",
    )
    assert result.returncode == 2
    assert "--toy-scale must be positive" in result.stderr
    assert not (tmp_path / "build").exists()
