"""Public Rust build selection and source/ABI isolation safeguards."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dexinf.artifacts import ArtifactError, hash_file
from dexinf import cli
from dexinf.models.pi05.building.auto_build_rust import snapshot_workspace


def test_rust_snapshot_survives_checkout_changes_and_rejects_abi_drift(tmp_path):
    source = Path(__file__).resolve().parents[1]
    snapshot = tmp_path / "snapshot"
    inventory = snapshot_workspace(source, snapshot)
    selected = "runtime/crates/dexinf-model-pi05/src/policy.rs"
    assert inventory[selected] == hash_file(source / selected) == hash_file(snapshot / selected)
    assert inventory["Cargo.lock"] == hash_file(snapshot / "Cargo.lock")
    for name in ("dm05-libero", "dm05-robotwin2"):
        definition = f"dexinf/models/dm05/definitions/{name}.json"
        assert inventory[definition] == hash_file(snapshot / definition)
    assert not (source / "target").exists() or not (snapshot / "target").exists()
    # A checkout advertising an incompatible native ABI must fail before
    # expensive conversion/compilation, even with otherwise valid Rust files.
    native = snapshot / "runtime/native/pi05"
    native.mkdir(parents=True, exist_ok=True)
    (native / "model_libtorch.h").write_text("incompatible header")
    with pytest.raises(ArtifactError, match="native ABI differ"):
        snapshot_workspace(snapshot, tmp_path / "second")


@pytest.mark.parametrize("prefix_tokens", [968, 712, 544])
def test_public_rust_optimize_selects_native_pipeline(monkeypatch, tmp_path, capsys, prefix_tokens):
    from dexinf.models.pi05 import upstream

    monkeypatch.setattr(
        cli,
        "resolve_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            definition={"family": "pi05"}, model_id="pi05-libero", path=tmp_path
        ),
    )
    monkeypatch.setattr(upstream, "verify_lerobot", lambda _: None)
    seen = {}
    monkeypatch.setenv("PYTHONPATH", "/frontend/site-packages")

    def child(command, **kwargs):
        seen["command"] = command
        seen["env"] = kwargs["env"]
        return SimpleNamespace(
            returncode=0,
            stderr="",
            stdout=json.dumps(
                {
                    "runtime": "pi05-rust-libtorch",
                    "content_sha256": "a" * 64,
                    "effective_weight_sha256": "b" * 64,
                }
            ),
        )

    monkeypatch.setattr("dexinf.build.process.run_build", child)
    arguments = [
        "optimize",
        "--model",
        str(tmp_path),
        "--plan",
        "bf16_mixed",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        str(tmp_path / "bundle"),
        "--pi05-auto-build",
        "--openpi-source",
        str(tmp_path),
        "--pi05-lerobot-source",
        str(tmp_path),
        "--runtime-source",
        str(tmp_path),
        "--pi05-sentencepiece-source",
        str(tmp_path),
        "--pi05-libjpeg-source",
        str(tmp_path),
        "--pi05-cargo-offline",
        "--pi05-prefix-tokens",
        str(prefix_tokens),
    ]
    if prefix_tokens != 968:
        arguments += [
            "--pi05-vision-trt-plan",
            str(tmp_path / "vision-plan.json"),
            "--pi05-prefix-trt-plan",
            str(tmp_path / "prefix-plan.json"),
        ]
    assert cli._run(cli.parser().parse_args(arguments)) == 0
    assert seen["command"][:3] == [
        sys.executable,
        "-m",
        "dexinf.models.pi05.building.auto_build_rust",
    ]
    search = seen["env"]["PYTHONPATH"].split(os.pathsep)
    assert "/frontend/site-packages" not in search
    assert str(tmp_path / "src") in search
    assert str(tmp_path / "packages/openpi-client/src") in search
    assert str(tmp_path) in search
    assert "--offline" in seen["command"]
    assert seen["command"][seen["command"].index("--prefix-tokens") + 1] == str(prefix_tokens)
    if prefix_tokens != 968:
        for backend in ("vision", "prefix"):
            option = "--" + backend + "-trt-plan"
            assert seen["command"][seen["command"].index(option) + 1] == str(
                tmp_path / (backend + "-plan.json")
            )
    result = json.loads(capsys.readouterr().out)
    assert result["runtime"] == "pi05-rust-libtorch"
    assert result["validated_quality"] is False


def test_public_rust_raw_euler_steps_are_explicit(monkeypatch, tmp_path, capsys):
    from dexinf.models.pi05 import upstream

    monkeypatch.setattr(
        cli,
        "resolve_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            definition={"family": "pi05"}, model_id="pi05-libero", path=tmp_path
        ),
    )
    monkeypatch.setattr(upstream, "verify_lerobot", lambda _: None)
    seen = {}

    def child(command, **kwargs):
        seen["command"] = command
        return SimpleNamespace(
            returncode=0,
            stderr="",
            stdout=json.dumps(
                {
                    "runtime": "pi05-rust-libtorch",
                    "content_sha256": "a" * 64,
                    "effective_weight_sha256": "b" * 64,
                }
            ),
        )

    monkeypatch.setattr("dexinf.build.process.run_build", child)
    arguments = [
        "optimize",
        "--model",
        str(tmp_path),
        "--plan",
        "bf16_mixed",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        str(tmp_path / "bundle"),
        "--pi05-auto-build",
        "--pi05-sampling-mode",
        "raw_euler_steps",
        "--pi05-sampling-steps",
        "2",
        "--openpi-source",
        str(tmp_path),
        "--pi05-lerobot-source",
        str(tmp_path),
        "--runtime-source",
        str(tmp_path),
        "--pi05-sentencepiece-source",
        str(tmp_path),
        "--pi05-libjpeg-source",
        str(tmp_path),
    ]
    assert cli._run(cli.parser().parse_args(arguments)) == 0
    command = seen["command"]
    assert command[command.index("--sampling-mode") + 1] == "raw_euler_steps"
    assert command[command.index("--sampling-steps") + 1] == "2"
    capsys.readouterr()

    arguments[arguments.index("2")] = "11"
    with pytest.raises(ValueError, match="from 1 through 10"):
        cli._run(cli.parser().parse_args(arguments))


def test_native_optimize_dry_run_and_required_pinned_dependencies(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        cli,
        "resolve_model",
        lambda *_args, **_kwargs: SimpleNamespace(
            definition={"family": "pi05"}, model_id="pi05-libero", path=tmp_path
        ),
    )
    base = [
        "optimize",
        "--model",
        str(tmp_path),
        "--plan",
        "bf16_mixed",
        "--target",
        "nvidia/rtx4090d",
        "--out",
        str(tmp_path / "out"),
    ]
    with pytest.raises(ValueError, match="requires --pi05-auto-build"):
        cli._run(cli.parser().parse_args(base))
    arguments = base + [
        "--pi05-auto-build",
        "--openpi-source",
        str(tmp_path),
        "--runtime-source",
        str(tmp_path),
        "--pi05-sentencepiece-source",
        str(tmp_path),
        "--pi05-libjpeg-source",
        str(tmp_path),
    ]
    assert cli._run(cli.parser().parse_args(arguments + ["--dry-run"])) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["runtime"] == "pi05-rust-libtorch"
    assert plan["build_steps"][-1] == "execution_bundle_assembly"
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="--pi05-lerobot-source"):
        cli._run(cli.parser().parse_args(arguments))
    with pytest.raises(ValueError, match="executable Python interpreter"):
        cli._run(cli.parser().parse_args(arguments + ["--build-python", str(tmp_path / "missing")]))
