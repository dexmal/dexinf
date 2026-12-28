"""Guard the pinned OpenPI converter's checkpoint-path PI0.5 selection."""

import pytest

from dexinf.artifacts import ArtifactError
from dexinf.models.pi05.building.auto_build import (
    build,
    build_native_component,
    converter_alias,
    require_build_space,
)


def test_converter_alias_selects_pi05_for_arbitrary_raw_directory(tmp_path):
    raw = tmp_path / "libero_weights"
    raw.mkdir()
    (raw / "sentinel").write_text("original")
    staging = tmp_path / "temporary"
    staging.mkdir()

    alias = converter_alias(raw, staging)

    assert "pi05" in str(alias)
    assert alias.is_symlink()
    assert alias.resolve() == raw
    assert (alias / "sentinel").read_text() == "original"


def test_auto_build_rejects_unpinned_converter_before_running(tmp_path):
    openpi = tmp_path / "openpi"
    converter = openpi / "examples/convert_jax_model_to_pytorch.py"
    converter.parent.mkdir(parents=True)
    converter.write_text("raise RuntimeError('must not run')\n")
    raw = tmp_path / "raw"
    raw.mkdir()

    with pytest.raises(ArtifactError, match="pinned OpenPI converter"):
        build(raw, openpi, tmp_path / "out", device="cuda:0", nvcc="nvcc", cxx="g++")
    assert not (tmp_path / "out").exists()


def test_auto_build_checks_peak_storage_before_large_artifacts(tmp_path, monkeypatch):
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(
        "dexinf.models.pi05.building.auto_build.shutil.disk_usage",
        lambda _path: usage(100 * 1024**3, 86 * 1024**3, 14 * 1024**3),
    )
    with pytest.raises(ArtifactError, match="at least 20 GiB"):
        require_build_space(tmp_path, tmp_path)


def test_native_compiler_runs_in_pinned_image(tmp_path, monkeypatch):
    captured = {}

    def fake_run(command, *, cwd):
        captured["command"] = command
        captured["cwd"] = cwd

    monkeypatch.setattr("dexinf.models.pi05.building.auto_build._run", fake_run)
    image = "sha256:" + "a" * 64
    build_native_component(tmp_path / "native", builder_image=image, nvcc="nvcc", cxx="g++")
    command = captured["command"]
    assert command[:4] == ["docker", "run", "--rm", "--entrypoint"]
    assert command[command.index("--builder-image-id") + 1] == image
    assert command[command.index("--out") + 1] == "/work/staging/native"
    with pytest.raises(ArtifactError, match="full sha256"):
        build_native_component(tmp_path / "native", builder_image="latest", nvcc="nvcc", cxx="g++")
