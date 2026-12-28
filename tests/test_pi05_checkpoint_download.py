"""The downloader and source resolver share one immutable GCS inventory."""

import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from dexinf.artifacts import ArtifactError
from dexinf.models import resolve_model
from dexinf.models.pi05 import checkpoint_download as download
from dexinf.models.pi05 import source


@pytest.fixture
def checkpoint_network(monkeypatch):
    names = sorted(source.REQUIRED | {"params/ocdbt.process_0/d/test-shard"})
    contents = {name: f"immutable object: {name}".encode() for name in names}
    objects = [
        {
            "path": name,
            "generation": str(100 + index),
            "size_bytes": len(contents[name]),
            "sha256": hashlib.sha256(contents[name]).hexdigest(),
        }
        for index, name in enumerate(names)
    ]
    inventory = {
        "source_bucket": source.SOURCE_BUCKET,
        "source_prefix": source.SOURCE_PREFIX,
        "objects": objects,
    }
    monkeypatch.setattr(source, "_load_pinned", lambda definition: inventory)
    calls = []

    def open_object(url, timeout):
        parsed = urlsplit(url)
        # A current bucket listing has no object suffix or pinned generation.
        assert parsed.path.startswith("/storage/v1/b/openpi-assets/o/")
        name = unquote(parsed.path.split("/o/", 1)[1])
        relative = name.removeprefix(source.SOURCE_PREFIX)
        item = next(item for item in objects if item["path"] == relative)
        assert parse_qs(parsed.query) == {"alt": ["media"], "generation": [item["generation"]]}
        calls.append(relative)
        return io.BytesIO(contents[relative])

    monkeypatch.setattr(download, "urlopen", open_object)
    return inventory, contents, calls, open_object


def test_download_uses_pinned_generations_and_resolves(tmp_path, checkpoint_network):
    inventory, _, calls, _ = checkpoint_network
    download.fetch(tmp_path)
    assert calls == [item["path"] for item in inventory["objects"]]
    assert json.loads((tmp_path / source.SOURCE_MANIFEST).read_text()) == inventory
    resolved = resolve_model(tmp_path)
    assert resolved.identity["generations"] == {
        item["path"]: item["generation"] for item in inventory["objects"]
    }
    # Preserve manifest bytes already bound by an exported model package.
    manifest = tmp_path / source.SOURCE_MANIFEST
    manifest.write_text(json.dumps(inventory, separators=(",", ":")))
    before = manifest.read_bytes()
    calls.clear()
    download.fetch(tmp_path)
    assert calls == []
    assert manifest.read_bytes() == before


def test_same_size_corruption_is_redownloaded(tmp_path, checkpoint_network):
    inventory, contents, calls, _ = checkpoint_network
    download.fetch(tmp_path)
    relative = inventory["objects"][0]["path"]
    (tmp_path / relative).write_bytes(b"x" * len(contents[relative]))
    calls.clear()
    download.fetch(tmp_path)
    assert calls == [relative]
    assert (tmp_path / relative).read_bytes() == contents[relative]
    resolve_model(tmp_path)


@pytest.mark.parametrize("damage", ["same_size", "truncated"])
def test_bad_response_never_promotes_a_file_or_manifest(
    tmp_path, monkeypatch, checkpoint_network, damage
):
    inventory, contents, _, _ = checkpoint_network
    relative = inventory["objects"][0]["path"]
    content = contents[relative]
    bad = b"x" * len(content) if damage == "same_size" else content[:-1]
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: io.BytesIO(bad))
    with pytest.raises(ArtifactError, match="integrity mismatch"):
        download.fetch(tmp_path)
    assert not (tmp_path / relative).exists()
    assert not (tmp_path / source.SOURCE_MANIFEST).exists()
    assert not list(tmp_path.rglob("*.partial"))


def test_network_failure_cleans_partial_and_resumes_verified_files(
    tmp_path, monkeypatch, checkpoint_network
):
    inventory, _, calls, open_object = checkpoint_network
    interrupted = inventory["objects"][1]["path"]

    class Interrupted(io.BytesIO):
        def read(self, count):
            if self.tell():
                raise OSError("connection lost")
            return super().read(3)

    def fail_second(url, timeout):
        response = open_object(url, timeout)
        return Interrupted(response.read()) if calls[-1] == interrupted else response

    monkeypatch.setattr(download, "urlopen", fail_second)
    with pytest.raises(OSError, match="connection lost"):
        download.fetch(tmp_path)
    assert (tmp_path / inventory["objects"][0]["path"]).is_file()
    assert not (tmp_path / interrupted).exists()
    assert not (tmp_path / source.SOURCE_MANIFEST).exists()
    assert not list(tmp_path.rglob("*.partial"))
    calls.clear()
    monkeypatch.setattr(download, "urlopen", open_object)
    download.fetch(tmp_path)
    assert calls == [item["path"] for item in inventory["objects"][1:]]
    resolve_model(tmp_path)


def test_failed_repair_invalidates_a_previous_completion_manifest(
    tmp_path, monkeypatch, checkpoint_network
):
    inventory, _, _, _ = checkpoint_network
    download.fetch(tmp_path)
    (tmp_path / inventory["objects"][0]["path"]).write_bytes(b"corrupt")

    def unavailable(*args, **kwargs):
        raise OSError("pinned generation unavailable")

    monkeypatch.setattr(download, "urlopen", unavailable)
    with pytest.raises(OSError, match="pinned generation unavailable"):
        download.fetch(tmp_path)
    assert not (tmp_path / source.SOURCE_MANIFEST).exists()
    assert not list(tmp_path.rglob("*.partial"))


def test_download_module_cli_from_another_directory(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    command = [sys.executable, "-S", "-m", "dexinf.models.pi05.checkpoint_download"]
    result = subprocess.run(
        [*command, "--help"], cwd=tmp_path, env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "--out" in result.stdout
    # Exercise the real --out path before any network request, not just argparse.
    destination = tmp_path / "fixture"
    destination.mkdir()
    unknown = destination / "user-observation.json"
    unknown.write_text("preserve this file")
    result = subprocess.run(
        [*command, "--out", str(destination)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Uninventoried PI0.5 checkpoint files" in result.stderr
    assert "user-observation.json" in result.stderr
    assert unknown.read_text() == "preserve this file"


def test_package_entry_retains_out_cli(tmp_path, checkpoint_network):
    assert download.main(["--out", str(tmp_path)]) == 0
    resolve_model(tmp_path)


@pytest.mark.parametrize(
    "kind",
    ["legacy_object", "current_object", "legacy_manifest", "current_manifest", "atomic_manifest"],
)
def test_orphaned_download_temps_do_not_block_resume(tmp_path, checkpoint_network, kind):
    inventory, _, _, _ = checkpoint_network
    target = tmp_path / inventory["objects"][0]["path"]
    manifest = tmp_path / source.SOURCE_MANIFEST
    orphan = {
        "legacy_object": target.with_name(target.name + ".partial"),
        "current_object": target.with_name(f".{target.name}.deadbeef.partial"),
        "legacy_manifest": manifest.with_name(manifest.name + ".partial"),
        "current_manifest": manifest.with_name(f".{manifest.name}.deadbeef.partial"),
        "atomic_manifest": manifest.with_name(f".{manifest.name}.deadbeef"),
    }[kind]
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_bytes(b"interrupted download")
    download.fetch(tmp_path)
    assert not orphan.exists()
    resolve_model(tmp_path)


@pytest.mark.parametrize("name", ["notes.json", ".norm_stats.json.backup.partial"])
def test_unknown_files_are_not_deleted_as_temporary(tmp_path, checkpoint_network, name):
    inventory, _, calls, _ = checkpoint_network
    target = tmp_path / inventory["objects"][0]["path"]
    unknown = target.parent / name
    unknown.parent.mkdir(parents=True, exist_ok=True)
    unknown.write_bytes(b"user data")
    with pytest.raises(ArtifactError, match="Uninventoried"):
        download.fetch(tmp_path)
    assert unknown.read_bytes() == b"user data"
    assert not calls


@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_temp_cleanup_refuses_nonregular_entries(tmp_path, checkpoint_network, kind):
    inventory, _, calls, _ = checkpoint_network
    destination = tmp_path / "checkpoint"
    target = destination / inventory["objects"][0]["path"]
    target.parent.mkdir(parents=True)
    orphan = target.with_name(target.name + ".partial")
    outside = tmp_path / "outside"
    outside.write_bytes(b"preserve outside bytes")
    if kind == "symlink":
        orphan.symlink_to(outside)
    else:
        orphan.mkdir()
    with pytest.raises(ArtifactError, match="temporary must be a regular file"):
        download.fetch(destination)
    assert orphan.exists()
    assert outside.read_bytes() == b"preserve outside bytes"
    assert not calls


def test_all_target_parents_are_checked_before_cleanup(tmp_path, checkpoint_network):
    _, _, calls, _ = checkpoint_network
    destination = tmp_path / "checkpoint"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "params").symlink_to(outside, target_is_directory=True)
    orphan = outside / "_METADATA.partial"
    orphan.write_bytes(b"outside data")
    with pytest.raises(ArtifactError, match="paths cannot be symlinks"):
        download.fetch(destination)
    assert orphan.read_bytes() == b"outside data"
    assert not calls


def test_concurrent_alias_downloads_preserve_the_active_temporary(
    tmp_path, monkeypatch, checkpoint_network
):
    inventory, _, _, open_object = checkpoint_network
    destination = tmp_path / "checkpoint"
    destination.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(destination, target_is_directory=True)
    context = multiprocessing.get_context("fork")
    active = context.Event()
    release = context.Event()
    second_started = context.Event()
    second_network = context.Event()
    results = context.Queue()

    class Paused(io.BytesIO):
        def read(self, count):
            active.set()
            if not release.wait(10):
                raise TimeoutError("test did not release download")
            return super().read(count)

    def open_paused(url, timeout):
        response = open_object(url, timeout)
        if multiprocessing.current_process().name == "second":
            second_network.set()
        return Paused(response.read())

    monkeypatch.setattr(download, "urlopen", open_paused)

    def fetch_child(path, started=None):
        if started is not None:
            started.set()
        try:
            download.fetch(path)
            results.put("ok")
        except BaseException as error:
            results.put(repr(error))

    first = context.Process(target=fetch_child, args=(destination,), name="first")
    second = context.Process(target=fetch_child, args=(alias, second_started), name="second")
    first.start()
    try:
        assert active.wait(10)
        (temporary,) = destination.rglob("*.partial")
        second.start()
        assert second_started.wait(10)
        assert not second_network.wait(0.2)
        assert temporary.is_file()
    finally:
        release.set()
        first.join(10)
        if second.pid is not None:
            second.join(10)
        for process in (first, second):
            if process.pid is not None and process.is_alive():
                process.terminate()
                process.join()
    assert first.exitcode == second.exitcode == 0
    assert [results.get(timeout=2), results.get(timeout=2)] == ["ok", "ok"]
    assert not second_network.is_set()
    assert not list(destination.rglob("*.partial"))
    assert len(json.loads((destination / source.SOURCE_MANIFEST).read_text())["objects"]) == len(
        inventory["objects"]
    )
    resolve_model(destination)
