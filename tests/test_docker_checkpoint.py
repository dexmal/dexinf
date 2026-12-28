import errno
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.docker.builder.sync_dockerfile import ROOT, combined_dockerfile
from tools.docker.runtime import package_dm1


def test_combined_dockerfile_uses_the_standalone_builder():
    assert (ROOT / "Dockerfile").read_text() == combined_dockerfile(), (
        "Run python tools/docker/builder/sync_dockerfile.py"
    )


@pytest.mark.parametrize("spelling", ["nocot", "no_cot"])
def test_checkpoint_serve_passes_native_options(tmp_path, monkeypatch, spelling):
    monkeypatch.setattr(package_dm1.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(package_dm1.signal, "signal", lambda *args: None)
    monkeypatch.setenv("DEXINF_DM1_TARGET", "nvidia/rtx4090")

    def devices(first, tp):
        assert (first, tp) == (3, 2)
        return [("NVIDIA H100 80GB HBM3", (9, 0))] * tp

    monkeypatch.setattr(package_dm1, "cuda_devices", devices)
    packaged = []
    monkeypatch.setattr(package_dm1, "package", lambda *args: packaged.append(args))

    def inspect_exec(executable, command):
        model, mode, bundle, target, tp = packaged[0]
        assert target == "nvidia/h100"
        assert tp == 2
        assert (model, mode) == (Path("/model with spaces"), "nocot")
        assert command == [
            executable,
            "serve",
            "--bundle",
            str(bundle),
            "--candidate",
            "--host",
            "::1",
            "--port",
            "8123",
            "--device",
            "cuda:3",
        ]
        raise OSError("failed to exec")

    monkeypatch.setattr(package_dm1.os, "execv", inspect_exec)
    with pytest.raises(OSError, match="failed to exec"):
        package_dm1.serve_checkpoint(
            [
                "--port=8123",
                "--target=nvidia/h100",
                "--dm1-tp=2",
                "--candidate",
                "--model",
                "/model with spaces",
                "--dm1-mode",
                spelling,
                "--device",
                "cuda:3",
                "--host=::1",
            ]
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("options", [[], ["--candidate", "--bundle=other"]])
def test_checkpoint_requires_candidate_and_owns_bundle(options):
    with pytest.raises(SystemExit) as error:
        package_dm1.serve_checkpoint(["--model", "/model", *options])
    assert error.value.code == 2


def test_reclaims_only_workspaces_whose_native_process_has_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(package_dm1.tempfile, "tempdir", str(tmp_path))
    other = tmp_path / (package_dm1.PREFIX + "unrelated")
    other.mkdir(mode=0o700)
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
from tools.docker.runtime.package_dm1 import checkpoint_workspace
import os, sys
with checkpoint_workspace() as work:
    (work / "bundle").mkdir()
    print(work, flush=True)
    os.execv(sys.executable, [sys.executable, "-c", "import signal; signal.pause()"])
""",
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        work = Path(child.stdout.readline().strip())
        assert work.parent == tmp_path
        with package_dm1.checkpoint_workspace() as second:
            assert second != work and (work / "bundle").is_dir()
    finally:
        child.kill()
        child.wait(timeout=10)
        child.stdout.close()

    with package_dm1.checkpoint_workspace():
        assert not work.exists()
        assert other.is_dir()


@pytest.mark.parametrize("interrupt", [False, True])
def test_failed_or_interrupted_packaging_cleans_partial_bundle(tmp_path, interrupt):
    script = """
import os, signal, sys
from tools.docker.runtime import package_dm1

def interrupted_package(model, mode, bundle, target, tp):
    bundle.mkdir()
    (bundle / "partial").touch()
    os.kill(os.getpid(), signal.SIGTERM)

package_dm1.cuda_devices = lambda first, tp: [("NVIDIA GeForce RTX 4090", (8, 9))]
if sys.argv.pop() == "interrupt":
    package_dm1.package = interrupted_package
package_dm1.main()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "--serve-checkpoint",
            "--model",
            str(tmp_path / "missing"),
            "--candidate",
            "interrupt" if interrupt else "fail",
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(tmp_path)},
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == (143 if interrupt else 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("operation", ["rmtree", "flock"])
def test_unreclaimable_old_workspace_does_not_prevent_packaging(
    tmp_path, monkeypatch, capsys, operation
):
    monkeypatch.setattr(package_dm1.tempfile, "tempdir", str(tmp_path))
    stale = tmp_path / (package_dm1.PREFIX + "stale")
    available = tmp_path / (package_dm1.PREFIX + "available")
    for path in (stale, available):
        path.mkdir(mode=0o700)
        (path / package_dm1.MARKER).touch()

    if operation == "rmtree":
        remove = package_dm1.shutil.rmtree

        def denied(path):
            if path == stale:
                raise PermissionError(errno.EACCES, "cleanup denied")
            return remove(path)

        monkeypatch.setattr(package_dm1.shutil, "rmtree", denied)
    else:
        lock = package_dm1.fcntl.flock
        stale_info = stale.stat()

        def failed(fd, flags):
            if os.path.samestat(stale_info, os.fstat(fd)):
                raise OSError(errno.EIO, "cleanup lock failed")
            return lock(fd, flags)

        monkeypatch.setattr(package_dm1.fcntl, "flock", failed)

    with package_dm1.checkpoint_workspace() as work:
        (work / "bundle").mkdir()
        assert not available.exists()
    assert list(tmp_path.iterdir()) == [stale]
    assert f"could not reclaim {stale}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name,cc,target",
    [
        ("NVIDIA GeForce RTX 4090", (8, 9), "nvidia/rtx4090"),
        ("NVIDIA H100 80GB HBM3", (9, 0), "nvidia/h100"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), "nvidia/pro6000"),
        ("NVIDIA RPBZZZ6", (12, 0), "nvidia/pro6000"),
    ],
)
def test_auto_target(monkeypatch, name, cc, target):
    def devices(first, tp):
        assert (first, tp) == (0, 1)
        return [(name, cc)]

    monkeypatch.setattr(package_dm1, "cuda_devices", devices)
    assert package_dm1.checkpoint_target(None, 1, None) == target


@pytest.mark.parametrize(
    "gpu",
    [
        ("NVIDIA GeForce RTX 4090 D", (8, 9)),
        ("NVIDIA H200", (9, 0)),
        ("NVIDIA H100 80GB HBM3", (8, 9)),
    ],
)
def test_auto_target_rejects_unknown_gpu(monkeypatch, gpu):
    monkeypatch.setattr(package_dm1, "cuda_devices", lambda first, tp: [gpu])
    with pytest.raises(ValueError, match="Unsupported DM1 GPU cuda:0"):
        package_dm1.checkpoint_target(None, 1, None)


def test_checkpoint_rejects_mixed_tp_and_wrong_environment(monkeypatch):
    devices = [("NVIDIA RPBZZZ6", (12, 0)), ("NVIDIA H100 80GB HBM3", (9, 0))]
    monkeypatch.setattr(package_dm1, "cuda_devices", lambda first, tp: devices[:tp])
    with pytest.raises(ValueError, match="cuda:2 .*does not match DM1 target nvidia/pro6000"):
        package_dm1.checkpoint_target("cuda:1", 2, None)
    monkeypatch.setenv("DEXINF_DM1_TARGET", "nvidia/rtx4090")
    with pytest.raises(ValueError, match="does not match DM1 target nvidia/rtx4090"):
        package_dm1.serve_checkpoint(["--candidate", "--model", "/model"])
    with pytest.raises(ValueError, match="CUDA ordinal"):
        package_dm1.checkpoint_target("cuda:-1", 1, None)
