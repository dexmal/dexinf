"""Bind an external DM1 checkpoint to the image's native runtime."""

import argparse
from contextlib import contextmanager
import ctypes
import errno
import fcntl
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import tempfile

from dexinf.artifacts import ArtifactError
from dexinf.build import build_model
from dexinf.models import identify_adapter, resolve_model
from dexinf.models.dm1.adapter import DEFAULT_TARGET, PLAN, TARGETS
from dexinf.targets import cuda_device, target_identity


PREFIX = "dexinf-dm1-checkpoint-"
MARKER = ".dexinf-checkpoint-workspace"


def package(model, mode, bundle, target=DEFAULT_TARGET, tp=1):
    model = model.expanduser().absolute()
    adapter = identify_adapter(model)
    if adapter is None or adapter.family != "dm1":
        raise ArtifactError("serve-checkpoint requires a DM1 model directory")
    source = resolve_model(model)
    build_model(source, plan=PLAN, target=target, out=bundle, dm1_mode=mode, dm1_tp=tp)


def discard_stopped_workspace(path):
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not os.path.samestat(info, os.fstat(fd)):
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        marker = os.stat(MARKER, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISREG(marker.st_mode):
            shutil.rmtree(path)
    finally:
        os.close(fd)


def discard_stopped_workspaces(directory):
    for path in directory.glob(PREFIX + "*"):
        try:
            discard_stopped_workspace(path)
        except OSError as error:
            # A concurrent scan can remove the directory, or the marker may be absent.
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                print(f"serve-checkpoint: could not reclaim {path}: {error}", file=sys.stderr)


@contextmanager
def checkpoint_workspace():
    directory = Path(tempfile.gettempdir())
    discard_stopped_workspaces(directory)
    work = Path(tempfile.mkdtemp(prefix=PREFIX, dir=directory))
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        # The native process inherits this lock through both exec calls. Its
        # exit (including SIGKILL) makes the bundle reclaimable on next start.
        os.set_inheritable(fd, True)
        (work / MARKER).touch(mode=0o600)
        yield work
    finally:
        try:
            shutil.rmtree(work)
        finally:
            os.close(fd)


def stop_packaging(signum, _frame):
    raise SystemExit(128 + signum)


def cuda_devices(first, tp):
    """Query CUDA ordinals in the same visibility/order as the native worker."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise RuntimeError(f"Cannot load NVIDIA driver, check Docker --gpus: {error}") from error

    def check(call, *args):
        code = call(*args)
        if code:
            raise RuntimeError(
                f"{call.__name__} failed (CUDA error {code}), check GPU visibility and driver"
            )

    check(driver.cuInit, 0)
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount, ctypes.byref(count))
    if first + tp > count.value:
        raise ValueError(
            f"cuda:{first} with TP={tp} requires {first + tp} visible GPUs, found {count.value}"
        )
    for ordinal in range(first, first + tp):
        device = ctypes.c_int()
        name = ctypes.create_string_buffer(256)
        major, minor = ctypes.c_int(), ctypes.c_int()
        check(driver.cuDeviceGet, ctypes.byref(device), ordinal)
        check(driver.cuDeviceGetName, name, len(name), device)
        check(driver.cuDeviceComputeCapability, ctypes.byref(major), ctypes.byref(minor), device)
        yield name.value.decode(), (major.value, minor.value)


def checkpoint_target(device, tp, override):
    first = int((cuda_device(device) or "cuda:0").split(":")[1])
    if override is not None and override not in TARGETS:
        raise ValueError(f"Invalid DM1 target {override!r}, choose from {TARGETS}")
    selected = override
    for ordinal, (name, cc) in enumerate(cuda_devices(first, tp), first):
        # Match runtime/native/dm1/runtime.cc::validate_device, including cloud aliases.
        if name == "NVIDIA GeForce RTX 4090":
            target = "nvidia/rtx4090"
        elif name == "NVIDIA H100 80GB HBM3":
            target = "nvidia/h100"
        elif name.startswith("NVIDIA RTX PRO 6000 Blackwell") or name == "NVIDIA RPBZZZ6":
            target = "nvidia/pro6000"
        else:
            target = None
        gpu = f"cuda:{ordinal} ({name}, CC {cc[0]}.{cc[1]})"
        if target is None or cc != target_identity(target).compute_capability:
            raise ValueError(f"Unsupported DM1 GPU {gpu}, supported targets: {TARGETS}")
        if selected is not None and target != selected:
            raise ValueError(
                f"{gpu} does not match DM1 target {selected}, check --target and TP group"
            )
        selected = target
    print(f"serve-checkpoint: cuda:{first} TP={tp} target={selected}", file=sys.stderr)
    return selected


def serve_checkpoint(arguments):
    parser = argparse.ArgumentParser(prog="serve-checkpoint", allow_abbrev=False)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dm1-mode", choices=("cot", "no_cot", "nocot"), default="cot")
    parser.add_argument("--candidate", required=True, action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port")
    parser.add_argument("--device")
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default=os.environ.get("DEXINF_DM1_TARGET"),
        help=(
            "Optional. By default detect GeForce RTX 4090, RTX PRO 6000 Blackwell "
            "or H100 80GB HBM3. Overrides DEXINF_DM1_TARGET. "
            "All selected GPUs must match."
        ),
    )
    parser.add_argument(
        "--dm1-tp",
        type=int,
        choices=(1, 2, 4, 8),
        default=int(os.environ.get("DEXINF_DM1_TP", "1")),
    )
    args = parser.parse_args(arguments)
    target = checkpoint_target(args.device, args.dm1_tp, args.target)
    mode = "nocot" if args.dm1_mode == "no_cot" else args.dm1_mode
    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(signum, stop_packaging)
    with checkpoint_workspace() as work:
        bundle = work / "bundle"
        package(args.model, mode, bundle, target, args.dm1_tp)
        command = [
            "/usr/local/bin/dexinf",
            "serve",
            "--bundle",
            str(bundle),
            "--candidate",
            "--host",
            args.host,
        ]
        if args.port is not None:
            command.extend(("--port", args.port))
        if args.device is not None:
            command.extend(("--device", args.device))
        os.execv(command[0], command)


def main():
    try:
        if sys.argv[1:2] == ["--serve-checkpoint"]:
            return serve_checkpoint(sys.argv[2:])
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("model", type=Path)
        parser.add_argument("mode", choices=("cot", "nocot"))
        parser.add_argument("bundle", type=Path)
        parser.add_argument("--target", choices=TARGETS, default=DEFAULT_TARGET)
        parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=1)
        args = parser.parse_args()
        package(args.model, args.mode, args.bundle, args.target, args.tp)
    except (ArtifactError, ValueError, OSError, RuntimeError) as error:
        sys.exit(f"serve-checkpoint: {error}")


if __name__ == "__main__":
    sys.exit(main())
