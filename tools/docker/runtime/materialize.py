#!/usr/bin/env python3
"""Fill a partial v2 bundle with byte-matched runtime files from the image."""

from __future__ import annotations

import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from dexinf.artifacts import file_record, read_json

EXECUTABLE = "runtime/bin/dexinf"
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
REGULAR = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
SHA256 = re.compile(r"[0-9a-f]{64}")


def checked_record(path, record):
    if not isinstance(record, dict):
        raise TypeError(f"Invalid file identity: {path}")
    size, digest = record.get("size_bytes"), record.get("sha256")
    if (
        type(size) is not int
        or size < 0
        or not isinstance(digest, str)
        or not SHA256.fullmatch(digest)
    ):
        raise ValueError(f"Invalid file identity: {path}")
    return {"size_bytes": size, "sha256": digest}


def validate_relative(path):
    if "\\" in path or any(part in {"", ".", ".."} for part in path.split("/")):
        raise ValueError(f"Invalid bundle path: {path!r}")


@contextmanager
def open_beneath(root, path, *, directory=False):
    """Open a regular file or directory beneath a fixed fd without following links."""
    validate_relative(path)
    parent = os.dup(root)
    try:
        parents, name = path.rsplit("/", 1) if "/" in path else ("", path)
        for part in parents.split("/") if parents else ():
            child = os.open(part, DIRECTORY, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(name, DIRECTORY if directory else REGULAR, dir_fd=parent)
        try:
            if not directory and not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"Bundle entry must be a regular file: {path}")
            yield fd
        finally:
            os.close(fd)
    finally:
        os.close(parent)


def copy_file(root, relative, destination, expected=None, *, verify=False):
    with open_beneath(root, relative) as fd:
        metadata = os.fstat(fd)
        if expected is not None and metadata.st_size != expected["size_bytes"]:
            raise ValueError(f"Bundle size mismatch: {relative}")
        if relative == EXECUTABLE and not metadata.st_mode & 0o111:
            raise ValueError("Profile executable is missing execute permission")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError(f"Conflicting bundle entry: {relative}")
        # Coreutils clones where the filesystem supports it and copies from the
        # already-open regular file when it does not.
        subprocess.run(
            ["cp", "--reflink=auto", "--", f"/proc/self/fd/{fd}", str(destination)],
            pass_fds=(fd,),
            check=True,
        )
        destination.chmod(0o755 if relative == EXECUTABLE else 0o644)
    if verify and file_record(destination) != expected:
        raise ValueError(f"Image runtime file differs from manifest: {relative}")


def copy_sidecars(root, stage, path):
    with open_beneath(root, path, directory=True) as fd:
        for child in os.listdir(fd):
            relative = f"{path}/{child}"
            info = os.stat(child, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                copy_sidecars(root, stage, relative)
            elif stat.S_ISREG(info.st_mode):
                if not (stage / relative).is_file():
                    copy_file(root, relative, stage / relative)
            else:
                raise ValueError(f"Sidecar must be a regular file or directory: {relative}")


def is_runtime_file(path):
    return path == EXECUTABLE or path.startswith("runtime/lib/")


def materialize(source, profiles, stage):
    with open_beneath(source, "manifest.json") as fd:
        manifest_path = stage / "manifest.json"
        with os.fdopen(os.dup(fd), "rb") as manifest_stream:
            manifest_path.write_bytes(manifest_stream.read())
    manifest = read_json(manifest_path)
    if (
        manifest.get("kind") != "execution_bundle"
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 2
        or not isinstance(manifest.get("runtime"), dict)
        or manifest["runtime"].get("executable") != EXECUTABLE
        or not isinstance(manifest.get("files"), dict)
    ):
        raise ValueError("Expected a schema 2 execution bundle and its original manifest")
    family = manifest.get("family")
    target = manifest.get("target")
    if not isinstance(family, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", family):
        raise ValueError("Invalid bundle family")
    if (
        not isinstance(target, dict)
        or not isinstance(target.get("name"), str)
        or not target["name"]
    ):
        raise ValueError("Missing bundle target")

    files = {path: checked_record(path, record) for path, record in manifest["files"].items()}
    executable = checked_record(EXECUTABLE, files.get(EXECUTABLE))
    for path in files:
        validate_relative(path)
        if (
            path == "manifest.json"
            or path.startswith(("validation/", "runtime/bin/"))
            and path != EXECUTABLE
        ):
            raise ValueError(f"Unexpected inventoried file: {path}")

    prefix = f"{family}/{executable['sha256']}"
    try:
        with open_beneath(profiles, prefix, directory=True) as profile:
            with open_beneath(profile, "profile.json") as fd:
                metadata = read_json(Path(f"/proc/self/fd/{fd}"))
            if (
                metadata.get("family") != family
                or metadata.get("executable_sha256") != executable["sha256"]
                or not isinstance(metadata.get("targets"), list)
                or target["name"] not in metadata["targets"]
            ):
                raise ValueError(
                    f"Image runtime profile does not support {family} on {target['name']}"
                )
            source_manifests = metadata.get("source_manifest_sha256s")
            if (
                not isinstance(source_manifests, list)
                or file_record(manifest_path)["sha256"] not in source_manifests
            ):
                raise ValueError("Bundle manifest is not approved by the image runtime profile")
            for path, record in files.items():
                if is_runtime_file(path):
                    # Check even files supplied in the partial package, then use
                    # only the image copy for the staged executable and libraries.
                    try:
                        with open_beneath(source, path) as fd:
                            if file_record(Path(f"/proc/self/fd/{fd}")) != record:
                                raise ValueError(
                                    f"Supplied runtime file differs from manifest: {path}"
                                )
                    except FileNotFoundError:
                        pass
                    copy_file(profile, path, stage / path, record, verify=True)
                else:
                    copy_file(source, path, stage / path, record)
    except FileNotFoundError as error:
        raise ValueError(
            f"Missing file for {family} on {target['name']} (profile {prefix}): {error.filename}"
        ) from error

    for sidecars in ("validation", "licenses"):
        try:
            os.stat(sidecars, dir_fd=source, follow_symlinks=False)
        except FileNotFoundError:
            continue
        copy_sidecars(source, stage, sidecars)


def replace_bundle(arguments, path):
    for index, argument in enumerate(arguments):
        if argument == "--bundle":
            return [*arguments[: index + 1], str(path), *arguments[index + 2 :]]
        if argument.startswith("--bundle="):
            return [*arguments[:index], f"--bundle={path}", *arguments[index + 1 :]]
    raise ValueError("Missing --bundle in runtime command")


def exit_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    source, entrypoint, *arguments = sys.argv[1:]
    profiles = Path(os.environ.get("DEXINF_RUNTIME_PROFILES", "/opt/dexinf-runtime/profiles"))
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, exit_on_signal)
    with tempfile.TemporaryDirectory(prefix="dexinf-bundle-", dir="/tmp") as temp:
        stage = Path(temp)
        source_fd = os.open(Path(source).resolve(strict=True), DIRECTORY)
        try:
            profile_fd = os.open(profiles, DIRECTORY)
            try:
                materialize(source_fd, profile_fd, stage)
            finally:
                os.close(profile_fd)
        finally:
            os.close(source_fd)
        command = [entrypoint, *replace_bundle(arguments, stage)]
        if arguments[0] == "infer":
            # A one-shot invocation releases the bundle after writing its result.
            return subprocess.run(command, check=False).returncode
        os.execv(entrypoint, command)


if __name__ == "__main__":
    try:
        status = main()
    except (OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Cannot materialize execution bundle: {error}")
    sys.exit(status if status is None or status >= 0 else 128 - status)
