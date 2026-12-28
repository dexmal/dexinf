"""Download the registered PI0.5 Orbax revision without consulting a live listing."""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import os
import re
import stat
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from dexinf.artifacts import ArtifactError, file_record, read_json, write_json
from .source import SOURCE_BUCKET, SOURCE_MANIFEST, SOURCE_PREFIX, load_pinned_inventory

try:
    import google_crc32c
except ImportError:
    google_crc32c = None


BUCKET = SOURCE_BUCKET
PREFIX = SOURCE_PREFIX
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"


def _crc32c_table() -> tuple[int, ...]:
    table = []
    for index in range(256):
        value = index
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    return tuple(table)


CRC32C_TABLE = _crc32c_table()


def digest(path: Path) -> tuple[int, str, str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    crc = 0xFFFFFFFF
    fast_crc = google_crc32c.Checksum() if google_crc32c is not None else None
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            size += len(block)
            sha256.update(block)
            md5.update(block)
            if fast_crc is not None:
                fast_crc.update(block)
            else:
                for byte in block:
                    crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    crc32c = (
        base64.b64encode(struct.pack(">I", crc ^ 0xFFFFFFFF)).decode()
        if fast_crc is None
        else base64.b64encode(fast_crc.digest()).decode()
    )
    return size, sha256.hexdigest(), base64.b64encode(md5.digest()).decode(), crc32c


def _target(destination: Path, relative: str) -> Path:
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or PurePosixPath(relative).is_absolute()
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        raise ArtifactError(f"Unsafe PI0.5 object path: {relative!r}")
    target = destination / relative
    current = destination
    for part in PurePosixPath(relative).parts:
        current /= part
        if current.is_symlink():
            raise ArtifactError(f"PI0.5 checkpoint paths cannot be symlinks: {relative}")
    return target


def _matches(target: Path, item: dict) -> bool:
    return (
        target.is_file()
        and target.stat().st_size == item["size_bytes"]
        and file_record(target) == {key: item[key] for key in ("size_bytes", "sha256")}
    )


def _download(target: Path, item: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = quote(PREFIX + item["path"], safe="")
    query = urlencode({"alt": "media", "generation": item["generation"]})
    descriptor, name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".partial", dir=target.parent
    )
    temporary = Path(name)
    try:
        print(f"fetch {item['path']} ({item['size_bytes']} bytes)", flush=True)
        with (
            os.fdopen(descriptor, "wb") as output,
            urlopen(f"{API}/{encoded}?{query}", timeout=120) as source,
        ):
            while block := source.read(8 * 1024 * 1024):
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if not _matches(temporary, item):
            raise ArtifactError(f"Object integrity mismatch: {item['path']}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _destination_lock(destination: Path):
    # A sibling stays outside the source inventory. Keep its inode after unlock:
    # unlinking it could give waiting and new processes different locks.
    lock_path = destination.parent / f".{destination.name}.dexinf-download.lock"
    with os.fdopen(os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "w") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ArtifactError("PI0.5 download lock must be a regular file")
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _clean_orphaned_temporaries(targets: list[Path], manifest: Path) -> None:
    for target in [*targets, manifest]:
        if not target.parent.exists():
            continue
        # tempfile's generated names use eight lowercase letters/digits/underscores.
        random_suffix = r"[a-z0-9_]{8}"
        pattern = rf"\.{re.escape(target.name)}\.{random_suffix}\.partial"
        if target == manifest:
            pattern += rf"|\.{re.escape(target.name)}\.{random_suffix}"
        for candidate in target.parent.iterdir():
            if candidate.name != target.name + ".partial" and not re.fullmatch(
                pattern, candidate.name
            ):
                continue
            if not stat.S_ISREG(candidate.lstat().st_mode):
                raise ArtifactError(f"PI0.5 temporary must be a regular file: {candidate.name}")
            candidate.unlink()


def _fetch_locked(destination: Path, inventory: dict) -> None:
    objects = inventory["objects"]
    targets = [_target(destination, item["path"]) for item in objects]
    manifest = _target(destination, SOURCE_MANIFEST)
    # Validate all object/manifest parents before traversing any temp directory.
    _clean_orphaned_temporaries(targets, manifest)
    expected = {item["path"] for item in objects} | {SOURCE_MANIFEST, "manifest.json"}
    extras = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file() or path.is_symlink()
    } - expected
    if extras:
        raise ArtifactError(f"Uninventoried PI0.5 checkpoint files: {sorted(extras)}")
    try:
        missing = [
            (target, item) for target, item in zip(targets, objects) if not _matches(target, item)
        ]
        if missing:
            # Invalidate a prior completion marker before repairing any objects.
            manifest.unlink(missing_ok=True)
        for target, item in missing:
            _download(target, item)
        # Preserve a valid existing manifest's bytes (model packages bind its hash).
        if not manifest.is_file() or read_json(manifest) != inventory:
            write_json(manifest, inventory)
    except BaseException:
        manifest.unlink(missing_ok=True)
        raise
    print(f"verified {len(objects)} objects", flush=True)


def fetch(destination: Path) -> None:
    """Resume verified objects and publish the source manifest only on completion."""
    inventory = load_pinned_inventory()
    if inventory.get("source_bucket") != BUCKET or inventory.get("source_prefix") != PREFIX:
        raise ArtifactError("PI0.5 inventory does not describe the registered GCS checkpoint")
    destination = Path(destination).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    # Aliases of one directory must share both a lock and a cleanup namespace.
    destination = destination.resolve()
    with _destination_lock(destination):
        _fetch_locked(destination, inventory)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    fetch(parser.parse_args(argv).out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
