#!/usr/bin/env python3
"""Verify or reproduce the pinned header closure; never run at model startup."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
GUARD = b"#if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n"
END = (b'\n#else\n#error "This file should not be included when either '
       b'TORCH_STABLE_ONLY or TORCH_TARGET_VERSION is defined."\n'
       b'#endif  // !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_relative(name):
    value = Path(name)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError(f"Unsafe vendor path: {name}")
    return value


def verify(directory, manifest):
    for name, record in manifest["files"].items():
        data = (directory / "include" / checked_relative(name)).read_bytes()
        if len(data) != record["size_bytes"] or digest(data) != record["installed_sha256"]:
            raise ValueError(f"Vendor source identity mismatch: {name}")
    for name, record in manifest["licenses"].items():
        if digest((directory / checked_relative(name)).read_bytes()) != record["sha256"]:
            raise ValueError(f"Vendor license identity mismatch: {name}")


def run(args):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if args.verify:
        verify(ROOT, manifest)
        return
    if args.out is None:
        raise ValueError("Rebuild requires --out NEW_DIRECTORY")
    out = args.out.absolute()
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")

    def fetch(project, path, expected):
        rel = checked_relative(path)
        cache = args.cache / project / rel if args.cache else None
        if cache is not None and cache.is_file():
            data = cache.read_bytes()
        else:
            if args.offline:
                raise ValueError(f"Missing offline source: {project}/{path}")
            repo = "pytorch/pytorch" if project == "pytorch" else "NVIDIA/cutlass"
            commit = manifest[project + "_commit"]
            url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(data)
        if digest(data) != expected:
            raise ValueError(f"Upstream identity mismatch: {project}/{path}")
        return data

    def materialize(item):
        name, record = item
        data = fetch(record["project"], record["upstream_path"], record["upstream_sha256"])
        if record["transform"] == "packaging_stable_api_guard":
            data = GUARD + data + END
        elif record["transform"] == "configure_cmake_macros":
            for option in ["C10_BUILD_SHARED_LIBS", *manifest["cmake_disabled"]]:
                definition = "#define " + option if option == "C10_BUILD_SHARED_LIBS" else "/* #undef " + option + " */"
                data = data.replace(("#cmakedefine " + option).encode(), definition.encode())
        elif record["transform"] != "none":
            raise ValueError(f"Unknown source transform: {record['transform']}")
        if digest(data) != record["installed_sha256"]:
            raise ValueError(f"Rebuilt identity mismatch: {name}")
        return name, data

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".public-attention-", dir=out.parent))
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for name, data in executor.map(materialize, manifest["files"].items()):
                destination = temporary / "include" / checked_relative(name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
        for name, record in manifest["licenses"].items():
            data = fetch(record["project"], record["upstream_path"], record["sha256"])
            (temporary / checked_relative(name)).write_bytes(data)
        for name in ("manifest.json", "README.md", "rebuild.py"):
            shutil.copyfile(ROOT / name, temporary / name)
        verify(temporary, manifest)
        temporary.rename(out)
    except BaseException:
        shutil.rmtree(temporary)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    run(parser.parse_args())
