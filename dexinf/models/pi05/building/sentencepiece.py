"""Build the pinned standalone SentencePiece tokenizer (no Python linkage)."""

from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
from dexinf.artifacts import hash_file as sha256
from dexinf.models.pi05.building.native import SOURCE

REVISION = "31646a467d2051eb904e0b45de3a73e91fe1c1e3"


def build(source: Path, out: Path) -> dict:
    source = source.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if revision != REVISION or dirty:
        raise ValueError("SentencePiece source must be clean, pinned v0.2.1")
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-spm-", dir=out.parent) as name:
        work = Path(name)
        commands = [
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(work / "build"),
                "-DSPM_ENABLE_SHARED=OFF",
                "-DSPM_ENABLE_TCMALLOC=OFF",
                "-DSPM_BUILD_TEST=OFF",
                "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            ["cmake", "--build", str(work / "build"), "--target", "sentencepiece-static", "-j8"],
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-pthread",
                f"-I{source / 'src'}",
                str(SOURCE / "tokenizer_sentencepiece.cc"),
                str(work / "build/src/libsentencepiece.a"),
                "-o",
                str(work / "libpi05-tokenizer.so"),
            ],
        ]
        with (work / "build.log").open("w") as log:
            for command in commands:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    log.flush()
                    raise RuntimeError((work / "build.log").read_text()[-10000:])
        linked = subprocess.check_output(["ldd", str(work / "libpi05-tokenizer.so")], text=True)
        if "not found" in linked or "libpython" in linked:
            raise RuntimeError("SentencePiece linkage incomplete or uses Python")
        (work / "ldd.txt").write_text(linked)
        (work / "SENTENCEPIECE_LICENSE").write_bytes((source / "LICENSE").read_bytes())
        record = {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-standalone-sentencepiece-build",
            "upstream_revision": revision,
            "upstream_repository": "https://github.com/google/sentencepiece",
            "source_sha256": {
                n: sha256(SOURCE / n)
                for n in ("tokenizer_sentencepiece.h", "tokenizer_sentencepiece.cc")
            },
            "builder_sha256": sha256(Path(__file__).resolve()),
            "library_sha256": sha256(work / "libpi05-tokenizer.so"),
            "no_libpython_dependency": True,
            "commands": [
                [part.replace(str(work), "<out>") for part in command] for command in commands
            ],
        }
        (work / "build-manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        os.rename(work, out)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentencepiece-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.sentencepiece_source, args.out), indent=2))
