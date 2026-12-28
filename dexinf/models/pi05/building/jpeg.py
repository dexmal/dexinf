"""Build a native JPEG decoder against the pinned Pillow libjpeg-turbo."""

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

REVISION = "20ade4dea9589515a69793e447a6c6220b464535"


def build(source: Path, out: Path) -> dict:
    import PIL
    from PIL import features

    source = source.resolve(strict=True)
    if subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip() != REVISION or subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True
    ):
        raise ValueError("libjpeg-turbo source must be clean, pinned 3.1.0")
    if (
        features.version_codec("jpg") != "6.2"
        or features.version_feature("libjpeg_turbo") != "3.1.0"
    ):
        raise ValueError("This validated decoder requires Pillow's libjpeg-turbo 3.1.0 / ABI6.2")
    libraries = list(
        (Path(PIL.__file__).resolve().parent.parent / "pillow.libs").glob("libjpeg-*.so.*")
    )
    if len(libraries) != 1:
        raise ValueError("No unique Pillow libjpeg shared library")
    jpeg = libraries[0].resolve(strict=True)
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-jpeg-", dir=out.parent) as name:
        work = Path(name)
        commands = [
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(work / "headers"),
                "-DWITH_SIMD=OFF",
                "-DWITH_JPEG7=OFF",
                "-DWITH_JPEG8=OFF",
                "-DENABLE_TESTING=OFF",
            ],
            [
                "gcc",
                "-std=c11",
                "-O2",
                "-fPIC",
                "-shared",
                f"-I{source / 'src'}",
                f"-I{work / 'headers'}",
                str(SOURCE / "image_jpeg.c"),
                str(jpeg),
                f"-Wl,-rpath,{jpeg.parent}",
                "-o",
                str(work / "libpi05-jpeg.so"),
            ],
        ]
        with (work / "build.log").open("w") as log:
            for command in commands:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    log.flush()
                    raise RuntimeError((work / "build.log").read_text()[-10000:])
        linked = subprocess.check_output(["ldd", str(work / "libpi05-jpeg.so")], text=True)
        if "not found" in linked or "libpython" in linked:
            raise ValueError("JPEG decoder linkage differs")
        (work / "ldd.txt").write_text(linked)
        record = {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-pillow-equivalent-native-jpeg-build",
            "upstream_repository": "https://github.com/libjpeg-turbo/libjpeg-turbo",
            "upstream_revision": REVISION,
            "pillow_version": PIL.__version__,
            "libjpeg_turbo_version": "3.1.0",
            "jpeg_library": str(jpeg),
            "jpeg_library_sha256": sha256(jpeg),
            "library_sha256": sha256(work / "libpi05-jpeg.so"),
            "source_sha256": sha256(SOURCE / "image_jpeg.c"),
            "builder_sha256": sha256(Path(__file__).resolve()),
            "no_libpython_dependency": True,
            "commands": [
                [part.replace(str(work), "<out>") for part in command] for command in commands
            ],
        }
        (work / "build-manifest.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
        for name in ["LICENSE.md", "README.ijg"]:
            path = source / name
            if path.is_file():
                (work / name).write_bytes(path.read_bytes())
        os.rename(work, out)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libjpeg-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.libjpeg_source, args.out), indent=2))
