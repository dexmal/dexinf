"""Format handwritten native code without changing vendored or sealed inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
FROZEN_OR_GENERATED = {
    "runtime/kernels/dm05/cuda/dm05_prefix_input_rmsnorm.cu",
    "runtime/native/pi05/model_libtorch.h",
    "runtime/native/pi05/stage_api.h",
    "runtime/native/pi05/stage_api_extensions.h",
    "runtime/native/pi05/tokenizer_sentencepiece.h",
    "runtime/native/pi05/image_jpeg.c",
    "runtime/native/pi05/prefix_geometry.h",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--clang-format", default="clang-format")
    args = parser.parse_args()
    program = shutil.which(args.clang_format)
    if not program:
        parser.error("Install the style extra to provide clang-format 18.1.8")
    names = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"], text=True).split(
        "\0"
    )
    paths = [
        name
        for name in names
        if name.startswith("runtime/")
        and Path(name).suffix in {".c", ".cc", ".cpp", ".h", ".cuh", ".cu"}
        and "/generated/" not in name
        and "/third_party/" not in name
        and name not in FROZEN_OR_GENERATED
        and (ROOT / name).is_file()
    ]
    options = ["--dry-run", "--Werror"] if args.check else ["-i"]
    subprocess.run([program, *options, *paths], cwd=ROOT, check=True)
    print(f"{'Checked' if args.check else 'Formatted'} {len(paths)} native files")


if __name__ == "__main__":
    main()
