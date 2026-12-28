"""Locate the immutable OpenDM implementation used by offline builds."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

OPENDM_REVISION = "8798d7e1d521b2d8571a5e64609c0bed17e5a94b"
MODULES = ("build_vision_trt",)


def resolve_source(path: str | Path | None = None) -> Path | None:
    value = path or os.environ.get("DEXINF_OPENDM_SOURCE")
    if not value:
        return None
    root = Path(value).expanduser().resolve(strict=True)

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        )
        return result.stdout.strip()

    if git("rev-parse", "HEAD") != OPENDM_REVISION:
        raise ValueError(f"OpenDM must be checked out at {OPENDM_REVISION}")
    # Include untracked source: it can shadow the pinned package just as a diff can.
    if git("status", "--porcelain", "--untracked-files=all", "--", "opendm", "pyproject.toml"):
        raise ValueError("OpenDM build source must be clean (opendm/ and pyproject.toml)")
    for module in MODULES:
        if not (root / "opendm" / "infer" / f"{module}.py").is_file():
            raise ValueError(f"Pinned OpenDM is missing {module}")
    return root


def subprocess_environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    package_root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(package_root)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TZ"] = "Asia/Shanghai"
    return env
