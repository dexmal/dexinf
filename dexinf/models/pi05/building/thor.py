"""Build and package the complete Thor mixed-precision Pi05 candidate."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace


def build_thor_bundle(
    model,
    vision,
    report,
    out,
    *,
    flashrt_root,
    calibration_images,
    nvcc="nvcc",
    cxx="g++",
    evidence=None,
):
    from dexinf.models.pi05.candidate_bundle import assemble_candidate_bundle
    from dexinf.models.pi05.building.native import run
    from dexinf.models.pi05.building.thor_vision import build
    from dexinf.models.pi05.building.thor_calibrate import calibrate

    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if flashrt_root is None or calibration_images is None:
        raise ValueError("Thor mixed precision needs --flashrt-root and --calibration-images")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-thor-", dir=out.parent) as name:
        staging = Path(name)
        native = staging / "native"
        run(
            native,
            nvcc=nvcc,
            cxx=cxx,
            builder_image_id=None,
            dry_run=False,
            arch="110",
            precision="thor_fp8",
            flashrt_root=Path(flashrt_root),
        )
        engine_dir = staging / "vision"
        build(
            SimpleNamespace(
                vision=Path(vision),
                calibration=Path(calibration_images),
                out=engine_dir,
                precision="fp8",
            )
        )
        engine = engine_dir / "pi05-vision.engine"
        scales = staging / "quantization.json"
        calibrate(
            SimpleNamespace(
                root=staging,
                model=Path(model),
                vision=Path(vision),
                vision_report=Path(report),
                native=native,
                vision_engine=engine,
                images=Path(calibration_images),
                out=scales,
                margin=1.05,
            )
        )
        return assemble_candidate_bundle(
            Path(model),
            Path(vision),
            Path(report),
            native,
            out,
            evidence=evidence,
            vision_engine=engine,
            quantization=scales,
        )


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    for name in ("model", "vision", "report", "out", "flashrt-root", "calibration-images"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    print(json.dumps(build_thor_bundle(**vars(args)), indent=2))
