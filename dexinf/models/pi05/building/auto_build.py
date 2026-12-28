"""Build an experimental PI0.5 candidate from the pinned raw Orbax model.

Run inside the isolated, patched OpenPI build environment and a dexinf source
checkout with the PI0.5 CUDA sources. The final bundle is assembled atomically;
all intermediate conversion and compiler outputs stay in a temporary directory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from dexinf.artifacts import ArtifactError, canonical_digest
from dexinf.models.pi05.candidate_bundle import optimize_from_raw
from dexinf.models.pi05.upstream import PALIGEMMA_TOKENIZER_SHA256
from dexinf.models.pi05.building.native import (
    CUDA_TARGETS,
    ROOT,
    SOURCE,
    run as build_native,
    resolve_cuda_target,
    validate_prefix_tokens,
)
from dexinf.models.pi05.source_identity import source_hashes
from dexinf.models.pi05.building.conversion import (
    PINNED_CONVERTER_SHA256,
    file_record,
    finalize,
)
from dexinf.artifacts import hash_file as sha256

MIN_SPLIT_FREE_BYTES = 10 * 1024**3
MIN_SHARED_FREE_BYTES = 20 * 1024**3


def require_build_space(scratch: Path, output_parent: Path) -> None:
    """Conversion and the atomically published bundle coexist briefly."""
    shared = os.stat(scratch).st_dev == os.stat(output_parent).st_dev
    checks = (
        ((scratch, MIN_SHARED_FREE_BYTES),)
        if shared
        else (
            (scratch, MIN_SPLIT_FREE_BYTES),
            (output_parent, MIN_SPLIT_FREE_BYTES),
        )
    )
    for path, minimum in checks:
        free = shutil.disk_usage(path).free
        if free < minimum:
            raise ArtifactError(
                f"PI0.5 automatic build needs at least {minimum // 1024**3} GiB "
                f"free on {path}; currently {free / 1024**3:.1f} GiB."
            )


def _run(command: list[str], *, cwd: Path) -> None:
    result = subprocess.run(
        command, cwd=cwd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if result.returncode:
        raise RuntimeError(f"PI0.5 build step failed ({command[1]}): " + result.stdout[-2000:])


def converter_alias(raw: Path, staging: Path) -> Path:
    """Force the pinned OpenPI converter's PI0.5 path-string branch."""
    alias = staging / "pi05_libero_raw"
    alias.symlink_to(raw, target_is_directory=True)
    return alias


def build_native_component(
    native: Path,
    *,
    builder_image: str | None,
    nvcc: str,
    cxx: str,
    prefix_tokens: int = 968,
    arch: str | None = None,
    precision: str = "bf16",
    cuda_target: str | None = None,
) -> None:
    prefix_tokens = validate_prefix_tokens(prefix_tokens)
    cuda_target = resolve_cuda_target(arch, cuda_target)
    arch = cuda_target[3:]
    if builder_image is None:
        build_native(
            native,
            nvcc=nvcc,
            cxx=cxx,
            builder_image_id=os.environ.get("PI05_BUILDER_IMAGE_ID"),
            dry_run=False,
            prefix_tokens=prefix_tokens,
            arch=arch,
            precision=precision,
        )
        return
    if not (builder_image.startswith("sha256:") and len(builder_image) == 71):
        raise ArtifactError("PI0.5 builder image must be pinned by full sha256 image ID")
    staging = native.parent
    _run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python3",
            "-v",
            f"{ROOT}:/work/source:ro",
            "-v",
            f"{staging}:/work/staging",
            "-w",
            "/work/source",
            "-e",
            "PYTHONPATH=/work/source",
            builder_image,
            "-m",
            "dexinf.models.pi05.building.native",
            "--out",
            "/work/staging/native",
            "--nvcc",
            nvcc,
            "--cxx",
            cxx,
            "--prefix-tokens",
            str(prefix_tokens),
            "--builder-image-id",
            builder_image,
            "--arch",
            arch,
            "--precision",
            precision,
        ],
        cwd=ROOT,
    )


def build(
    raw: Path,
    openpi: Path,
    out: Path,
    *,
    device: str,
    nvcc: str,
    cxx: str,
    scratch: Path | None = None,
    builder_image: str | None = None,
    prefix_tokens: int = 968,
    vision_reference: tuple[Path, str] | None = None,
    arch: str | None = None,
    precision: str = "bf16",
    flashrt_root: Path | None = None,
    calibration_images: Path | None = None,
    cuda_target: str | None = None,
) -> dict:
    # Compact candidates are intermediate inputs for the Rust builder. The
    # public Python runtime retains its original 968-row execution contract.
    prefix_tokens = validate_prefix_tokens(prefix_tokens)
    from dexinf.models.pi05.building.native import validate_target

    cuda_target = resolve_cuda_target(arch, cuda_target)
    arch = cuda_target[3:]
    validate_target(arch, precision)
    if precision == "thor_fp8":
        if flashrt_root is None or calibration_images is None:
            raise ArtifactError("Pi05 thor_fp8 requires FlashRT headers and calibration images")
        if builder_image is not None:
            raise ArtifactError("Pi05 Thor TensorRT build runs in the selected Thor interpreter")
    if arch == "110" and (prefix_tokens != 968 or vision_reference is not None):
        raise ArtifactError(
            "PI0.5 Thor Python build requires 968 tokens and its own vision artifact"
        )
    if precision != "thor_fp8" and (flashrt_root is not None or calibration_images is not None):
        raise ArtifactError("PI0.5 Thor assets require thor_fp8 precision")
    raw, openpi, out = (Path(path).expanduser().resolve() for path in (raw, openpi, out))
    scratch = Path(scratch).expanduser().resolve() if scratch is not None else out.parent
    if scratch == out or out in scratch.parents:
        raise ArtifactError("PI0.5 scratch directory cannot be inside the bundle output")
    if out.exists():
        raise ArtifactError(f"PI0.5 output already exists: {out}")
    if not (SOURCE / "expert_qkv.cu").is_file():
        raise ArtifactError("PI0.5 automatic native build requires a dexinf source checkout")
    converter = openpi / "examples/convert_jax_model_to_pytorch.py"
    if file_record(converter)["sha256"] != PINNED_CONVERTER_SHA256:
        raise ArtifactError("PI0.5 automatic build requires the pinned OpenPI converter")
    from dexinf.models import resolve_model
    from dexinf.models.pi05.upstream import verify_upstream

    source = resolve_model(raw)
    if source.model_id != "pi05-libero":
        raise ArtifactError("PI0.5 automatic build requires the pinned pi05-libero model")
    verify_upstream(openpi, source.definition)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    require_build_space(scratch, out.parent)
    with tempfile.TemporaryDirectory(prefix=".pi05-auto-build-", dir=scratch) as name:
        staging = Path(name)
        converted = staging / "converted"
        vision = staging / "vision"
        native = staging / "native"
        converter_input = converter_alias(raw, staging)
        _run(
            [
                sys.executable,
                str(converter),
                "--checkpoint_dir",
                str(converter_input),
                "--config_name",
                "pi05_libero",
                "--output_path",
                str(converted),
            ],
            cwd=openpi,
        )
        conversion = finalize(raw, converted, openpi)
        (converted / "dexinfer-pi05-conversion.json").write_text(
            json.dumps(conversion, indent=2) + "\n"
        )
        from openpi.shared import download

        tokenizer = Path(
            download.maybe_download(
                "gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}
            )
        )
        if sha256(tokenizer) != PALIGEMMA_TOKENIZER_SHA256:
            raise ArtifactError("PI0.5 tokenizer differs from pinned PaliGemma")
        reference_args = (
            []
            if vision_reference is None
            else [
                "--reference-vision",
                str(vision_reference[0]),
                "--reference-vision-sha256",
                vision_reference[1],
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "dexinf.models.pi05.building.export_vision",
                "--raw",
                str(raw),
                "--converted",
                str(converted),
                "--openpi",
                str(openpi),
                "--tokenizer-model",
                str(tokenizer),
                "--device",
                device,
                "--out",
                str(vision),
                *reference_args,
            ],
            cwd=ROOT,
        )
        evidence = staging / "evidence"
        evidence.mkdir()
        (evidence / "conversion.json").write_text(
            json.dumps(conversion, indent=2, sort_keys=True) + "\n"
        )
        export_report = json.loads((vision / "report.json").read_text())
        if "plan_source_vision_reuse" in export_report:
            (evidence / "vision-plan-source-reuse.json").write_text(
                json.dumps(export_report["plan_source_vision_reuse"], indent=2, sort_keys=True)
                + "\n"
            )
        shutil.copyfile(vision / "vision-fixture.npz", evidence / "vision-fixture.npz")
        _run(
            [
                sys.executable,
                "-m",
                "dexinf.models.pi05.building.verify_vision",
                "--artifact",
                str(vision / "pi05-vision.ts"),
                "--fixture",
                str(evidence / "vision-fixture.npz"),
                "--out",
                str(evidence / "vision-independent.json"),
                "--device",
                device,
            ],
            cwd=ROOT,
        )
        if precision == "thor_fp8":
            from dexinf.models.pi05.building.inference_weights import extract
            from dexinf.models.pi05.building.thor import build_thor_bundle

            model = staging / "model"
            extract(raw, converted, openpi, model)
            manifest = build_thor_bundle(
                model,
                vision / "pi05-vision.ts",
                vision / "report.json",
                out,
                flashrt_root=flashrt_root,
                calibration_images=calibration_images,
                nvcc=nvcc,
                cxx=cxx,
                evidence=evidence,
            )
        else:
            build_native_component(
                native,
                builder_image=builder_image,
                nvcc=nvcc,
                cxx=cxx,
                arch=arch,
                precision=precision,
                prefix_tokens=prefix_tokens,
            )
            manifest = optimize_from_raw(
                raw,
                converted,
                openpi,
                vision / "pi05-vision.ts",
                vision / "report.json",
                native,
                out,
                evidence=evidence,
            )
    return {
        "bundle": str(out),
        "source_model_sha256": manifest["source_model_sha256"],
        "content_sha256": manifest["content_sha256"],
        "effective_weight_sha256": manifest["effective_weight_sha256"],
        "validated_quality": False,
    }


def main() -> None:
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("PI0.5 build terminated; cleaning temporary outputs")

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser()
    for name in ("raw", "openpi", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-source-map-digest", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--builder-image")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--prefix-tokens", type=int, choices=(968, 712, 544), default=968)
    parser.add_argument("--cuda-target", choices=tuple(CUDA_TARGETS))
    parser.add_argument("--arch", choices=("89", "90", "110"))
    parser.add_argument("--precision", choices=("bf16", "fp8", "thor_fp8"), default="bf16")
    parser.add_argument("--flashrt-root", type=Path)
    parser.add_argument("--calibration-images", type=Path)
    args = parser.parse_args()
    if canonical_digest(source_hashes()) != args.expected_source_map_digest:
        parser.error("PI0.5 build interpreter loaded different dexinf source")
    print(
        json.dumps(
            build(
                args.raw,
                args.openpi,
                args.out,
                device=args.device,
                nvcc=args.nvcc,
                cxx=args.cxx,
                scratch=args.scratch,
                builder_image=args.builder_image,
                arch=args.arch,
                precision=args.precision,
                flashrt_root=args.flashrt_root,
                calibration_images=args.calibration_images,
                prefix_tokens=args.prefix_tokens,
                cuda_target=args.cuda_target,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
