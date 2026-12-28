"""Build a PI0.5 Rust execution bundle from raw Orbax weights.

The Python candidate builder remains the conversion/vision/stage compiler.
This builder then compiles the owning C++ model, standalone tokenizer and
JPEG adapter, and the shared Rust service. All outputs have new identities;
no quality result is inherited from a previously built candidate.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

from dexinf.artifacts import ArtifactError, canonical_digest, hash_file, write_json
from dexinf.models.pi05.building.auto_build import build as build_candidate, require_build_space
from dexinf.models.pi05.building.execution_bundle import build as assemble, linked
from dexinf.models.pi05.building.jpeg import build as build_jpeg, REVISION as JPEG_REVISION
from dexinf.models.pi05.building.libtorch_model import build as build_model
from dexinf.models.pi05.building.sentencepiece import (
    build as build_tokenizer,
    REVISION as SPM_REVISION,
)
from dexinf.models.pi05.building.native import (
    CUDA_TARGETS,
    SOURCE,
    validate_cuda_target,
    validate_prefix_tokens,
)
from dexinf.models.pi05.source_identity import source_hashes


def require_pinned_source(source: Path, revision: str, name: str) -> None:
    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if head != revision or dirty:
        raise ArtifactError(f"{name} source must be clean at {revision}")


def snapshot_workspace(source: Path, out: Path) -> dict[str, str]:
    """Freeze build inputs; never compile in or write to the user's checkout."""
    required = [source / name for name in ("Cargo.toml", "Cargo.lock", "dexinf/targets.json")]
    for name in ("dexinf-core", "dexinf-model-dm05", "dexinf-model-pi05", "dexinf-runtime"):
        required.append(source / "runtime/crates" / name / "Cargo.toml")
    required.extend(
        source / "tests/fixtures" / name
        for name in ("target_identity_contract.json", "pi05_build_target_contract.json")
    )
    required.extend(
        source / "dexinf/models/dm05/definitions" / name
        for name in ("dm05-libero.json", "dm05-robotwin2.json")
    )
    missing = [str(path.relative_to(source)) for path in required if not path.is_file()]
    if missing:
        raise ArtifactError("--runtime-source lacks required Cargo inputs: " + ", ".join(missing))
    files = [*required[:3]]
    for directory in (
        "runtime/crates",
        "runtime/native",
        "tests/native",
        "tests/fixtures",
        "dexinf",
    ):
        files.extend(
            path
            for path in sorted((source / directory).rglob("*"))
            if path.is_file() and not {"target", "__pycache__"}.intersection(path.parts)
        )
    # Include standalone diagnostic sources bound by source identity receipts.
    # Formal build implementations are already included in the package above.
    files.extend(path for path in sorted((source / "tools/scripts").glob("pi05_*.py")))
    files.extend(
        path
        for path in (source / "tools/__init__.py", source / "tools/scripts/__init__.py")
        if path.is_file()
    )
    inventory = {}
    for path in files:
        if path.is_symlink() or source not in path.resolve().parents:
            raise ArtifactError(f"Rust build input escapes source checkout: {path}")
        relative = path.relative_to(source)
        destination = out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        before = hash_file(path)
        shutil.copy2(path, destination)
        if hash_file(destination) != before or hash_file(path) != before:
            raise ArtifactError(f"Rust source changed during snapshot: {path}")
        inventory[str(relative)] = before
    # Bind the workspace to the exact native ABI compiled by this interpreter.
    for name in ("model_libtorch.h", "stage_api.h", "tokenizer_sentencepiece.h", "image_jpeg.c"):
        actual = source / "runtime/native/pi05" / name
        if not actual.is_file() or hash_file(actual) != hash_file(SOURCE / name):
            raise ArtifactError(f"Rust checkout and installed native ABI differ: {name}")
        inventory[f"runtime/native/pi05/{name}"] = hash_file(actual)
    return inventory


def build_rust(
    workspace: Path,
    model: Path,
    tokenizer: Path,
    jpeg: Path,
    *,
    cargo: str,
    offline: bool,
    source_inventory: dict,
) -> Path:
    env = os.environ.copy()
    if any(env.get(key) for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER")):
        raise ArtifactError("Unset Rust compiler wrappers for the verified PI0.5 build")
    if any(key.startswith("CARGO_PROFILE_") for key in env):
        raise ArtifactError("Unset Cargo profile overrides for the verified PI0.5 build")
    cargo_path = shutil.which(cargo)
    if cargo_path is None:
        raise ArtifactError(f"Cargo executable is unavailable: {cargo}")
    # A configured RUSTC is explicit and recorded; otherwise use the sibling
    # toolchain executable, including a rustup shim when Cargo is a shim.
    rustc = env.get("RUSTC", str(Path(cargo_path).parent / "rustc"))
    rustc_version = subprocess.check_output([rustc, "-vV"], text=True).strip()
    env["RUSTC"] = rustc
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    env.update(
        PI05_LIBTORCH_MODEL_DIR=str(model),
        PI05_SENTENCEPIECE_NATIVE_DIR=str(tokenizer),
        PI05_JPEG_NATIVE_DIR=str(jpeg),
        CARGO_TARGET_DIR=str(workspace / "target"),
    )
    providers = set()
    for directory, name in (
        (model, "libpi05-model-libtorch.so"),
        (tokenizer, "libpi05-tokenizer.so"),
        (jpeg, "libpi05-jpeg.so"),
    ):
        providers.update(path.parent for path in linked(directory / name).values())
    # $ORIGIN is literal, passed directly to the linker without a shell.
    flags = ["-C", "link-arg=-Wl,-rpath,$ORIGIN/../lib"]
    for path in sorted(providers):
        flags += ["-C", f"link-arg=-Wl,-rpath-link,{path}"]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    command = [
        cargo,
        "build",
        "--locked",
        "--release",
        "-p",
        "dexinf-runtime",
        "--features",
        "pi05-runtime",
        "--bin",
        "dexinf",
    ]
    if offline:
        command.append("--offline")
    with (workspace / "rust-build.log").open("w") as log:
        completed = subprocess.run(
            command, env=env, cwd=workspace, stdout=log, stderr=subprocess.STDOUT
        )
    if completed.returncode:
        raise RuntimeError(
            "PI0.5 Rust build failed: " + (workspace / "rust-build.log").read_text()[-8000:]
        )
    binaries = {name: hash_file(workspace / "target/release" / name) for name in ("dexinf",)}
    write_json(
        workspace / "rust-build.json",
        {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "scope": "pi05-owning-rust-runtime-build",
            "source_files": source_inventory,
            "source_digest": canonical_digest(source_inventory),
            "binary_sha256": binaries,
            "cargo_version": subprocess.check_output([cargo, "--version"], text=True).strip(),
            "rustc": rustc,
            "rustc_verbose_version": rustc_version,
            "command": command,
            "rustflags": flags,
            "builder_sha256": hash_file(Path(__file__)),
        },
    )
    return workspace / "rust-build.json"


def build(
    raw: Path,
    openpi: Path,
    out: Path,
    *,
    runtime_source: Path,
    sentencepiece_source: Path,
    libjpeg_source: Path,
    device: str = "cuda:0",
    nvcc: str = "nvcc",
    cxx: str = "g++",
    cargo: str = "cargo",
    offline: bool = False,
    scratch: Path | None = None,
    builder_image: str | None = None,
    prefix_tokens: int = 968,
    vision_trt_plan: Path | None = None,
    prefix_trt_plan: Path | None = None,
    sampling_mode: str = "legacy_euler_t10",
    sampling_steps: int | None = None,
    student_checkpoint: Path | None = None,
    cuda_target: str = "sm_89",
    precision: str = "bf16",
    flashrt_root: Path | None = None,
    calibration_images: Path | None = None,
) -> dict:
    prefix_tokens = validate_prefix_tokens(prefix_tokens)
    cuda_target = validate_cuda_target(cuda_target)
    from dexinf.models.pi05.building.native import validate_target

    validate_target(cuda_target[3:], precision)
    if cuda_target == "sm_110" and (
        prefix_tokens != 968 or vision_trt_plan or prefix_trt_plan or student_checkpoint
    ):
        raise ArtifactError(
            "PI0.5 Thor Rust build requires 968 tokens and its own vision/calibration assets"
        )
    if precision == "thor_fp8" and (flashrt_root is None or calibration_images is None):
        raise ArtifactError("Pi05 thor_fp8 requires FlashRT headers and calibration images")
    if precision != "thor_fp8" and (flashrt_root is not None or calibration_images is not None):
        raise ArtifactError("PI0.5 Thor assets require thor_fp8 precision")
    if sampling_mode not in {"legacy_euler_t10", "raw_euler_n1", "raw_euler_steps", "snapflow1"}:
        raise ArtifactError(f"Unsupported PI0.5 sampling mode: {sampling_mode!r}")
    if sampling_mode == "raw_euler_steps":
        if type(sampling_steps) is not int or not 1 <= sampling_steps <= 10:
            raise ArtifactError(
                "raw_euler_steps requires integer --sampling-steps from 1 through 10"
            )
    elif sampling_steps is not None:
        raise ArtifactError("--sampling-steps requires --sampling-mode raw_euler_steps")
    if sampling_mode == "snapflow1":
        if student_checkpoint is None:
            raise ArtifactError("PI0.5 snapflow1 build requires --student-checkpoint")
        student_checkpoint = student_checkpoint.expanduser().resolve(strict=True)
    elif student_checkpoint is not None:
        raise ArtifactError("--student-checkpoint requires --sampling-mode snapflow1")
    vision_trt_plan = (
        vision_trt_plan.expanduser().resolve(strict=True) if vision_trt_plan is not None else None
    )
    prefix_trt_plan = (
        prefix_trt_plan.expanduser().resolve(strict=True) if prefix_trt_plan is not None else None
    )
    from dexinf.models.pi05.vision_artifact import plan_vision_source

    vision_reference = None
    for backend, path in (("vision", vision_trt_plan), ("prefix", prefix_trt_plan)):
        if path is not None:
            plan = json.loads(path.read_text())
            if (
                plan.get("kind") != "pi05-trt-bundle-input"
                or plan.get("backend") != backend
                or plan.get("provenance", {}).get("prefix_tokens") != prefix_tokens
                or plan.get("provenance", {}).get("target", {}).get("compute_capability")
                != CUDA_TARGETS[cuda_target]["compute_capability"]
                or (backend == "vision" and prefix_tokens == 968)
            ):
                raise ArtifactError(f"PI0.5 {backend} TRT plan/geometry differs")
            reference = plan_vision_source(plan)
            if reference is not None:
                if vision_reference is not None and reference[1] != vision_reference[1]:
                    raise ArtifactError("PI0.5 TRT plans use different source vision artifacts")
                vision_reference = reference
    out = out.expanduser().absolute()
    scratch = (scratch or out.parent).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    if scratch == out or out in scratch.parents:
        raise ArtifactError("PI0.5 scratch cannot be inside the output bundle")
    # Jetson's build interpreter may need its installed cuDSS search path.
    # Native providers are still recorded and verified; the finished model
    # carries its own RUNPATH and does not depend on this build environment.
    if cuda_target != "sm_110" and os.environ.get("LD_LIBRARY_PATH"):
        raise ArtifactError("Unset LD_LIBRARY_PATH for the pinned PI0.5 native build")
    runtime_source = runtime_source.expanduser().resolve(strict=True)
    sentencepiece_source = sentencepiece_source.expanduser().resolve(strict=True)
    libjpeg_source = libjpeg_source.expanduser().resolve(strict=True)
    require_pinned_source(sentencepiece_source, SPM_REVISION, "SentencePiece")
    require_pinned_source(libjpeg_source, JPEG_REVISION, "libjpeg-turbo")
    subprocess.run([cargo, "--version"], check=True, stdout=subprocess.DEVNULL)
    # Fail before expensive conversion when installed providers cannot execute
    # the previously validated arithmetic and RGB JPEG path.
    import torch
    from PIL import features

    if cuda_target == "sm_110":
        if torch.version.cuda is None or int(torch.version.cuda.split(".")[0]) < 13:
            raise ArtifactError("Rust PI0.5 Thor build requires a CUDA 13+ PyTorch provider")
        if torch.cuda.get_device_capability(device) != (11, 0):
            raise ArtifactError("Rust PI0.5 Thor build requires a Thor SM110 GPU")
    elif torch.__version__ != "2.7.1+cu126":
        raise ArtifactError("Rust PI0.5 build currently requires torch 2.7.1+cu126")
    if (
        features.version_codec("jpg") != "6.2"
        or features.version_feature("libjpeg_turbo") != "3.1.0"
    ):
        raise ArtifactError("Rust PI0.5 build requires Pillow libjpeg-turbo 3.1.0 / ABI6.2")
    scratch.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.statvfs(out.parent).f_flag & os.ST_NOEXEC:
        raise ArtifactError(
            "Rust output must use an executable filesystem; conversion scratch may be noexec"
        )
    require_build_space(scratch, out.parent)
    # Rust/native outputs must execute during dependency verification. Keep
    # them with the final bundle, independently from conversion-only scratch.
    # The compiler needs an extra 2 GiB beyond the candidate-builder guard.
    output_minimum = (22 if os.stat(scratch).st_dev == os.stat(out.parent).st_dev else 12) * 1024**3
    if shutil.disk_usage(out.parent).free < output_minimum:
        raise ArtifactError(
            f"Rust PI0.5 build needs at least {output_minimum // 1024**3} GiB free on {out.parent}"
        )
    with tempfile.TemporaryDirectory(prefix=".pi05-rust-build-", dir=out.parent) as directory:
        work = Path(directory)
        workspace = work / "source"
        inventory = snapshot_workspace(runtime_source, workspace)
        python_sources = source_hashes()
        native_sources = {
            path.name: hash_file(path)
            for path in sorted(SOURCE.iterdir())
            if path.suffix in (".cc", ".cu", ".c", ".h", ".cuh")
        }
        base_candidate = (
            work / "candidate-base" if sampling_mode == "snapflow1" else work / "candidate"
        )
        converted = build_candidate(
            raw,
            openpi,
            base_candidate,
            device=device,
            nvcc=nvcc,
            cxx=cxx,
            scratch=scratch,
            builder_image=builder_image,
            prefix_tokens=prefix_tokens,
            vision_reference=vision_reference,
            cuda_target=cuda_target,
            precision=precision,
            flashrt_root=flashrt_root,
            calibration_images=calibration_images,
        )
        candidate = base_candidate
        if sampling_mode == "snapflow1":
            from dexinf.models.pi05.candidate_bundle import assemble_candidate_bundle
            from dexinf.models.pi05.building.student_weights import extract as extract_student

            student_model = work / "student-model"
            student_manifest = extract_student(
                student_checkpoint, base_candidate / "model", student_model
            )
            candidate = work / "candidate"
            student_bundle = assemble_candidate_bundle(
                student_model,
                base_candidate / "vision/pi05-vision.ts",
                base_candidate / "vision/report.json",
                base_candidate / "native",
                candidate,
                base_candidate / "evidence" if (base_candidate / "evidence").is_dir() else None,
            )
            converted = {
                **converted,
                "effective_weight_sha256": student_manifest["effective_weight_sha256"],
                "content_sha256": student_bundle["content_sha256"],
                "model_variant": "snapflow1",
                "sampling_mode": "snapflow1",
            }
        model, tokenizer, jpeg = (
            work / name for name in ("model-native", "tokenizer-native", "jpeg-native")
        )
        build_model(model, candidate / "native", cxx, prefix_tokens=prefix_tokens)
        build_tokenizer(sentencepiece_source, tokenizer)
        build_jpeg(libjpeg_source, jpeg)
        record = build_rust(
            workspace,
            model,
            tokenizer,
            jpeg,
            cargo=cargo,
            offline=offline,
            source_inventory=inventory,
        )
        if (
            source_hashes() != python_sources
            or {
                path.name: hash_file(path)
                for path in sorted(SOURCE.iterdir())
                if path.suffix in (".cc", ".cu", ".c", ".h", ".cuh")
            }
            != native_sources
        ):
            raise ArtifactError("PI0.5 Python/native build inputs changed during compilation")
        require_pinned_source(sentencepiece_source, SPM_REVISION, "SentencePiece")
        require_pinned_source(libjpeg_source, JPEG_REVISION, "libjpeg-turbo")
        provenance = json.loads(record.read_text())
        provenance.update(
            python_source_files=python_sources,
            native_source_files=native_sources,
            upstream_sources={"sentencepiece": SPM_REVISION, "libjpeg_turbo": JPEG_REVISION},
            input_verification="Cargo snapshot; Python/native hashes and upstream clean/pins checked before and after build",
        )
        write_json(record, provenance)
        thor_helper = None
        if precision == "thor_fp8":
            from dexinf.models.pi05.building.thor_runtime import build as build_thor_helper

            thor_helper = build_thor_helper(work / "thor-runtime", cxx=cxx, nvcc=nvcc)
        result = assemble(
            candidate,
            model,
            tokenizer,
            jpeg,
            workspace / "target/release/dexinf",
            out,
            rust_build_record=record,
            vision_trt_plan=vision_trt_plan,
            prefix_trt_plan=prefix_trt_plan,
            sampling_mode=sampling_mode,
            sampling_steps=sampling_steps,
            thor_vision_helper=thor_helper,
        )
    return {
        **converted,
        **result,
        "bundle": str(out),
        "runtime": "pi05-rust-libtorch",
        "candidate_content_sha256": converted["content_sha256"],
        "content_sha256": result["manifest_sha256"],
        "validated_quality": False,
        "prefix_tokens": prefix_tokens,
    }


def main() -> None:
    def terminate(_signum, _frame):
        raise KeyboardInterrupt("Rust build terminated; cleaning temporary outputs")

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "raw",
        "openpi",
        "out",
        "runtime-source",
        "sentencepiece-source",
        "libjpeg-source",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-source-map-digest", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--builder-image")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--prefix-tokens", type=int, choices=(968, 712, 544), default=968)
    parser.add_argument("--cuda-target", choices=tuple(CUDA_TARGETS), default="sm_89")
    parser.add_argument("--precision", choices=("bf16", "thor_fp8"), default="bf16")
    parser.add_argument("--flashrt-root", type=Path)
    parser.add_argument("--calibration-images", type=Path)
    parser.add_argument("--vision-trt-plan", type=Path)
    parser.add_argument("--prefix-trt-plan", type=Path)
    parser.add_argument(
        "--sampling-mode",
        choices=("legacy_euler_t10", "raw_euler_n1", "raw_euler_steps", "snapflow1"),
        default="legacy_euler_t10",
    )
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--student-checkpoint", type=Path)
    args = vars(parser.parse_args())
    expected = args.pop("expected_source_map_digest")
    if canonical_digest(source_hashes()) != expected:
        parser.error("PI0.5 build interpreter loaded different dexinf source")
    print(json.dumps(build(**args), sort_keys=True))


if __name__ == "__main__":
    main()
