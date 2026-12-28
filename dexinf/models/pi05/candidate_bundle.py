"""Assemble and verify PI0.5 candidate assets before parity validation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from dexinf.artifacts import (
    ArtifactError,
    canonical_digest,
    contained_file,
    file_record,
    hash_file as sha256,
    read_json,
    utc8_now,
    validate_files,
)
from dexinf.models.pi05.native_contract import NATIVE_FILES


MODEL_FILES = (
    "weights.safetensors",
    "config.json",
    "norm_stats.json",
    "paligemma_tokenizer.model",
    "manifest.json",
)
NATIVE_BUILD_MANIFEST = "build-manifest.json"
PROJECTION_LIBRARIES = frozenset(
    f"libpi05-{family}-{stage}.so"
    for family in ("prefix", "expert")
    for stage in ("qkv", "attention-output", "mlp")
)
EVIDENCE_FILES = ("conversion.json", "vision-fixture.npz", "vision-independent.json")


def _components(
    model: Path,
    vision: Path,
    report: Path,
    native: Path,
    evidence: Path | None = None,
    *,
    vision_engine: Path | None = None,
    quantization: Path | None = None,
) -> dict[str, Path]:
    components = {
        **{f"model/{name}": model / name for name in MODEL_FILES},
        "vision/pi05-vision.ts": vision,
        "vision/report.json": report,
        **{f"native/{name}": native / name for name in NATIVE_FILES},
    }
    provenance = native / NATIVE_BUILD_MANIFEST
    if provenance.is_file():
        components[f"native/{NATIVE_BUILD_MANIFEST}"] = provenance
    if evidence is not None:
        components.update({f"evidence/{name}": evidence / name for name in EVIDENCE_FILES})
        reuse = evidence / "vision-plan-source-reuse.json"
        if reuse.is_file():
            components["evidence/vision-plan-source-reuse.json"] = reuse
    # Inventory selection only; _verify_components validates the complete
    # provenance before these assets can be assembled or loaded.
    optional = thor_components(
        vision.parent,
        native,
        native_build=read_json(provenance) if provenance.is_file() else None,
        vision_engine=vision_engine,
        quantization=quantization,
    )
    vision_engine = optional["vision_engine"]
    quantization = optional["quantization"]
    if vision_engine is not None:
        components["vision/pi05-vision.engine"] = vision_engine
        components["vision/build.json"] = vision_engine.parent / "build.json"
    if quantization is not None:
        components["native/quantization.json"] = quantization
    return components


def thor_components(
    vision: Path,
    native: Path,
    *,
    native_build: dict | None,
    vision_engine: Path | None = None,
    quantization: Path | None = None,
) -> dict:
    """Resolve Thor assets for the selected native target, never for SM89."""
    explicit = {"vision_engine": vision_engine, "quantization": quantization}
    if (native_build or {}).get("target") != "sm_110":
        if any(path is not None for path in explicit.values()):
            raise ArtifactError("PI0.5 Thor assets require an sm_110 native build")
        return dict.fromkeys(explicit)
    paths = {
        "vision_engine": vision / "pi05-vision.engine",
        "quantization": native / "quantization.json",
    }
    return {
        name: explicit[name] if explicit[name] is not None else path if path.exists() else None
        for name, path in paths.items()
    }


def _verify_evidence(evidence: Path, source: dict, vision: Path, report: Path) -> None:
    conversion = read_json(evidence / "conversion.json")
    independent = read_json(evidence / "vision-independent.json")
    export = read_json(report)
    fixture = evidence / "vision-fixture.npz"
    reuse = export.get("plan_source_vision_reuse")
    evidence_effective = (
        source.get("frozen_prefix_proof", {}).get("base_effective_weight_sha256")
        if source.get("model_variant") == "snapflow1"
        else source["effective_weight_sha256"]
    )
    if reuse is not None:
        from dexinf.models.pi05.vision_artifact import verify_reuse_receipt

        verify_reuse_receipt(reuse, vision)
    if reuse is not None and (
        read_json(evidence / "vision-plan-source-reuse.json") != reuse
        or reuse.get("payload_identity_passed") is not True
        or reuse.get("adopted", {}).get("sha256") != sha256(vision)
        or reuse.get("fresh_eager_to_fresh_ts_bitwise_mismatches") != [0, 0, 0]
        or reuse.get("fresh_eager_to_adopted_ts_bitwise_mismatches") != [0, 0, 0]
        or reuse.get("quality_evidence_transferred") is not False
    ):
        raise ArtifactError("PI0.5 plan source vision reuse evidence differs")
    if (
        conversion.get("model_id") != "pi05-libero"
        or conversion.get("source_model_sha256") != source["source_model_sha256"]
        or conversion.get("inference_weight_identity", {}).get("effective_weight_sha256")
        != evidence_effective
        or independent.get("scope") != "pi05-openpi-free-torchscript-vision-fixed-input-diagnostic"
        or independent.get("artifact_sha256") != sha256(vision)
        or independent.get("fixture_sha256") != sha256(fixture)
        or export.get("fixture_sha256") != sha256(fixture)
        or independent.get("bitwise_mismatches") != [0, 0, 0]
        or independent.get("exact") is not True
        or independent.get("openpi_imported") is not False
        or independent.get("transformers_imported") is not False
    ):
        raise ArtifactError("PI0.5 independent build evidence differs")


def _verify_native_build_manifest(native: Path) -> dict | None:
    path = native / NATIVE_BUILD_MANIFEST
    if not path.exists():
        if path.is_symlink():
            raise ArtifactError("PI0.5 native build provenance link is broken")
        return None
    report = read_json(path)
    return verify_native_build_record(
        report, {name: file_record(native / name) for name in NATIVE_FILES}
    )


def verify_native_build_record(report, library_records):
    """Validate the same stage contract in candidate and execution inventories."""
    libraries = report.get("libraries")
    target = report.get("target")
    precision = report.get("precision", "bf16")
    if (
        report.get("schema_version") != 1
        or target not in ("sm_89", "sm_90", "sm_110")
        or report.get("scope") != f"pi05-native-{target.replace('_', '')}-build-provenance"
        or precision not in ("bf16", "fp8", "thor_fp8")
        or (precision in ("fp8", "thor_fp8") and target != "sm_110")
        or (target == "sm_110" and report.get("prefix_tokens", 968) not in (968, 522))
        or not isinstance(libraries, dict)
        or set(libraries) != set(NATIVE_FILES)
    ):
        raise ArtifactError("PI0.5 native build provenance contract differs")
    target_contract = report.get("target_contract")
    from dexinf.models.pi05.native_contract import validate_target_contract

    try:
        if target == "sm_90" or target_contract is not None:
            validate_target_contract(target, target_contract)
    except ValueError as error:
        raise ArtifactError("PI0.5 native target provenance differs") from error
    geometry = report.get("geometry")
    if target == "sm_90" and geometry is None:
        raise ArtifactError("PI0.5 SM90 native geometry provenance is required")
    if "prefix_tokens" in report and report["prefix_tokens"] != (
        geometry.get("prefix_tokens", 968) if isinstance(geometry, dict) else 968
    ):
        raise ArtifactError("PI0.5 native geometry provenance differs")
    if geometry is not None:
        from dexinf.models.pi05.native_contract import GEOMETRY_SOURCES, STAGES

        allowed_prefixes = (968, 712, 544, 522)
        if (
            not isinstance(geometry, dict)
            or geometry.get("prefix_tokens") not in allowed_prefixes
            or geometry.get("compiler_definition")
            != f"PI05_PREFIX_TOKENS={geometry['prefix_tokens']}"
            or geometry.get("header") != "prefix_geometry.h"
            or not isinstance(geometry.get("header_sha256"), str)
            or len(geometry["header_sha256"]) != 64
            or geometry.get("dependent_sources") != sorted(GEOMETRY_SOURCES)
        ):
            raise ArtifactError("PI0.5 native geometry provenance differs")
    for name in NATIVE_FILES:
        record = libraries[name]
        actual = library_records.get(name)
        if not isinstance(actual, dict):
            raise ArtifactError(f"PI0.5 native library is not inventoried: {name}")
        if (
            not isinstance(record, dict)
            or record.get("sha256") != actual["sha256"]
            or record.get("size_bytes") != actual["size_bytes"]
            or not isinstance(record.get("source_sha256"), str)
            or len(record["source_sha256"]) != 64
            or not isinstance(record.get("required_symbol"), str)
            or not record["required_symbol"]
            or (
                "required_symbols" in record
                and (
                    not isinstance(record["required_symbols"], list)
                    or not record["required_symbols"]
                    or record["required_symbols"][0] != record["required_symbol"]
                    or len(set(record["required_symbols"])) != len(record["required_symbols"])
                    or any(
                        not isinstance(item, str) or not item for item in record["required_symbols"]
                    )
                )
            )
        ):
            raise ArtifactError(f"PI0.5 native build provenance differs: {name}")
        if geometry is not None:
            expected_source = next(source for library, source, *_ in STAGES if library == name)
            if record.get("source") != expected_source:
                raise ArtifactError(f"PI0.5 native geometry source differs: {name}")
            if "-D" + geometry["compiler_definition"] not in record.get("command", []):
                raise ArtifactError(f"PI0.5 native compiler geometry differs: {name}")
            if record.get("source") in GEOMETRY_SOURCES and record.get("geometry_dependencies") != {
                "prefix_tokens": geometry["prefix_tokens"],
                "prefix_geometry_header_sha256": geometry["header_sha256"],
            }:
                raise ArtifactError(f"PI0.5 native stage geometry differs: {name}")
        if target == "sm_90" and record.get("source", "").endswith(".cu"):
            command = record.get("command")
            if (
                not isinstance(command, list)
                or "-gencode=arch=compute_90,code=sm_90" not in command
            ):
                raise ArtifactError(f"PI0.5 SM90 compile target differs: {name}")
        if target == "sm_110":
            expected = precision if name in PROJECTION_LIBRARIES else "reference"
            sources = record.get("source_files")
            if (
                record.get("precision") != expected
                or not isinstance(sources, dict)
                or not sources
                or any(not isinstance(value, str) or len(value) != 64 for value in sources.values())
                or (
                    name in PROJECTION_LIBRARIES
                    and "pi05_native_precision" not in record.get("required_symbols", [])
                )
            ):
                raise ArtifactError(f"PI0.5 Thor precision provenance differs: {name}")
    return report


def _verify_components(
    model: Path,
    vision: Path,
    report: Path,
    native: Path,
    components: dict[str, Path],
    evidence: Path | None = None,
) -> dict:
    # Keep source-model and tensor-inventory checks at the same strength as
    # candidate server startup. Imported lazily to keep artifact API light.
    from dexinf.models.pi05.building.inference_weights import verify_candidate

    model_manifest = verify_candidate(model)
    vision_report = read_json(report)
    if (
        vision_report.get("scope") != "pi05-torchscript-vision-export-fixed-input-diagnostic"
        or vision_report.get("source_model_sha256") != model_manifest["source_model_sha256"]
        or vision_report.get("vision_sha256") != sha256(vision)
        or vision_report.get("bitwise_mismatches") != [0, 0, 0]
    ):
        raise ArtifactError("PI0.5 vision artifact and weight identity differ")
    for relative, path in components.items():
        if not path.is_file():
            raise ArtifactError(f"Missing PI0.5 candidate component: {relative}")
    build = _verify_native_build_manifest(native)
    engine = components.get("vision/pi05-vision.engine")
    calibration = components.get("native/quantization.json")
    if engine is not None:
        from dexinf.models.pi05.vision_tensorrt import verify_engine

        if not build or build["target"] != "sm_110":
            raise ArtifactError("Pi05 TensorRT requires a Thor native build")
        verify_engine(engine, vision)
    if calibration is not None:
        from dexinf.models.pi05.building.thor_calibrate import verify_calibration

        if engine is None or not build or build["precision"] != "thor_fp8":
            raise ArtifactError("Pi05 NVFP4 calibration requires Thor mixed precision and vision")
        prefix_tokens = build.get("geometry", {}).get("prefix_tokens", 968)
        verify_calibration(
            calibration,
            model_manifest["effective_weight_sha256"],
            sha256(engine),
            prefix_tokens=prefix_tokens,
        )
    if evidence is not None:
        _verify_evidence(evidence, model_manifest, vision, report)
    return model_manifest


def assemble_candidate_bundle(
    model: Path,
    vision: Path,
    report: Path,
    native: Path,
    out: Path,
    evidence: Path | None = None,
    **options,
) -> dict:
    """Copy dereferenced assets into one self-contained candidate directory."""
    out = Path(out)
    if out.exists():
        raise ArtifactError(f"PI0.5 bundle output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-candidate-", dir=out.parent) as name:
        return _assemble_staged_bundle(
            Path(name), out, model, vision, report, native, evidence, **options
        )


def _assemble_staged_bundle(
    root: Path,
    out: Path,
    model: Path,
    vision: Path,
    report: Path,
    native: Path,
    evidence: Path | None = None,
    **options,
) -> dict:
    model, vision, report, native = map(Path, (model, vision, report, native))
    evidence = Path(evidence) if evidence is not None else None
    components = _components(model, vision, report, native, evidence, **options)
    source = _verify_components(model, vision, report, native, components, evidence)
    for relative, path in components.items():
        destination = root / relative
        if path == destination:
            continue  # Raw-model extraction already wrote these staged files.
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    return _publish_staged_bundle(root, out, source, evidence is not None)


def _publish_staged_bundle(root: Path, out: Path, source: dict, has_evidence: bool) -> dict:
    evidence = root / "evidence" if has_evidence else None
    records = {
        relative: file_record(path)
        for relative, path in _components(
            root / "model",
            root / "vision/pi05-vision.ts",
            root / "vision/report.json",
            root / "native",
            evidence,
        ).items()
    }
    manifest = {
        "schema_version": 1,
        "format": "pi05-native-candidate-bundle",
        "runnable": True,
        "validated_quality": False,
        "model_id": "pi05-libero",
        "model_variant": source.get("model_variant", "base"),
        "source_model_sha256": source["source_model_sha256"],
        "effective_weight_sha256": source["effective_weight_sha256"],
        **(
            {
                "sampling": source["sampling"],
                "checkpoint_manifest": source["checkpoint_manifest"],
                "checkpoint_manifest_record": source["checkpoint_manifest_record"],
                "source_weights_record": source["source_weights_record"],
                "frozen_prefix_proof": source["frozen_prefix_proof"],
                "target_time": source["target_time"],
                "dtype_counts": source["dtype_counts"],
            }
            if source.get("model_variant") == "snapflow1"
            else {}
        ),
        "created_at_utc8": utc8_now(),
        "native_build_manifest_sha256": records.get(f"native/{NATIVE_BUILD_MANIFEST}", {}).get(
            "sha256"
        ),
        "files": records,
        "content_sha256": canonical_digest(records),
    }
    if source.get("model_variant") == "snapflow1":
        manifest["model_variant"] = "snapflow1"
        manifest["sampling"] = source["sampling"]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    verify_candidate_bundle(root)
    os.rename(root, out)
    return manifest


def verify_candidate_bundle(root: Path) -> dict:
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ArtifactError("PI0.5 candidate bundle must be a regular directory")
    manifest = read_json(contained_file(root, "manifest.json"))
    files = manifest.get("files", {})
    has_evidence = any(key.startswith("evidence/") for key in files)
    evidence = root / "evidence" if has_evidence else None
    components = _components(
        root / "model",
        root / "vision/pi05-vision.ts",
        root / "vision/report.json",
        root / "native",
        evidence,
    )
    expected = set(components)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("format") != "pi05-native-candidate-bundle"
        or manifest.get("runnable") is not True
        or manifest.get("validated_quality") is not False
        or manifest.get("model_id") != "pi05-libero"
        or manifest.get("model_variant", "base") not in {"base", "snapflow1"}
        or manifest.get("native_build_manifest_sha256")
        != manifest.get("files", {}).get(f"native/{NATIVE_BUILD_MANIFEST}", {}).get("sha256")
        or set(manifest.get("files", {})) != expected
        or manifest.get("content_sha256") != canonical_digest(manifest["files"])
    ):
        raise ArtifactError("PI0.5 candidate bundle contract differs")
    observed = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if observed != expected | {"manifest.json"}:
        raise ArtifactError("PI0.5 candidate bundle inventory changed")
    validate_files(root, manifest["files"])
    source = _verify_components(
        root / "model",
        root / "vision/pi05-vision.ts",
        root / "vision/report.json",
        root / "native",
        components,
        evidence,
    )
    if (
        manifest["source_model_sha256"] != source["source_model_sha256"]
        or manifest["effective_weight_sha256"] != source["effective_weight_sha256"]
        or manifest.get("model_variant", "base") != source.get("model_variant", "base")
        or (
            manifest.get("model_variant", "base") == "snapflow1"
            and any(
                manifest.get(key) != source.get(key)
                for key in (
                    "sampling",
                    "checkpoint_manifest",
                    "checkpoint_manifest_record",
                    "source_weights_record",
                    "frozen_prefix_proof",
                    "target_time",
                    "dtype_counts",
                )
            )
        )
    ):
        raise ArtifactError("PI0.5 bundled model identity differs")
    return manifest


def optimize_from_raw(
    raw: Path,
    converted: Path,
    openpi: Path,
    vision: Path,
    report: Path,
    native: Path,
    out: Path,
    evidence: Path | None = None,
    **options,
) -> dict:
    """Build a candidate from a pinned raw Orbax model and prebuilt GPU stages."""
    from dexinf.models.pi05.building.inference_weights import extract

    out = Path(out)
    if out.exists():
        raise ArtifactError(f"PI0.5 bundle output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pi05-optimize-", dir=out.parent) as name:
        root = Path(name)
        model = root / "model"
        extract(Path(raw), Path(converted), Path(openpi), model)
        return _assemble_staged_bundle(
            root, out, model, vision, report, native, evidence, **options
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Assemble an experimental PI0.5 candidate bundle")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Already verified inference-weight candidate")
    source.add_argument("--raw", type=Path, help="Pinned raw PI0.5 Orbax checkpoint")
    parser.add_argument("--converted", type=Path)
    parser.add_argument("--openpi-source", type=Path)
    parser.add_argument(
        "--expected-source-map-digest",
        help="Refuse a build interpreter loading different dexinf source",
    )
    for name in ("vision", "report", "native", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("vision-engine", "quantization"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.expected_source_map_digest is not None:
        from dexinf.models.pi05.source_identity import source_hashes

        if canonical_digest(source_hashes()) != args.expected_source_map_digest:
            parser.error("PI0.5 build interpreter loaded different dexinf source")
    if args.raw is not None:
        if args.converted is None or args.openpi_source is None:
            parser.error("--raw requires --converted and --openpi-source")
        result = optimize_from_raw(
            args.raw,
            args.converted,
            args.openpi_source,
            args.vision,
            args.report,
            args.native,
            args.out,
            vision_engine=args.vision_engine,
            quantization=args.quantization,
        )
    else:
        if args.converted is not None or args.openpi_source is not None:
            parser.error("--converted and --openpi-source require --raw")
        result = assemble_candidate_bundle(
            args.model,
            args.vision,
            args.report,
            args.native,
            args.out,
            vision_engine=args.vision_engine,
            quantization=args.quantization,
        )
    print(
        json.dumps(
            {
                "output": str(args.out),
                "content_sha256": result["content_sha256"],
                "source_model_sha256": result["source_model_sha256"],
                "effective_weight_sha256": result["effective_weight_sha256"],
                "validated_quality": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
