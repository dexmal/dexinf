"""Offline build and training tools; deployment uses the native dexinf binary."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

from dexinf import __version__
from dexinf.artifacts import ArtifactError, read_json, write_json
from dexinf.models import definitions, export_model, load_recipe, resolve_model


def _source(parser, *, required=True):
    parser.add_argument(
        "--model",
        required=required,
        help="Registered model ID or hf:// URI, raw checkpoint, or model package",
    )
    parser.add_argument(
        "--revision", help="Immutable HF revision; registered revision is the default"
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python -m dexinf", description="Dexmal VLA offline build and distillation tools"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    listing = commands.add_parser(
        "models", help="List registered models and input/output contracts"
    )
    listing.set_defaults(command="models")
    listing.add_argument(
        "--capabilities",
        action="store_true",
        help="Show implemented operations by model, recipe, target and artifact kind",
    )
    inspect = commands.add_parser("inspect", help="Resolve a model and verify its content identity")
    _source(inspect)
    inspect.description = "Inspect a model source or verify an execution bundle inventory"
    inspect.add_argument("--out", help="Also write the resolved identity to a JSON file")
    export = commands.add_parser("export", help="Export a portable model or a selected student")
    choice = export.add_mutually_exclusive_group(required=True)
    choice.add_argument("--model")
    choice.add_argument("--selection")
    export.add_argument("--revision")
    export.add_argument(
        "--variant", help="Require this existing model variant; export cannot change it"
    )
    export.add_argument("--out", required=True)
    for name in ("optimize", "build"):
        command = commands.add_parser(
            name, help="Build native components; report outstanding runtime/validation requirements"
        )
        _source(command)
        command.add_argument(
            "--plan", required=True, help="Model-scoped precision recipe or its legacy alias"
        )
        command.add_argument("--target", help="Deployment target, defaults to RTX 4090 for DM1")
        command.add_argument("--out", required=True)
        command.add_argument(
            "--runtime-source",
            help="dexinf native source checkout; autodetected for editable installs",
        )
        command.add_argument("--build-python", default=sys.executable)
        command.add_argument(
            "--build-device",
            help="Build device ordinal, separate from --target; supported adapters only",
        )
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the build plan without executing GPU tools",
        )
        from dexinf.models.registry import adapters

        for adapter in adapters():
            if "register_build_arguments" in adapter.handlers:
                adapter.call("register_build_arguments", command)
    distill = commands.add_parser(
        "distill", help="Train DM05 SnapFlow from prepared, versioned batches"
    )
    _source(distill)
    distill.add_argument("--recipe", required=True)
    distill.add_argument("--data", required=True)
    distill.add_argument("--run-dir", required=True)
    distill.add_argument("--device", default="cuda")
    distill.add_argument("--init-from", help="Weights-only warm start, not optimizer resume")
    prepare = commands.add_parser(
        "prepare-data", help="Bind raw OpenDM demonstrations for lazy SnapFlow training"
    )
    _source(prepare)
    prepare.add_argument(
        "--jsonl-dir", required=True, help="Dataset root containing index_cache.json"
    )
    prepare.add_argument(
        "--image-dir", required=True, help="Root for image/video paths in the dataset"
    )
    prepare.add_argument("--opendm-source", required=True)
    prepare.add_argument("--batch-size", type=int, default=8)
    prepare.add_argument("--world-size", type=int, default=1)
    prepare.add_argument(
        "--sampling",
        choices=["frame-replacement", "task-setting-episode-replacement"],
        help="Opt in to raw v2 replacement sampling; the balanced mode requires nested RoboTwin2 data",
    )
    prepare.add_argument(
        "--sampling-seed", type=int, help="Independent data seed; required with --sampling"
    )
    prepare.add_argument(
        "--out", required=True, help="Output data manifest; images are decoded during training"
    )
    select = commands.add_parser(
        "select", help="Select a student using bound selection and confirmation records"
    )
    select.add_argument("--run-dir", required=True)
    select.add_argument("--quality-baseline", required=True)
    select.add_argument("--protocol", required=True)
    scope = select.add_mutually_exclusive_group()
    scope.add_argument(
        "--through-step",
        type=int,
        help="Confirm every exported candidate through this step while training continues",
    )
    scope.add_argument(
        "--candidate-steps",
        nargs="+",
        type=int,
        help="Explicit increasing evaluated steps; disclose skipped exports, preserving full evaluations and independent confirmation",
    )
    select.add_argument(
        "--selection-records", nargs="+", help="Evaluation records for the candidate set"
    )
    select.add_argument(
        "--confirmation-record", help="Independent confirmation of the selected candidate"
    )
    select.add_argument(
        "--baseline-record", help="Original model evaluated on the same confirmation protocol"
    )
    select.add_argument("--out", required=True)
    validate = commands.add_parser(
        "validate", help="Check bundle integrity and import a complete evaluation record"
    )
    validate.add_argument("--bundle", required=True)
    validate.add_argument("--reference", required=True)
    validate.add_argument("--quality-baseline")
    validate.add_argument("--suite", choices=["libero-full", "robotwin2-full"], required=True)
    validate.add_argument(
        "--record",
        help="Completed evaluator record; evaluation is not implied by artifact integrity",
    )
    validate.add_argument("--candidate-run-json", help="Complete RoboTwin2 evaluator run export")
    validate.add_argument("--baseline-run-json", help="Same-cohort 10-step evaluator run export")
    validate.add_argument(
        "--out", help="Output quality record when converting two RoboTwin2 run exports"
    )
    return root


def _print(value):
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif dataclasses.is_dataclass(value):
        value = dataclasses.asdict(value)
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False))


def _run(args) -> int:
    if args.command == "models":
        if args.capabilities:
            from dexinf.models.registry import capabilities
            from dexinf.targets import TARGET_IDENTITIES

            _print(
                {
                    "targets": [item.to_dict() for item in TARGET_IDENTITIES.values()],
                    "models": capabilities(),
                }
            )
            return 0
        _print(
            [
                {
                    k: d[k]
                    for k in (
                        "model_id",
                        "family",
                        "hf_repo",
                        "revision",
                        "cameras",
                        "state_dim",
                        "action_dim",
                        "chunk_size",
                        "variant",
                        "camera_aliases",
                        "image_resolution",
                        "history_frames",
                        "history_hz",
                        "enable_cot",
                    )
                    if k in d
                }
                for d in definitions()
            ]
        )
        return 0
    if args.command == "export" and args.selection:
        if args.variant not in (None, "snapflow1") or args.revision:
            raise ValueError("Selected students use variant snapflow1 and their recorded revision")
        from dexinf.distill import export_selected

        _print({"model_package": str(export_selected(args.selection, args.out))})
        return 0
    if args.command == "select":
        if not all([args.selection_records, args.confirmation_record, args.baseline_record]):
            raise ValueError(
                "select needs --selection-records, --confirmation-record and --baseline-record from real evaluations; automatic Warp submission is not implemented"
            )
        source = resolve_model(args.quality_baseline)
        protocol = load_recipe(args.protocol)
        if protocol.get("model_id") != source.model_id:
            raise ValueError("Selection protocol belongs to another model")
        baseline = read_json(args.baseline_record)
        if baseline.get("model_sha256") != source.identity["model_sha256"]:
            raise ValueError("Baseline record must identify the resolved quality-baseline model")
        from dexinf.distill import select_checkpoint

        _print(
            select_checkpoint(
                args.run_dir,
                args.selection_records,
                args.confirmation_record,
                args.baseline_record,
                out=args.out,
                protocol=protocol,
                through_step=args.through_step,
                candidate_steps=args.candidate_steps,
            )
        )
        return 0
    if args.command == "validate":
        from dexinf.evaluation import build_robotwin2_quality_record, import_quality_record

        reference = resolve_model(args.reference)
        baseline = resolve_model(args.quality_baseline) if args.quality_baseline else None
        inputs = dict(reference=reference, baseline=baseline, suite=args.suite)
        if args.candidate_run_json or args.baseline_run_json:
            if (
                args.record
                or args.suite != "robotwin2-full"
                or not args.candidate_run_json
                or not args.baseline_run_json
                or not args.out
                or baseline is None
            ):
                raise ValueError(
                    "RoboTwin2 run export needs both run JSON files, --quality-baseline and --out, without --record"
                )
            record = build_robotwin2_quality_record(
                args.bundle,
                read_json(args.candidate_run_json),
                read_json(args.baseline_run_json),
                reference=reference,
                baseline=baseline,
            )
            bundle = Path(args.bundle).resolve()
            output = Path(args.out)
            resolved_output = output.resolve()
            if resolved_output != bundle / "validation/quality.json":
                if resolved_output in (
                    Path(args.candidate_run_json).resolve(),
                    Path(args.baseline_run_json).resolve(),
                ):
                    raise ValueError("--out must differ from both Warp run exports")
                if resolved_output.is_relative_to(bundle):
                    relative = resolved_output.relative_to(bundle).as_posix()
                    status = read_json(bundle / "validation/status.json")
                    if (
                        relative in {"manifest.json", "validation/status.json"}
                        or relative in read_json(bundle / "manifest.json")["files"]
                        or any(
                            isinstance(value, dict) and value.get("record") == relative
                            for value in status.values()
                        )
                    ):
                        raise ValueError(
                            "--out would overwrite a bundle asset or validation record"
                        )
                write_json(output, record)
            # Import this conversion even if another process uses the same export destination.
            # The importer owns the atomic update of validation/quality.json and its certificate.
            with tempfile.TemporaryDirectory() as temporary:
                converted = Path(temporary) / "quality.json"
                write_json(converted, record)
                result = import_quality_record(bundle, converted, **inputs)
        elif args.record:
            if args.out:
                raise ValueError("--out applies only when converting two RoboTwin2 run exports")
            result = import_quality_record(args.bundle, args.record, **inputs)
        else:
            raise ValueError(
                "Provide --record or two complete RoboTwin2 run exports; checking files alone does not validate success rate"
            )
        _print(result)
        return 0 if result["status"] == "passed" else 2
    if args.command in ("optimize", "build"):
        from dexinf.build.cli import run_build_command

        result, code = run_build_command(args, resolver=resolve_model)
        _print(result)
        return code
    if args.command == "inspect":
        from dexinf.artifacts import hash_file, load_bundle

        root = Path(args.model).expanduser()
        manifest = root / "manifest.json"
        if manifest.is_file() and read_json(manifest).get("kind") == "execution_bundle":
            if args.revision is not None:
                raise ArtifactError("--revision applies to HF sources")
            result = {
                **load_bundle(root, require_parity=False),
                "path": str(root.resolve()),
                "bundle_sha256": hash_file(manifest),
            }
        else:
            source = resolve_model(args.model, revision=args.revision)
            result = {
                "path": str(source.path),
                "definition": source.definition,
                "identity": source.identity,
                "effective_config": source.effective_config,
            }
        if args.out:
            write_json(args.out, result)
        _print(result)
        return 0
    source = resolve_model(args.model, revision=args.revision)
    if args.command == "export":
        variant = source.variant
        if args.variant and args.variant != variant:
            raise ValueError("export cannot change sampling; train and select a student first")
        _print({"model_package": str(export_model(source, args.out))})
    elif args.command == "prepare-data":
        from dexinf.models.registry import get_adapter

        get_adapter(source.definition["family"]).require("prepare-data", model_id=source.model_id)
        result = get_adapter(source.definition["family"]).call(
            "prepare_data",
            source,
            jsonl_dir=args.jsonl_dir,
            image_dir=args.image_dir,
            out=args.out,
            opendm_source=args.opendm_source,
            batch_size=args.batch_size,
            world_size=args.world_size,
            sampling=args.sampling,
            sampling_seed=args.sampling_seed,
        )
        _print({"data_manifest": str(result)})
    elif args.command == "distill":
        from dexinf.models.registry import get_adapter

        adapter = get_adapter(source.definition["family"])
        adapter.require("distill", model_id=source.model_id)
        from dexinf.distill import run_distillation

        recipe = load_recipe(args.recipe)
        if "validate_training_recipe" in adapter.handlers:
            adapter.call("validate_training_recipe", source, args.recipe, recipe)
        _print(
            run_distillation(
                source,
                recipe,
                args.data,
                args.run_dir,
                device=args.device,
                init_from=args.init_from,
            )
        )
    return 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        return _run(args)
    except (ArtifactError, ValueError, OSError, ImportError, RuntimeError) as error:
        print(f"dexinf: {error}", file=sys.stderr)
        return 2
