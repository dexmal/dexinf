"""Construct offline components; bundle publication belongs to the caller."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from dexinf.integrations.opendm.source import (
    OPENDM_REVISION,
    resolve_source,
    subprocess_environment,
)

from dexinf.targets import TARGETS, target_contract
from dexinf.build.contracts import BuildError, BuildResult

PLANS = ("bf16_mixed", "thor_fp8")
_BUCKETS = {
    "dm05-libero": [576, 704, 768, 896, 1024],
    "dm05-robotwin2": [896, 1024],
}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _file(path: str | Path, label: str) -> Path:
    value = Path(path).expanduser().absolute()
    if value.is_symlink() or not value.is_file() or value.stat().st_size == 0:
        raise ValueError(f"{label} must be a nonempty regular file: {value}")
    return value


def _file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            size += len(block)
            digest.update(block)
    return {"path": str(path), "size_bytes": size, "sha256": digest.hexdigest()}


def _model_contract(source) -> dict:
    definition = source.definition
    effective = source.effective_config
    if definition.get("family") != "dm05":
        raise ValueError("The OpenDM build adapter currently supports the DM05 family")
    path = Path(source.path).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Resolved model must be a checkpoint directory")
    if (
        not isinstance(source.identity.get("model_sha256"), str)
        or len(source.identity["model_sha256"]) != 64
    ):
        raise ValueError("Resolved model requires a content identity (model_sha256)")
    cameras = definition.get("cameras", [])
    if not isinstance(cameras, list) or not cameras or len(cameras) != len(set(cameras)):
        raise ValueError("Model cameras must be a nonempty ordered list of unique names")
    chunk = effective.get("chunk_size", definition.get("chunk_size"))
    sampling = effective.get("sampling", definition.get("sampling", {}))
    steps = effective.get("diffusion_steps", sampling.get("steps"))
    declared = definition.get("sampling", {})
    if declared.get("method") is not None:
        if sampling != declared or steps != declared.get("steps"):
            raise ValueError("Effective sampling/diffusion_steps differs from the model definition")
        if effective.get("sampling_mode", declared["method"]) != declared["method"]:
            raise ValueError("Effective sampling_mode differs from the model definition")
    for value, label in ((chunk, "chunk_size"), (steps, "diffusion_steps")):
        if type(value) is not int or value <= 0:
            raise ValueError(f"Resolved {label} must be a positive integer")
    buckets = definition.get("prefix_buckets", _BUCKETS.get(definition.get("model_id")))
    if (
        not isinstance(buckets, list)
        or not buckets
        or any(type(x) is not int or not 0 < x <= 1024 for x in buckets)
        or buckets != sorted(set(buckets))
    ):
        raise ValueError("Model requires sorted unique prefix_buckets in [1, 1024]")
    result = {
        "checkpoint": str(path),
        "num_images": len(cameras),
        "chunk_size": chunk,
        "diffusion_steps": steps,
        "buckets": list(buckets),
    }
    if sampling.get("method") == "snapflow1":
        if steps != 1:
            raise ValueError("SnapFlow student construction requires exactly 1 NFE")
        result.update(
            sampling_mode="snapflow1",
            model_sha256=source.identity["model_sha256"],
            source_model_sha256=source.identity.get("files", {})
            .get("model.safetensors", {})
            .get("sha256"),
        )
    return result


def _student_requirement(source) -> list[str]:
    if source.definition.get("sampling", {}).get("method") == "snapflow1":
        path = Path(source.path) / "manifest.json"
        if not path.is_file():
            return ["a target-time-aware SnapFlow model_package with its manifest"]
        manifest = json.loads(path.read_text())
        if (
            manifest.get("kind") != "model_package"
            or manifest.get("variant") != "snapflow1"
            or manifest.get("distillation", {}).get("recipe", {}).get("precision_policy")
            != "bf16_mixed"
        ):
            raise ValueError(
                "Student construction requires an exported BF16 SnapFlow model_package"
            )
    return []


def _student_verification_record(proof: dict, source, output: Path) -> dict:
    expected = {
        "verification": "loaded_student_target_time_weights",
        "model_sha256": source.identity["model_sha256"],
        "source_model_sha256": source.identity["files"]["model.safetensors"]["sha256"],
        "checkpoint_manifest_sha256": _file_record(Path(source.path) / "manifest.json")["sha256"],
        "sampling": {"method": "snapflow1", "steps": 1},
        "chunk_size": source.definition["chunk_size"],
        "precision_policy": "bf16_mixed",
    }
    names = {
        f"model.target_time_mlp.{projection}.{name}"
        for projection in ("in_proj", "out_proj")
        for name in ("weight", "bias")
    }
    if (
        not isinstance(proof, dict)
        or any(proof.get(key) != value for key, value in expected.items())
        or not isinstance(proof.get("target_time"), dict)
        or set(proof["target_time"]) != names
    ):
        raise BuildError(
            "Student worker did not verify the resolved source and all four target-time tensors"
        )
    for value in proof["target_time"].values():
        if (
            not isinstance(value, dict)
            or value.get("dtype") != "torch.bfloat16"
            or not isinstance(value.get("shape"), list)
            or not value["shape"]
            or any(type(x) is not int or x <= 0 for x in value["shape"])
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in value["sha256"])
        ):
            raise BuildError("Student worker returned an invalid target-time tensor proof")
    path = output / "components/student-verification.json"
    _write_json(path, proof)
    return {
        **_file_record(path),
        "path": path.relative_to(output).as_posix(),
        "verification": proof,
    }


class _Runner:
    def __init__(self, root: Path, python: str, work: Path, result: BuildResult):
        self.root, self.python, self.work, self.result = root, python, work, result

    def run(self, module: str, args: list[str], *, label: str) -> None:
        # Recheck before every heavy subprocess; never silently use an installed OpenDM.
        resolve_source(self.root)
        self.work.mkdir(parents=True, exist_ok=True)
        argv = [self.python, "-m", module, *map(str, args)]
        log = self.work / f"{len(self.result.commands):02d}-{label}.log"
        entry = {
            "argv": argv,
            "cwd": str(self.root),
            "log": str(log),
            "status": "running",
            "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        }
        self.result.commands.append(entry)
        try:
            with log.open("w") as handle:
                completed = subprocess.run(
                    argv,
                    cwd=self.root,
                    env=subprocess_environment(self.root),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        except OSError as exc:
            entry["status"] = "failed"
            raise BuildError(f"Could not launch {module}; see {log}: {exc}") from exc
        entry["returncode"] = completed.returncode
        entry["finished_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
        entry["status"] = "succeeded" if completed.returncode == 0 else "failed"
        if completed.returncode:
            raise BuildError(f"{module} exited {completed.returncode}; see {log}")

    def worker(self, operation: str, request: dict) -> dict:
        stem = f"{len(self.result.commands):02d}-{operation}"
        request_path, output = self.work / f"{stem}.request.json", self.work / f"{stem}.result.json"
        _write_json(request_path, request)
        self.run(
            "dexinf.integrations.opendm.worker",
            [
                operation,
                "--opendm-source",
                str(self.root),
                "--request",
                str(request_path),
                "--output",
                str(output),
            ],
            label=operation,
        )
        if not output.is_file():
            raise BuildError(f"Offline worker did not produce its required result: {output}")
        return json.loads(output.read_text())

    def component(
        self, operation: str, module: str, args: list[str], request: dict, *, label: str
    ) -> None:
        if request.get("sampling_mode") == "snapflow1":
            self.worker(operation, {**request, "argv": args})
        else:
            self.run(module, args, label=label)


def _import_vision(vision: Path, destination: Path, source, metadata: dict) -> dict:
    """A bare engine is not sufficient provenance for BF16-only reuse."""
    sidecar = vision.with_name(vision.name + ".json")
    payload = vision.read_bytes()
    record = {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}
    if sidecar.is_file():
        provenance = json.loads(sidecar.read_text())
        if (
            provenance.get("schema") != "dexinfer.vision.v1"
            or provenance.get("source_model_sha256") != source.identity["model_sha256"]
            or provenance.get("num_images") != len(source.definition["cameras"])
            or any(provenance.get(key) != value for key, value in record.items())
        ):
            raise ValueError(
                "Vision engine provenance, source model, image count or bytes mismatch"
            )
        for key in ("tensorrt", "cuda", "gpu_name", "compute_capability", "gpu_multiprocessors"):
            if provenance.get("build_metadata", {}).get(key) != metadata.get(key):
                raise ValueError(f"Vision engine build/runtime {key} mismatch; rebuild")
        proof = "dexinfer_vision_provenance"
    else:
        raise ValueError(
            "Vision reuse requires vision.engine.json provenance; omit vision_engine to build from source"
        )
    destination.write_bytes(payload)
    return {"path": str(destination), **record, "provenance": proof, "build_metadata": metadata}


def _build_model(
    source,
    *,
    plan,
    target,
    out,
    opendm_source=None,
    python_executable=None,
    vision_engine=None,
    dry_run=False,
    native_builder: Callable | None = None,
    workspace_gb=8.0,
    thor_quantized_weights=None,
) -> BuildResult:
    """Build/import real components; native execution and quality remain explicit gates."""
    if plan not in PLANS:
        raise ValueError(f"Unknown build plan {plan!r}; expected one of {PLANS}")
    if (
        not isinstance(workspace_gb, (int, float))
        or not math.isfinite(workspace_gb)
        or workspace_gb <= 0
    ):
        raise ValueError("workspace_gb must be finite and positive")
    model = _model_contract(source)
    target_record = target_contract(target)
    thor = target_record["name"] == "nvidia/thor"
    if plan == "thor_fp8" and not thor:
        raise ValueError("thor_fp8 requires --target nvidia/thor")
    if thor_quantized_weights is not None and plan != "thor_fp8":
        raise ValueError("thor_quantized_weights requires plan thor_fp8")
    quantized = (
        _file(thor_quantized_weights, "Thor quantized weights")
        if thor_quantized_weights is not None
        else None
    )
    output = Path(out).expanduser().absolute()
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError(f"Build output must be absent or empty: {output}")
    root = resolve_source(opendm_source)
    python = str(python_executable or sys.executable)
    vision = _file(vision_engine, "Vision engine") if vision_engine is not None else None
    result = BuildResult("planned", str(output), plan, target_record, source.identity)
    result.opendm_revision = OPENDM_REVISION
    result.pending = [
        "native_runtime_and_weight_pack",
        "native_engine_deserialization_and_fixed_input_parity",
        "closed_loop_quality",
        "target_latency_measurement",
    ]
    if root is None:
        result.requirements.append("opendm_source at the pinned revision (or DEXINF_OPENDM_SOURCE)")
    result.requirements.extend(_student_requirement(source))
    if plan == "thor_fp8" and quantized is None:
        result.requirements.append(
            "--thor-quantized-weights with its export_dm05_thor_fp8.py JSON sidecar"
        )
    components = output / "components"
    vision_output = components / "vision.engine"
    # Plans describe file-producing steps; graph/KV/context allocation is startup work.
    result.commands = [
        {"operation": "import_vision" if vision else "build_vision", "status": "planned"},
        {"operation": "build_native", "status": "planned"},
    ]
    if dry_run or result.requirements:
        return result
    result.commands.clear()
    components.mkdir(parents=True, exist_ok=True)
    runner = _Runner(root, python, output / "build-logs", result)
    request = {**model, "target_metadata": target_record["expected_metadata"]}
    try:
        metadata = runner.worker("probe", request)["build_metadata"]
        result.target["actual_metadata"] = metadata
        if model.get("sampling_mode") == "snapflow1":
            proof = runner.worker("verify-student", request)
            result.components["student_verification"] = _student_verification_record(
                proof, source, output
            )
        if vision:
            result.components["vision"] = _import_vision(vision, vision_output, source, metadata)
        else:
            runner.component(
                "build-vision",
                "opendm.infer.build_vision_trt",
                [
                    "--checkpoint",
                    model["checkpoint"],
                    "--onnx-path",
                    str(components / "vision.onnx"),
                    "--engine-path",
                    str(vision_output),
                    "--num-images",
                    str(model["num_images"]),
                    "--workspace-gb",
                    str(workspace_gb),
                    "--force-rebuild",
                ],
                request,
                label="vision",
            )
            result.components["vision"] = {
                **_file_record(_file(vision_output, "Built vision engine")),
                "provenance": "built_from_resolved_source",
                "build_metadata": metadata,
            }
        _write_json(
            vision_output.with_name("vision.engine.json"),
            {
                **result.components["vision"],
                "schema": "dexinfer.vision.v1",
                "source_model_sha256": source.identity["model_sha256"],
                "num_images": model["num_images"],
            },
        )
        result.components["vision"]["path"] = vision_output.relative_to(output).as_posix()
        request["vision_engine"] = str(vision_output)
        if native_builder is not None:
            native_options = {"thor_quantized_weights": quantized} if plan == "thor_fp8" else {}
            if thor:
                native_options["python_executable"] = python
            native = native_builder(
                source,
                plan=plan,
                target=result.target,
                out=components / "native",
                vision_engine=vision_output,
                **native_options,
            )
            if not isinstance(native, dict):
                raise BuildError("native_builder must return an artifact/pending record")
            result.components["native"] = native
            # Even a compiler exit of zero is not a parity/quality pass.
            if native.get("status") == "candidate" and native.get("artifacts"):
                result.pending.remove("native_runtime_and_weight_pack")
            result.pending.extend(
                item for item in native.get("pending", []) if item not in result.pending
            )
        result.status = "candidate"
    finally:
        _write_json(output / "build-record.json", result.to_dict())
    return result


def build_model(source, **kwargs):
    """Compatibility entry point; the public dispatcher owns model selection."""
    from dexinf.build import build_model as dispatch

    return dispatch(source, **kwargs)


def build_request(request, context):
    from dexinf.models.registry import get_adapter

    options = dict(request.options)
    runtime_source = options.pop("runtime_source", None)
    if runtime_source is not None:
        from dexinf.build.native import native_builder_from_source

        options["native_builder"] = native_builder_from_source(runtime_source)
    # BuildContext's ordinal is rejected by this adapter until its OpenDM
    # workers consistently accept and probe a selected device.
    target = {
        "name": request.target["name"],
        **{
            key: value
            for key, value in request.target["expected_metadata"].items()
            if key in {"cuda", "tensorrt"}
        },
    }
    result = _build_model(
        request.source,
        plan=get_adapter("dm05").recipe(request.recipe).alias,
        target=target,
        out=request.out,
        python_executable=context.python_executable,
        dry_run=context.dry_run,
        **options,
    )
    result.artifact_kind = "build_components"
    return result


def cli_options(args):
    from dexinf.build.native import native_builder_from_source

    return {"native_builder": native_builder_from_source(args.runtime_source)}


def finalize_build(request, context, result):
    """Assemble complete DM05 native components; other models own their outputs."""
    native = result.components.get("native", {})
    if context.dry_run or result.status != "candidate" or native.get("status") != "candidate":
        return result
    if result.artifact_kind != "build_components":
        raise BuildError("DM05 bundle assembly requires component-build output")
    from dexinf.models.registry import get_adapter
    from dexinf.artifacts import write_json

    adapter = get_adapter("dm05")
    capability = adapter.require(
        request.operation,
        recipe=adapter.recipe(request.recipe).id,
        target=request.target["name"],
        **adapter.call("build_selection", request),
    )
    if capability.artifact_kind != "execution_bundle" or capability.runtime_kind != "native":
        raise BuildError("DM05 request does not declare native execution bundle assembly")
    bundle = adapter.call("assemble_bundle", request.source, result)
    result.artifact_kind = capability.artifact_kind
    result.runtime_kind = capability.runtime_kind
    result.pending = [item for item in result.pending if item != "execution_bundle_assembly"]
    write_json(bundle / "build-record.json", result.to_dict())
    return {
        "bundle": str(bundle),
        "status": "candidate",
        "fixed_input_parity": "pending",
        "build": result.to_dict(),
    }
