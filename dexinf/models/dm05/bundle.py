"""Assemble verified native components into an explicitly pending candidate."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from dexinf.targets import TARGETS

from dexinf.artifacts import (
    ArtifactError,
    contained_file,
    file_record,
    hash_file,
    load_bundle,
    read_json,
    utc8_now,
    validate_files,
    verify_thor_quantized_weights,
    write_json,
)

_METADATA = (
    "tensorrt",
    "cuda",
    "gpu_name",
    "compute_capability",
    "gpu_multiprocessors",
)
_PATH_FIELDS = {
    "weight_pack",
    "vision_engine",
    "diffusion_noise_bf16",
    "thor_fp8_weight_pack",
}
_CONFIG_FIELDS = _PATH_FIELDS | {
    "model_dir",
    "sampling_mode",
    "diffusion_steps",
    "image_keys",
    "output_action_dim",
    "chunk_size",
    "prefix_buckets",
    "max_prefix_len",
    "tokenizer_max_length",
    "add_state",
    "snapflow_velocity_clip",
    "inference_seed",
    "bind",
    "thorFP8",
}


def _relative(value):
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or PurePosixPath(value).is_absolute()
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ArtifactError(f"Unsafe bundle path: {value!r}")
    return value


def _identity(record):
    if (
        not isinstance(record, dict)
        or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))
        or type(record.get("size_bytes")) is not int
        or record["size_bytes"] <= 0
    ):
        raise ArtifactError("Missing or invalid nonempty artifact identity")
    return {"sha256": record["sha256"], "size_bytes": record["size_bytes"]}


def _add_file(root, relative, record, files):
    relative = _relative(relative)
    expected = _identity(record)
    actual = file_record(contained_file(root, relative))
    if actual != expected:
        raise ArtifactError(f"Component content mismatch: {relative}")
    if relative in files and files[relative] != actual:
        raise ArtifactError(f"Conflicting component identity: {relative}")
    files[relative] = actual
    return contained_file(root, relative)


def _toml_value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int and -(2**63) <= value < 2**63:
        return str(value)
    if type(value) is float and math.isfinite(value):
        return repr(value)
    if isinstance(value, list) and all(type(item) in (str, bool, int, float) for item in value):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise ArtifactError(f"Unsupported TOML value type: {type(value).__name__}")


def _toml(config):
    if not isinstance(config, dict) or set(config) - _CONFIG_FIELDS:
        raise ArtifactError("Unknown or unsupported native runtime configuration fields")
    return "".join(f"{key} = {_toml_value(value)}\n" for key, value in sorted(config.items()))


def _vision_verification(source, result, root, files):
    relative = "components/vision.engine.json"
    path = contained_file(root, relative)
    proof = read_json(path)
    vision = files["components/vision.engine"]
    if (
        proof.get("schema") != "dexinfer.vision.v1"
        or proof.get("source_model_sha256") != source.identity["model_sha256"]
        or proof.get("num_images") != len(source.definition["cameras"])
        or _identity(proof) != vision
    ):
        raise ArtifactError("Vision verification does not bind the actual source, views and engine")
    for key in _METADATA:
        value = result.target["actual_metadata"].get(key)
        if value is None or proof.get("build_metadata", {}).get(key) != value:
            raise ArtifactError(f"Vision verification target mismatch: {key}")
    files[relative] = file_record(path)
    return relative


def _student_verification(source, result, root, files):
    component = result.components.get("student_verification", {})
    if component.get("path") != "components/student-verification.json":
        raise ArtifactError("Student build requires its actual loader verification component")
    path = _add_file(root, component["path"], component, files)
    proof = read_json(path)
    source_files = source.identity.get("files")
    if not isinstance(source_files, dict) or "model.safetensors" not in source_files:
        raise ArtifactError("Student source identity must include model.safetensors")
    _identity(source_files["model.safetensors"])
    expected = {
        "verification": "loaded_student_target_time_weights",
        "model_sha256": source.identity["model_sha256"],
        "source_model_sha256": source.identity["files"]["model.safetensors"]["sha256"],
        "checkpoint_manifest_sha256": hash_file(contained_file(source.path, "manifest.json")),
        "sampling": {"method": "snapflow1", "steps": 1},
        "chunk_size": source.definition["chunk_size"],
        "precision_policy": "bf16_mixed",
    }
    if (
        component.get("verification") != proof
        or any(
            proof.get(key) != value or type(proof.get(key)) is not type(value)
            for key, value in expected.items()
        )
        or type(proof["sampling"]["steps"]) is not int
    ):
        raise ArtifactError(
            "Student loader proof differs from its source/package/execution identity"
        )
    target_time = proof.get("target_time")
    expected_keys = {
        f"model.target_time_mlp.{projection}.{name}"
        for projection in ("in_proj", "out_proj")
        for name in ("weight", "bias")
    }
    if not isinstance(target_time, dict) or set(target_time) != expected_keys:
        raise ArtifactError("Student loader proof must cover all four target-time parameters")
    for name, record in target_time.items():
        shape = [1024, 1024] if name.endswith(".weight") else [1024]
        if (
            not isinstance(record, dict)
            or record.get("shape") != shape
            or record.get("dtype") != "torch.bfloat16"
            or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))
        ):
            raise ArtifactError(f"Student target-time identity is incomplete: {name}")
    return component["path"], proof


def _student_metadata(source, native, stage, files, model_dir, config):
    """Bind the unchanged public model package and the actual packed student."""
    role = native.get("checkpoint_manifest")
    if role != model_dir + "/manifest.json" or role not in files:
        raise ArtifactError("Public student requires an inventoried checkpoint_manifest role")
    original = contained_file(source.path, "manifest.json")
    if file_record(original) != files[role]:
        raise ArtifactError("Native student manifest differs from the original package bytes")
    package = read_json(original)
    if (
        type(package.get("schema_version")) is not int
        or package["schema_version"] != 1
        or package.get("kind") != "model_package"
        or package.get("variant") != "snapflow1"
        or package.get("model_id") != source.definition["model_id"]
        or package.get("parent_model_id") != source.definition["model_id"]
        or package.get("definition") != source.definition
        or package.get("effective_config") != source.effective_config
        or package.get("files") != source.identity["files"]
    ):
        raise ArtifactError("Student package differs from the resolved source identity")
    required = {
        "model.safetensors",
        "config.json",
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    }
    inventory = package["files"]
    if not isinstance(inventory, dict) or not required.issubset(inventory):
        raise ArtifactError("Student package inventory is missing weights or observation metadata")
    teacher = package.get("source", {})
    if not isinstance(teacher, dict) or not re.fullmatch(
        r"[0-9a-f]{64}", str(teacher.get("model_sha256", ""))
    ):
        raise ArtifactError("Student package is missing its original teacher identity")
    teacher_files = teacher.get("files")
    if not isinstance(teacher_files, dict):
        raise ArtifactError("Student package is missing its teacher file inventory")
    for name in required:
        teacher_record = _identity(teacher_files.get(name))
        if name not in {"model.safetensors", "config.json"} and teacher_record != inventory[name]:
            raise ArtifactError(f"Student teacher observation metadata differs at {name}")
    for name, record in inventory.items():
        if "/" in _relative(name):
            raise ArtifactError("Native student package files must use plain filenames")
        expected = _identity(record)
        if name == "model.safetensors":
            # The packer hashed its actual mmap and bound that source digest.
            # Runtime deployment does not copy another full safetensors file.
            contained_file(source.path, name)
            continue
        if (
            files.get(model_dir + "/" + name) != expected
            or file_record(contained_file(source.path, name)) != expected
        ):
            raise ArtifactError(f"Student metadata differs from original package bytes: {name}")
    raw_config = read_json(contained_file(source.path, "config.json"))
    if (
        raw_config.get("sampling_mode") != "snapflow1"
        or type(raw_config.get("snapflow_schema_version")) is not int
        or raw_config["snapflow_schema_version"] != 2
        or raw_config.get("snapflow_target_time_embedding") is not True
        or raw_config.get("chunk_size") != source.definition["chunk_size"]
    ):
        raise ArtifactError(
            "Student config does not declare its target-time-aware execution contract"
        )
    distillation = package.get("distillation")
    if (
        not isinstance(distillation, dict)
        or not isinstance(distillation.get("recipe"), dict)
        or distillation.get("method") != "snapflow"
        or type(distillation.get("step")) is not int
        or distillation["step"] < 1
    ):
        raise ArtifactError("Student package is missing trained distillation provenance")
    recipe = distillation["recipe"]
    if (
        type(raw_config.get("snapflow_target_time_init_seed")) is not int
        or raw_config["snapflow_target_time_init_seed"] < 0
        or recipe.get("velocity_clip") != raw_config.get("snapflow_velocity_clip")
        or raw_config.get("snapflow_velocity_clip") != config.get("snapflow_velocity_clip", 20.0)
        or recipe.get("target_time_init_seed") != raw_config.get("snapflow_target_time_init_seed")
    ):
        raise ArtifactError("Student runtime and original recipe conditioning differ")
    sidecar_name = str(PurePosixPath(config["weight_pack"]).with_suffix(".json"))
    if sidecar_name not in files:
        raise ArtifactError("Student packed weights require their inventoried source sidecar")
    sidecar = read_json(stage / sidecar_name)
    expected = {
        "format": "dm05-fastinfer-runtime-weights",
        "version": 1,
        "sampling_mode": "snapflow1",
        "source_model_sha256": inventory["model.safetensors"]["sha256"],
        "source_config_sha256": inventory["config.json"]["sha256"],
        "source_checkpoint_manifest_sha256": files[role]["sha256"],
        "pack_sha256": files[config["weight_pack"]]["sha256"],
        "pack_bytes": files[config["weight_pack"]]["size_bytes"],
    }
    if any(
        sidecar.get(key) != value or type(sidecar.get(key)) is not type(value)
        for key, value in expected.items()
    ):
        raise ArtifactError(
            "Student pack sidecar is not bound to the exact source, config, manifest and pack bytes"
        )
    if sidecar.get("prefix_mlp_backend") != "bf16":
        raise ArtifactError("Student pack sidecar uses another Prefix backend")
    return role


def assemble_candidate_bundle(source, result) -> Path:
    """Publish a candidate in ``result.output_dir`` without granting parity.

    Build logs/workspaces stay outside the deployment inventory. No compiler,
    evaluator, model loader or GPU operation is run by this function.
    """
    root = Path(result.output_dir).expanduser().absolute()
    if root.is_symlink() or not root.is_dir():
        raise ArtifactError("Build output must be an existing regular directory")
    native = result.components.get("native", {})
    if (
        result.status != "candidate"
        or result.requirements
        or native.get("status") != "candidate"
        or not native.get("artifacts")
    ):
        raise ArtifactError("Complete candidate native artifacts are required")
    if result.source_identity != source.identity:
        raise ArtifactError("BuildResult source identity differs from the resolved model")
    from .source import _validate_definition

    sampling = source.definition.get("sampling")
    student = sampling == {"method": "snapflow1", "steps": 1}
    _validate_definition(source.definition, "snapflow1" if student else "base")
    if (
        result.plan not in {"bf16_mixed", "thor_fp8"}
        or result.target.get("name") not in {"nvidia/rtx4090d", "nvidia/thor"}
        or source.definition.get("model_id") not in {"dm05-libero", "dm05-robotwin2"}
        or (not student and sampling != {"method": "legacy_euler", "steps": 10})
        or type(sampling.get("steps")) is not int
    ):
        raise ArtifactError(
            "Native candidate requires a supported base or SnapFlow DM05 profile on RTX4090D or Thor"
        )
    thor = result.target["name"] == "nvidia/thor"
    quantized = result.plan == "thor_fp8"
    if quantized and not thor:
        raise ArtifactError("thor_fp8 requires nvidia/thor")
    if native.get("plan") != result.plan or native.get("target") != result.target:
        raise ArtifactError("Native build plan/target differs from the component build")
    actual = result.target.get("actual_metadata", {})
    expected = result.target.get("expected_metadata", {})
    if not actual or any(actual.get(key) != value for key, value in expected.items()):
        raise ArtifactError("Build target actual metadata differs from requested target")
    if any(actual.get(key) != value for key, value in TARGETS[result.target["name"]].items()):
        raise ArtifactError("Actual GPU metadata differs from the supported native target")
    if any(not isinstance(actual.get(key), str) or not actual[key] for key in ("tensorrt", "cuda")):
        raise ArtifactError("Actual TensorRT and CUDA versions must be recorded")
    config = copy.deepcopy(native.get("runtime_config"))
    toml = _toml(config)  # Validate serialization before copying any artifacts.
    if config.get("thorFP8", False) is not quantized:
        raise ArtifactError("Native thorFP8 mode differs from the build plan")
    if not quantized and ("thor_fp8_weight_pack" in config or "weights_verification" in native):
        raise ArtifactError("BF16 plans must not consume Thor quantized weights")
    if any(key.startswith("prefix_mlp_") for key in config):
        raise ArtifactError(
            "Native configuration must not contain removed Prefix MLP backend options"
        )
    if not {"model_dir", "weight_pack", "vision_engine"}.issubset(config):
        raise ArtifactError("Missing required runtime dependency roles")
    for key, value in {
        "image_keys": source.definition["cameras"],
        "output_action_dim": source.definition["action_dim"],
        "add_state": source.definition["add_state"],
        "sampling_mode": "snapflow1" if student else "legacy_euler",
        "diffusion_steps": 1 if student else 10,
    }.items():
        if config.get(key) != value or type(config.get(key)) is not type(value):
            raise ArtifactError(f"Native configuration changes effective {key}")
    if (
        type(config.get("chunk_size", 10)) is not int
        or config.get("chunk_size", 10) != source.definition["chunk_size"]
    ):
        raise ArtifactError("Native configuration changes effective chunk_size")
    with os.fdopen(
        os.open(
            root / ".bundle-assembly.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
            0o600,
        ),
        "w",
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("manifest.json", "runtime", "validation"):
            if (root / name).exists() or (root / name).is_symlink():
                raise ArtifactError(f"Refusing to overwrite bundle {name}")
        stage = Path(tempfile.mkdtemp(prefix=".bundle-stage-", dir=root))
        published = []
        try:
            files = {}
            vision = result.components.get("vision", {})
            if (
                vision.get("path") != "components/vision.engine"
                or config.get("vision_engine") != vision["path"]
            ):
                raise ArtifactError("Runtime vision engine differs from the built component")
            _add_file(root, vision["path"], vision, files)
            proofs = {}
            student_proof = None
            if student:
                proofs["student_verification"], student_proof = _student_verification(
                    source, result, root, files
                )
            proofs["vision_verification"] = _vision_verification(source, result, root, files)
            for relative, record in native["artifacts"].items():
                relative = _relative(relative)
                if (
                    not relative.startswith("runtime/")
                    or (relative.startswith("runtime/bin/") and relative != "runtime/bin/dexinf")
                    or relative == "runtime/dm05.toml"
                    or PurePosixPath(relative).suffix in {".safetensors", ".log"}
                    or any(
                        part.startswith(".") or part in {"build-logs", "build-work"}
                        for part in PurePosixPath(relative).parts
                    )
                ):
                    raise ArtifactError("Native artifact key must identify a runtime dependency")
                original = contained_file(root, "components/native/" + relative)
                if record.get("path") != str(original):
                    raise ArtifactError(
                        f"Native artifact source path escaped its component: {relative}"
                    )
                expected_record = _identity(record)
                if file_record(original) != expected_record:
                    raise ArtifactError(f"Native artifact content mismatch: {relative}")
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, destination)
                if file_record(destination) != expected_record:
                    raise ArtifactError(f"Native artifact changed during copy: {relative}")
                files[relative] = expected_record
            for role in ("runtime/bin/dexinf",):
                if role not in files or not os.access(stage / role, os.X_OK):
                    raise ArtifactError(f"Missing executable native role: {role}")
            model_dir = _relative(config.get("model_dir"))
            for filename in ("config.json", "norm_stats.json", "tokenizer.json"):
                relative = model_dir + "/" + filename
                if relative not in files:
                    raise ArtifactError(f"Missing runtime model asset: {relative}")
            if student:
                proofs["checkpoint_manifest"] = _student_metadata(
                    source, native, stage, files, model_dir, config
                )
            elif native.get("checkpoint_manifest") is not None:
                raise ArtifactError("Base model must not advertise a student checkpoint manifest")
            elif quantized:
                from dexinf.models import _effective

                original_config = read_json(stage / model_dir / "config.json")
                if (
                    files[model_dir + "/config.json"] != source.identity["files"]["config.json"]
                    or _effective(original_config, source.definition) != source.effective_config
                    or original_config.get("chunk_size") != config["chunk_size"]
                ):
                    raise ArtifactError(
                        "Thor quantized config differs from its source/effective contract"
                    )
            elif read_json(stage / model_dir / "config.json") != source.effective_config:
                raise ArtifactError("Native model config differs from the effective source")
            for filename in ("norm_stats.json", "tokenizer.json"):
                if files[model_dir + "/" + filename] != source.identity["files"][filename]:
                    raise ArtifactError(f"Native model metadata differs from source: {filename}")
            for key in _PATH_FIELDS & set(config):
                if _relative(config[key]) not in files:
                    raise ArtifactError(f"Runtime dependency is not inventoried: {key}")
            if quantized:
                proof = _relative(native.get("weights_verification"))
                pack = _relative(config.get("thor_fp8_weight_pack"))
                if proof not in files or pack not in files:
                    raise ArtifactError("Thor quantized weights and proof must be inventoried")
                verify_thor_quantized_weights(
                    stage / pack,
                    stage / proof,
                    source_sha256=source.identity["files"]["model.safetensors"]["sha256"],
                    config_path=stage / model_dir / "config.json",
                    suffix_length=config["chunk_size"],
                )
                proofs["weights_verification"] = proof
            pack_sidecar = str(PurePosixPath(config["weight_pack"]).with_suffix(".json"))
            if pack_sidecar not in files:
                raise ArtifactError("Packed weights require their inventoried source sidecar")
            if (
                read_json(stage / pack_sidecar).get("source_model_sha256")
                != source.identity["files"]["model.safetensors"]["sha256"]
            ):
                raise ArtifactError("Packed weights sidecar identifies a different source model")
            (stage / "runtime/dm05.toml").write_text(toml, encoding="utf-8")
            files["runtime/dm05.toml"] = file_record(stage / "runtime/dm05.toml")
            manifest = {
                "schema_version": 2,
                "kind": "execution_bundle",
                "status": "candidate",
                "model_id": source.definition["model_id"],
                "family": source.definition["family"],
                "variant": "snapflow1" if student else "base",
                "definition": source.definition,
                "effective_config": source.effective_config,
                "source": source.identity,
                "plan": result.plan,
                "target": result.target,
                "created_at_utc8": utc8_now(),
                "runtime": {
                    "executable": "runtime/bin/dexinf",
                    "dm05": {"config": "runtime/dm05.toml", **proofs},
                },
                "files": files,
            }
            write_json(stage / "manifest.json", manifest)
            write_json(
                stage / "validation/status.json",
                {
                    "schema_version": 1,
                    "bundle_sha256": hash_file(stage / "manifest.json"),
                    "created_at_utc8": utc8_now(),
                    "status": "pending",
                    "fixed_input": {"status": "pending"},
                    "closed_loop": {"status": "pending"},
                },
            )
            # Revalidate untouched components immediately before publication.
            validate_files(
                root,
                {key: value for key, value in files.items() if key.startswith("components/")},
            )
            for name in ("runtime", "validation"):
                (stage / name).rename(root / name)
                published.append(root / name)
            os.link(
                stage / "manifest.json", root / "manifest.json"
            )  # Atomic no-overwrite publication.
            published.append(root / "manifest.json")
            load_bundle(root, require_parity=False)
        except BaseException:
            for path in reversed(published):
                shutil.rmtree(path) if path.is_dir() else path.unlink()
            raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    return root
