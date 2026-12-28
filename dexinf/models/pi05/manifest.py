"""PI0.5 execution bundle and sampling semantics; no Torch dependency."""

from dexinf.artifacts import ArtifactError, contained_file, read_json
from dexinf.targets import validate_artifact_target

PLANS = {
    "bf16_device_kv_full_graph",
    "thor_fp8_device_kv_full_graph",
    "bf16_device_kv_full_graph_vision_fp16_trt",
    "bf16_device_kv_full_graph_prefix_fp8_trt",
    "bf16_device_kv_full_graph_vision_fp16_trt_prefix_fp8_trt",
}


def validate_bundle(path, manifest):
    if manifest.get("plan") not in PLANS:
        raise ArtifactError("Unsupported precision plan")
    if manifest.get("model_id") != "pi05-libero" or manifest.get("variant") not in {
        "base",
        "snapflow1",
    }:
        raise ArtifactError("Only PI0.5 LIBERO native execution is registered")
    runtime, files = manifest["runtime"], manifest["files"]
    pi05 = runtime.get("pi05")
    if not isinstance(pi05, dict):
        raise ArtifactError("Missing PI0.5 runtime contract")
    for role in ("weights", "vision", "tokenizer", "norm_stats", "native_library_manifest"):
        relative = pi05.get(role)
        if not isinstance(relative, str) or relative not in files:
            raise ArtifactError(f"PI0.5 {role} must belong to bundle inventory")
    validate_execution_target(path, manifest)
    from dexinf.models.pi05.thor_runtime import validate as validate_thor

    validate_thor(path, manifest)
    sampling = pi05.get("sampling")
    if sampling is not None:
        if not isinstance(sampling, dict) or set(sampling) != {
            "schema_version",
            "mode",
            "diffusion_steps",
            "current_time",
            "target_time",
            "velocity_clip",
            "internal_action_dim",
            "update",
        }:
            raise ArtifactError("PI0.5 sampling contract differs")
        common = (
            sampling.get("schema_version") == 1
            and sampling.get("current_time") == 1.0
            and sampling.get("internal_action_dim") == 32
        )
        valid = common and (
            (
                sampling.get("mode") == "legacy_euler_t10"
                and sampling.get("diffusion_steps") == 10
                and sampling.get("target_time") is None
                and sampling.get("velocity_clip") is None
                and sampling.get("update") == "fp32_separate_mul_add"
            )
            or (
                sampling.get("mode") == "raw_euler_n1"
                and sampling.get("diffusion_steps") == 1
                and sampling.get("target_time") is None
                and sampling.get("velocity_clip") is None
                and sampling.get("update") == "fp32_separate_mul_add"
            )
            or (
                sampling.get("mode") == "raw_euler_steps"
                and type(sampling.get("diffusion_steps")) is int
                and 1 <= sampling["diffusion_steps"] <= 10
                and sampling.get("target_time") is None
                and sampling.get("velocity_clip") is None
                and sampling.get("update") == "fp32_separate_mul_add"
            )
            or (
                sampling.get("mode") == "snapflow1"
                and sampling.get("diffusion_steps") == 1
                and sampling.get("target_time") == 0.0
                and sampling.get("velocity_clip") == 20.0
                and sampling.get("update") == "fp32_clamp_then_subtract"
            )
        )
        if not valid:
            raise ArtifactError("Unsupported PI0.5 sampling contract")
    mode = None if sampling is None else sampling["mode"]
    if (
        manifest["variant"] == "base"
        and mode not in {None, "legacy_euler_t10", "raw_euler_n1", "raw_euler_steps"}
    ) or (manifest["variant"] == "snapflow1" and mode != "snapflow1"):
        raise ArtifactError("PI0.5 variant/sampling contract differs")
    if manifest["variant"] == "snapflow1":
        for role in ("checkpoint_manifest", "student_verification"):
            relative = pi05.get(role)
            if not isinstance(relative, str) or relative not in files:
                raise ArtifactError(f"PI0.5 {role} must belong to bundle inventory")


def validate_execution_target(root, manifest):
    """Read historical Hopper bundles without enabling a public Hopper builder.

    Stage/model receipts must be inventoried and agree with the manifest. SM89
    receipts may omit the newer model target and product/compiler declarations.
    """
    target = manifest["target"]
    name = target["name"]
    from dexinf.models.registry import get_adapter

    get_adapter("pi05").require(
        "inspect-bundle",
        recipe="pi05/bf16_mixed",
        target=name,
        model_id=manifest["model_id"],
        variant=manifest["variant"],
    )
    identity = validate_artifact_target(target, require_compute_capability=True)
    capability = ".".join(map(str, identity.compute_capability))

    def receipt(relative):
        if relative not in manifest["files"]:
            raise ArtifactError(
                f"PI0.5 target provenance must belong to bundle inventory: {relative}"
            )
        record = read_json(contained_file(root, relative))
        if not isinstance(record, dict):
            raise ArtifactError(f"PI0.5 target provenance must be an object: {relative}")
        return record

    stage = receipt("provenance/stage-build.json")
    model = receipt("provenance/model-build.json")
    expected = identity.stage_contract()
    if (
        stage.get("target") != identity.cuda_arch
        or stage.get("scope")
        != f"pi05-native-{identity.cuda_arch.replace('_', '')}-build-provenance"
    ):
        raise ArtifactError("PI0.5 stage build and bundle CUDA target/scope differ")
    if model.get("target") is not None and model["target"] != identity.cuda_arch:
        raise ArtifactError("PI0.5 model build and bundle CUDA targets differ")
    definitions = {
        "PI05_CUDA_ARCH_MAJOR": str(identity.compute_capability[0]),
        "PI05_CUDA_ARCH_MINOR": str(identity.compute_capability[1]),
        "PI05_CUDA_PRODUCT": f'"{identity.runtime_name_fragment}"',
    }
    for label, record in (("stage", stage), ("model", model)):
        contract = record.get("target_contract")
        if contract is not None:
            if not isinstance(contract, dict) or any(
                key in contract
                and (type(contract[key]) is not type(value) or contract[key] != value)
                for key, value in expected.items()
            ):
                raise ArtifactError(f"PI0.5 {label} build and bundle product provenance differ")
        command = record.get("command")
        if command is not None:
            if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
                raise ArtifactError(f"PI0.5 {label} compiler command must be a string array")
            for key, value in definitions.items():
                prefix = f"-D{key}="
                if any(arg.startswith(prefix) and arg != prefix + value for arg in command):
                    raise ArtifactError(f"PI0.5 {label} compiler target/product differs")
    if name == "nvidia/rtx4090d":
        return
    for label, record in (("stage", stage), ("model", model)):
        if record.get("target") != identity.cuda_arch or record.get("target_contract") != expected:
            raise ArtifactError(f"PI0.5 {label} build and native target provenance differ")
    command = model.get("command")
    if not isinstance(command, list) or not all(
        f"-D{key}={value}" in command for key, value in definitions.items()
    ):
        raise ArtifactError("PI0.5 model compiler target/product differs")
    from dexinf.models.pi05.candidate_bundle import verify_native_build_record
    from dexinf.models.pi05.native_contract import NATIVE_FILES

    native_files = {name: manifest["files"].get("runtime/lib/" + name) for name in NATIVE_FILES}
    verify_native_build_record(stage, native_files)
    stage_hashes = {name: native_files[name]["sha256"] for name in NATIVE_FILES}
    if (
        model.get("stage_library_sha256") != stage_hashes
        or model.get("stage_build_manifest_sha256")
        != manifest["files"]["provenance/stage-build.json"]["sha256"]
        or model.get("library_sha256")
        != manifest["files"].get("runtime/lib/libpi05-model-libtorch.so", {}).get("sha256")
        or model.get("library_sha256") is None
    ):
        raise ArtifactError("PI0.5 model build does not bind the inventoried stage/model libraries")
    # Accelerator provenance roles bind the actual target, independently of filenames.
    accelerators = manifest["runtime"]["pi05"].get("accelerators", {})
    if not isinstance(accelerators, dict):
        raise ArtifactError("PI0.5 accelerator contract must be an object")
    for entry in accelerators.values():
        if not isinstance(entry, dict) or not isinstance(entry.get("provenance"), str):
            raise ArtifactError("PI0.5 accelerator target provenance is missing")
        record = receipt(entry["provenance"])
        actual = record.get("target", {})
        if actual.get("compute_capability") != capability or actual.get("name") != name:
            raise ArtifactError("PI0.5 TensorRT target provenance differs")
