"""CPU-only validation of Thor assets carried by a Rust execution bundle."""

from dexinf.artifacts import ArtifactError, contained_file, read_json

PLAN = "thor_fp8_device_kv_full_graph"
ROLES = {"helper", "provider", "engine", "vision_build", "calibration", "helper_build"}


def validate(root, manifest):
    pi05 = manifest["runtime"]["pi05"]
    stage = read_json(contained_file(root, "provenance/stage-build.json"))
    if manifest["target"]["name"] == "nvidia/thor" and (
        manifest["variant"] != "base"
        or pi05.get("text_geometry", {}).get("prefix_tokens") != 968
        or stage.get("geometry", {}).get("prefix_tokens") != 968
    ):
        raise ArtifactError("PI0.5 Thor execution requires base 968-token geometry")
    thor = pi05.get("thor")
    mixed = manifest["plan"] == PLAN
    if not mixed:
        if thor is not None or stage.get("precision", "bf16") != "bf16":
            raise ArtifactError("PI0.5 plan/native precision differs")
        return
    if (
        manifest["target"]["name"] != "nvidia/thor"
        or manifest["variant"] != "base"
        or stage.get("precision") != "thor_fp8"
        or pi05.get("text_geometry", {}).get("prefix_tokens") != 968
        or pi05.get("accelerators") is not None
        or not isinstance(thor, dict)
        or set(thor) != ROLES
    ):
        raise ArtifactError("PI0.5 Thor execution contract differs")
    files = manifest["files"]
    for key, value in thor.items():
        if not isinstance(value, str) or value not in files:
            raise ArtifactError(f"PI0.5 Thor {key} must belong to bundle inventory")
    report = read_json(contained_file(root, thor["vision_build"]))
    if (
        report.get("scope") != "pi05-thor-tensorrt-vision-build"
        or report.get("source_vision_sha256") != files[pi05["vision"]]["sha256"]
        or report.get("engine_sha256") != files[thor["engine"]]["sha256"]
        or report.get("target") != "sm_110"
        or report.get("input_shape") != [2, 3, 224, 224]
        or report.get("output_shape") != [2, 256, 2048]
        or report.get("precision") != "fp8"
        or report.get("fp8_scope") != "mlp-only"
        or len(report.get("quantized_linears", [])) != 54
    ):
        raise ArtifactError("PI0.5 Thor vision identity differs")
    from dexinf.models.pi05.building.thor_calibrate import verify_calibration

    verify_calibration(
        contained_file(root, thor["calibration"]),
        manifest["source"]["effective_weight_sha256"],
        files[thor["engine"]]["sha256"],
        prefix_tokens=968,
    )
    helper = read_json(contained_file(root, thor["helper_build"]))
    if (
        helper.get("scope") != "pi05-thor-vision-runtime-build"
        or helper.get("library_sha256") != files[thor["helper"]]["sha256"]
        or helper.get("provider_sha256") != files[thor["provider"]]["sha256"]
    ):
        raise ArtifactError("PI0.5 Thor TensorRT helper/provider identity differs")
