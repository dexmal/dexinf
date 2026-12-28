"""DM05 execution-bundle semantics, independent of GPU or training imports."""

from dexinf.artifacts import ArtifactError


def validate_bundle(path, manifest):
    if manifest.get("plan") not in {"bf16_mixed", "thor_fp8"}:
        raise ArtifactError("Unsupported precision plan")
    if (
        manifest.get("plan") == "thor_fp8"
        and manifest.get("target", {}).get("name") != "nvidia/thor"
    ):
        raise ArtifactError("thor_fp8 requires the nvidia/thor target")
    if manifest.get("variant") not in {"base", "snapflow1"}:
        raise ArtifactError("Unsupported model variant")
    from dexinf.models.registry import get_adapter

    adapter = get_adapter("dm05")
    adapter.require(
        "inspect-bundle",
        recipe=adapter.recipe(manifest["plan"]).id,
        target=manifest["target"]["name"],
        model_id=manifest["model_id"],
        variant=manifest["variant"],
    )
    from dexinf.targets import validate_artifact_target

    validate_artifact_target(manifest["target"])
    runtime, files = manifest["runtime"], manifest["files"]
    dm05 = runtime.get("dm05", {})
    if not isinstance(dm05, dict):
        raise ArtifactError("DM05 runtime contract must be an object")
    config = dm05.get("config")
    if not isinstance(config, str) or config not in files:
        raise ArtifactError("DM05 runtime config must belong to bundle inventory")
    for role in ("checkpoint_manifest", "student_verification"):
        if role in dm05 and (not isinstance(dm05[role], str) or dm05[role] not in files):
            raise ArtifactError(f"DM05 {role} must belong to bundle inventory")
    if (
        manifest.get("variant") == "snapflow1"
        and manifest.get("model_id") in {"dm05-libero", "dm05-robotwin2"}
        and "checkpoint_manifest" not in dm05
    ):
        raise ArtifactError("Public SnapFlow bundle requires an inventoried checkpoint_manifest")
