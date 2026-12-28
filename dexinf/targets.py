"""Hardware identity is independent of model implementation and device ordinal.

The CUDA catalog identifies products, not runnable models or measured compatibility.
Model adapters separately declare the operations implemented for each target.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Mapping
import re


@dataclass(frozen=True)
class TargetIdentity:
    name: str
    compute_capability: tuple[int, int]
    cuda_arch: str
    runtime_name_fragment: str
    gpu_name: str | None = None
    gpu_multiprocessors: int | None = None
    host_os: str | None = None
    host_arch: str | None = None

    def to_dict(self):
        return asdict(self)

    def legacy_metadata(self):
        result = {"compute_capability": list(self.compute_capability)}
        if self.gpu_name is not None:
            result["gpu_name"] = self.gpu_name
        if self.gpu_multiprocessors is not None:
            result["gpu_multiprocessors"] = self.gpu_multiprocessors
        return result

    def stage_contract(self):
        major, minor = self.compute_capability
        return {
            "name": self.name,
            "compute_capability": f"{major}.{minor}",
            "major": major,
            "minor": minor,
        }


def _catalog():
    import json
    from importlib.resources import files

    data = json.loads(files("dexinf").joinpath("targets.json").read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported hardware target catalog")
    result = {}
    for record in data["targets"]:
        identity = TargetIdentity(
            **{**record, "compute_capability": tuple(record["compute_capability"])}
        )
        if identity.name in result:
            raise ValueError("Duplicate hardware target")
        result[identity.name] = identity
    return result


TARGET_IDENTITIES = _catalog()
# Compatibility view for the existing OpenDM worker/assembly contract.
TARGETS = {
    name: TARGET_IDENTITIES[name].legacy_metadata()
    for name in ("nvidia/rtx4090d", "nvidia/rtx4090", "nvidia/thor")
}


def target_identity(name: str) -> TargetIdentity:
    try:
        return TARGET_IDENTITIES[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown target {name!r}; a target name does not imply model support"
        ) from None


def target_contract(target: str | Mapping) -> dict:
    """Normalize the public target request without claiming observed metadata."""
    if isinstance(target, str):
        name, versions = target, {}
    elif isinstance(target, Mapping):
        versions = dict(target)
        unknown = set(versions) - {"name", "target", "tensorrt", "cuda"}
        if unknown:
            raise ValueError(f"Unknown target fields: {sorted(unknown)}")
        if "name" in versions and "target" in versions and versions["name"] != versions["target"]:
            raise ValueError("Conflicting target name and target aliases")
        name = versions.get("name", versions.get("target"))
    else:
        raise ValueError("target must be a supported target name or mapping")
    metadata = target_identity(name).legacy_metadata()
    for key in ("tensorrt", "cuda"):
        if key in versions:
            if not isinstance(versions[key], str) or not versions[key].strip():
                raise ValueError(f"target.{key} must be a nonempty exact version")
            metadata[key] = versions[key]
    return {"name": name, "expected_metadata": metadata}


def cuda_device(value: str | None) -> str | None:
    if value is not None and (
        not isinstance(value, str) or not re.fullmatch(r"cuda:[0-9]+", value)
    ):
        raise ValueError("Build device must be an explicit CUDA ordinal such as cuda:0")
    return value


def validate_artifact_target(
    target: Mapping, *, require_compute_capability: bool = False
) -> TargetIdentity:
    """Check declared product/CC claims without inferring runtime support.

    Execution manifests use a flat CC string. OpenDM build metadata uses an
    integer pair under expected_metadata/actual_metadata. Historical DM05
    manifests can omit the flat field; every field that is present still binds.
    """
    from dexinf.artifacts import ArtifactError

    if not isinstance(target, Mapping) or not isinstance(target.get("name"), str):
        raise ArtifactError("Missing target product identity")
    try:
        identity = target_identity(target["name"])
    except ValueError as error:
        raise ArtifactError(str(error)) from error
    expected = ".".join(map(str, identity.compute_capability))
    if "compute_capability" in target:
        value = target["compute_capability"]
        if not isinstance(value, str) or value != expected:
            raise ArtifactError(
                f"Target product and compute capability differ: {identity.name} / {value!r}"
            )
    elif require_compute_capability:
        raise ArtifactError("Target requires an explicit compute_capability string")
    for role in ("expected_metadata", "actual_metadata"):
        if role not in target:
            continue
        metadata = target[role]
        if not isinstance(metadata, Mapping):
            raise ArtifactError(f"Target {role} must be an object")
        if "compute_capability" in metadata:
            value = metadata["compute_capability"]
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(type(part) is not int for part in value)
                or tuple(value) != identity.compute_capability
            ):
                raise ArtifactError(
                    f"Target {role}.compute_capability differs from {identity.name}: {value!r}"
                )
    return identity
