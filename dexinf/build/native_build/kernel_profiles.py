"""Validated device-specific launch profiles for DM05 AOT kernels."""

from __future__ import annotations

import copy
from dexinf.artifacts import hash_file
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1

# Keep model geometry and numerical constants in the kernel specification.  A
# device profile owns scheduling choices only.
KERNEL_PARAMETERS: dict[str, frozenset[str]] = {
    "prefix_image_merge": frozenset({"block_scan", "block_h", "num_warps"}),
    "prefix_input_rmsnorm": frozenset({"max_programs", "block_h", "num_warps"}),
    "qkv_qknorm_rope_split": frozenset({"max_programs", "block_d", "num_warps"}),
    "input_adarmsnorm": frozenset({"max_programs", "block_h", "num_warps"}),
    "suffix_attn_postnorm_residual_prenorm": frozenset({"max_programs", "block_h", "num_warps"}),
    "suffix_post_ffn_norm_residual": frozenset({"max_programs", "block_h", "num_warps"}),
    "prefix_attn_postnorm_residual_prenorm": frozenset({"max_programs", "block_h", "num_warps"}),
    "prefix_geglu_from_gate_up": frozenset({"block_m", "block_n", "num_warps", "num_stages"}),
    "prefix_post_ffn_norm_residual": frozenset({"max_programs", "block_h", "num_warps"}),
    "geglu_gate_up": frozenset({"block_m", "block_n", "block_k", "num_warps", "num_stages"}),
    "mlp_down": frozenset({"block_m", "block_n", "block_k", "num_warps", "num_stages"}),
    "suffix_qk_logits": frozenset({"block_m", "block_n", "block_d", "num_warps", "num_stages"}),
    "suffix_softmax": frozenset({"block_m", "block_k", "num_warps"}),
    "suffix_attn_value": frozenset({"block_m", "block_n", "block_k", "num_warps", "num_stages"}),
    "prefix_attention": frozenset(
        {
            "block_m",
            "block_n",
            "flex_block_m",
            "flex_block_n",
            "num_warps",
            "num_stages",
        }
    ),
}


def _require_positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _validate_kernel_config(name: str, config: Any, label: str) -> dict[str, int]:
    if name not in KERNEL_PARAMETERS:
        raise ValueError(f"unknown DM05 kernel in {label}: {name}")
    if not isinstance(config, dict):
        raise ValueError(f"{label}.{name} must be an object")
    expected = KERNEL_PARAMETERS[name]
    actual = set(config)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(f"{label}.{name} parameters differ: missing={missing}, unknown={unknown}")
    return {
        key: _require_positive_int(config[key], f"{label}.{name}.{key}") for key in sorted(expected)
    }


@dataclass(frozen=True)
class DeviceKernelProfile:
    path: Path
    raw: dict[str, Any]
    sha256: str

    @property
    def target(self) -> dict[str, Any]:
        return copy.deepcopy(self.raw["target"])

    @property
    def buckets(self) -> tuple[int, ...]:
        return tuple(self.raw["buckets"])

    def kernel(self, name: str, bucket: int) -> dict[str, int]:
        if bucket not in self.buckets:
            raise ValueError(f"profile {self.path} does not support prefix bucket {bucket}")
        config = dict(self.raw["kernels"][name])
        override = self.raw.get("bucket_overrides", {}).get(str(bucket), {})
        config.update(override.get(name, {}))
        return _validate_kernel_config(name, config, f"resolved bucket {bucket}")

    def with_kernel(self, name: str, bucket: int, config: dict[str, int]) -> dict[str, Any]:
        """Return serializable profile data with one bucket-specific winner."""
        validated = _validate_kernel_config(name, config, f"bucket {bucket}")
        raw = copy.deepcopy(self.raw)
        overrides = raw.setdefault("bucket_overrides", {})
        bucket_profile = overrides.setdefault(str(bucket), {})
        bucket_profile[name] = validated
        return raw


def load_device_kernel_profile(path: str | Path) -> DeviceKernelProfile:
    profile_path = Path(path).expanduser().resolve()
    payload = profile_path.read_bytes()
    try:
        raw = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid kernel profile JSON: {profile_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("kernel profile root must be an object")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"kernel profile schema_version must be {SCHEMA_VERSION}")
    target = raw.get("target")
    if not isinstance(target, dict):
        raise ValueError("kernel profile target must be an object")
    if not isinstance(target.get("name"), str) or not target["name"]:
        raise ValueError("kernel profile target.name must be non-empty")
    if not isinstance(target.get("gpu_name"), str) or not target["gpu_name"]:
        raise ValueError("kernel profile target.gpu_name must be non-empty")
    capability = target.get("cuda_capability")
    if (
        not isinstance(capability, list)
        or len(capability) != 2
        or any(type(value) is not int or value < 0 for value in capability)
    ):
        raise ValueError("kernel profile target.cuda_capability must be [major, minor]")
    _require_positive_int(target.get("multiprocessors"), "target.multiprocessors")

    buckets = raw.get("buckets")
    if not isinstance(buckets, list) or not buckets:
        raise ValueError("kernel profile buckets must be a non-empty list")
    validated_buckets = [_require_positive_int(value, "kernel profile bucket") for value in buckets]
    if validated_buckets != sorted(set(validated_buckets)):
        raise ValueError("kernel profile buckets must be sorted and unique")
    raw["buckets"] = validated_buckets

    kernels = raw.get("kernels")
    if not isinstance(kernels, dict) or set(kernels) != set(KERNEL_PARAMETERS):
        missing = sorted(set(KERNEL_PARAMETERS) - set(kernels or {}))
        unknown = sorted(set(kernels or {}) - set(KERNEL_PARAMETERS))
        raise ValueError(f"kernel profile coverage differs: missing={missing}, unknown={unknown}")
    raw["kernels"] = {
        name: _validate_kernel_config(name, config, "kernels") for name, config in kernels.items()
    }

    overrides = raw.get("bucket_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("kernel profile bucket_overrides must be an object")
    for bucket_text, kernel_overrides in overrides.items():
        if bucket_text not in {str(value) for value in validated_buckets}:
            raise ValueError(f"override references unsupported bucket {bucket_text}")
        if not isinstance(kernel_overrides, dict):
            raise ValueError(f"bucket override {bucket_text} must be an object")
        for name, config in kernel_overrides.items():
            _validate_kernel_config(name, config, f"bucket_overrides.{bucket_text}")

    return DeviceKernelProfile(
        path=profile_path,
        raw=raw,
        sha256=hash_file(profile_path),
    )
