"""Native target/precision checks and scoped Thor build execution defaults."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path

THOR_FP8_OPTIMIZATION_DEFAULTS = {
    "PI05_PORT_NO_COPY": "1",
    "PI05_PORT_LAYOUT_CACHE": "1",
    "PI05_PORT_FUSED_QKV_ROPE": "1",
    "PI05_PORT_GEMM_fp4_528_16384_2048": "4",
}


@contextmanager
def thor_fp8_optimization_environment(enabled: bool):
    """Apply scoped defaults while native states select their fixed plans."""
    if not enabled:
        yield {}
        return
    injected = []
    for name, value in THOR_FP8_OPTIMIZATION_DEFAULTS.items():
        if name not in os.environ:
            os.environ[name] = value
            injected.append(name)
    effective = {name: os.environ[name] for name in THOR_FP8_OPTIMIZATION_DEFAULTS}
    try:
        yield effective
    finally:
        for name in injected:
            os.environ.pop(name, None)


def require_cuda_target_device(torch, device: str, cuda_target: str) -> None:
    """Reject a GPU that differs from the candidate's compiled CUDA ISA."""
    from dexinf.models.pi05.building.native import CUDA_TARGETS

    contract = CUDA_TARGETS.get(cuda_target)
    expected = (contract["major"], contract["minor"]) if contract else None
    capability = torch.cuda.get_device_capability(device)
    if expected is None or tuple(capability) != expected:
        raise ValueError(
            f"PI0.5 native candidate requires an {cuda_target} GPU; "
            f"{device} reports sm_{capability[0]}{capability[1]}"
        )


def require_native_device(torch, device: str, native_build: dict | None) -> None:
    require_cuda_target_device(torch, device, (native_build or {}).get("target", "sm_89"))


def require_native_precision(native_dir: Path, native_build: dict | None) -> str:
    from dexinf.models.pi05.candidate_bundle import PROJECTION_LIBRARIES

    precision = (native_build or {}).get("precision", "bf16")
    for name in sorted(PROJECTION_LIBRARIES):
        expected = (
            (2 if "expert-" in name else 3 if "prefix-mlp" in name else 1)
            if precision == "thor_fp8"
            else {"bf16": 0, "fp8": 1}[precision]
        )
        library = ctypes.CDLL(str((native_dir / name).resolve()))
        probe = getattr(library, "pi05_native_precision", None)
        if probe is None:
            actual = 0  # Legacy SM89 libraries have no marker.
            if (native_build or {}).get("target") == "sm_110":
                raise ValueError(f"PI0.5 Thor library lacks precision ABI: {name}")
        else:
            probe.argtypes = []
            probe.restype = ctypes.c_int
            actual = probe()
        if actual != expected:
            raise ValueError(f"PI0.5 native precision differs from manifest: {name}")
    return precision
