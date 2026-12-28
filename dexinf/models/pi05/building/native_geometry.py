"""Verify every prefix-dependent DSO agrees before allocating device buffers."""

import ctypes
from pathlib import Path


def prefix_tokens(native: Path) -> int:
    values = []
    for name, stem in (
        ("prefix-norm", "prefix_norm"),
        ("prefix-qkv", "prefix_qkv"),
        ("prefix-rope", "prefix_rope"),
        ("prefix-attention", "prefix_attention"),
        ("prefix-attention-output", "prefix_attention_output"),
        ("prefix-mlp", "prefix_mlp"),
        ("prefix-layout", "libero_prefix_layout"),
        ("expert-attention", "expert_attention"),
    ):
        library = ctypes.CDLL(str((native / f"libpi05-{name}.so").resolve(strict=True)))
        probe = getattr(library, f"pi05_{stem}_prefix_tokens", None)
        if probe is None:
            values.append(968)
        else:
            probe.argtypes = []
            probe.restype = ctypes.c_int
            values.append(probe())
    if len(set(values)) != 1 or values[0] not in (968, 712, 544, 522):
        raise ValueError("PI0.5 native prefix geometries differ")
    return values[0]
