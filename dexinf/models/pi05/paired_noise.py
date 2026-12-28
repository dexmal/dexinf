"""Versioned CPU reference for matched native PI0.5 evaluation noise.

This protocol is distinct from the historical NumPy PCG64DXSM protocol.
Cross-language equality must be verified on the target CPU/libm before use.
"""

from __future__ import annotations

import hashlib
import math
import struct

PROTOCOL = "pi05-request-id-sha256-boxmuller-f32-v1"
ENV_SEED = "DEXINF_PI05_REQUEST_NOISE_SEED"


def noise_bytes(request_id: str, seed: int) -> bytes:
    if not isinstance(request_id, str):
        raise ValueError("Request ID must be a string")
    encoded = request_id.encode("utf-8")
    if not 1 <= len(encoded) <= 4096:
        raise ValueError("Request ID must contain 1..4096 UTF-8 bytes")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Noise seed must be an unsigned 64-bit integer")
    prefix = (
        PROTOCOL.encode("ascii")
        + b"\0"
        + struct.pack("<Q", seed)
        + b"\0"
        + struct.pack("<I", len(encoded))
        + encoded
    )
    result = bytearray()
    for counter in range(80):
        digest = hashlib.sha256(prefix + struct.pack("<I", counter)).digest()
        words = struct.unpack("<4Q", digest)
        for offset in (0, 2):
            # u1 in (0, 1], u2 in [0, 1), each on a 53-bit grid.
            u1 = ((words[offset] >> 11) + 1) * (2.0**-53)
            u2 = (words[offset + 1] >> 11) * (2.0**-53)
            radius = math.sqrt(-2.0 * math.log(u1))
            angle = 6.283185307179586 * u2
            for value in (radius * math.cos(angle), radius * math.sin(angle)):
                if not math.isfinite(value):
                    raise ValueError("Nonfinite generated noise")
                result.extend(struct.pack("<f", value))
    assert len(result) == 10 * 32 * 4
    return bytes(result)


def paired_noise(request_id: str, seed: int):
    import numpy as np

    payload = noise_bytes(request_id, seed)
    return np.frombuffer(payload, dtype="<f4").reshape(10, 32).copy(), hashlib.sha256(
        payload
    ).hexdigest()


def expected_hash(request_id: str, seed: int, protocol: str) -> str:
    """Select an exact named protocol; never silently reinterpret old evidence."""
    if protocol == PROTOCOL:
        return hashlib.sha256(noise_bytes(request_id, seed)).hexdigest()
    from dexinf.models.pi05.distillation_inference import (
        NOISE_PROTOCOL as legacy_protocol,
        paired_noise as legacy_noise,
    )

    if protocol == legacy_protocol:
        return legacy_noise(request_id, seed)[1]
    raise ValueError(f"Unsupported paired-noise protocol: {protocol}")
