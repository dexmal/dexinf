"""Source receipts and optional per-call evidence for PI0.5 diagnostic HTTP runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np


from dexinf.models.pi05.source_identity import ROOT, SOURCE_FILES, source_hashes


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_call(request: dict, actions: np.ndarray, noise: np.ndarray, identity: str) -> None:
    destination = os.environ.get("PI05_DIAGNOSTIC_TRACE")
    if not destination:
        return
    serialize = lambda value: json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    semantic_input = {
        name: request[name] for name in ("schema_version", "instruction", "images", "state")
    }
    row = {
        "input_sha256": digest(serialize(semantic_input)),
        "request_sha256": digest(serialize(request)),
        "noise_sha256": digest(noise.tobytes()),
        "bundle_sha256": identity,
        "request_id": request.get("request_id"),
        "actions": actions.tolist(),
        "gripper_signs": np.sign(actions[:, 6]).astype(int).tolist(),
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Both diagnostic backends serialize infer() under their own lock.
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
