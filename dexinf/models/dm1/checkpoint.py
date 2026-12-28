"""Pinned DM1 checkpoint digests and safetensors metadata inspection."""

import hashlib
import json
import os
from importlib.resources import files

DEFAULT_MODEL_ID = "dm1-3view-midtrain-ecot10-6000"
REFERENCE = json.loads(files(__package__).joinpath("reference.json").read_text())
CHECKPOINTS = REFERENCE["checkpoints"]
METADATA_FILES = tuple(CHECKPOINTS[DEFAULT_MODEL_ID]["metadata"])


def match_metadata(records, *, original_only=False):
    """Match one complete set of metadata digests from a pinned release."""
    digests = {name: records[name]["sha256"] for name in METADATA_FILES}
    for model_id, release in CHECKPOINTS.items():
        for key in ("metadata", "hf_metadata", "dm1_flash_metadata"):
            if original_only and key != "metadata":
                continue
            if digests == release.get(key):
                return model_id, key
    raise ValueError("DM1 metadata differs from the pinned checkpoint releases")


def identify(records, *, original_only=False):
    return match_metadata(records, original_only=original_only)[0]


def weights_identity(path):
    """Read only the little-endian length and JSON header, never the tensor payload."""
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        length = int.from_bytes(stream.read(8), "little")
        # safetensors itself imposes a 100 MB maximum header length.
        if not 0 < length <= min(100_000_000, info.st_size - 8):
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = stream.read(length)
        try:
            items = json.loads(header)
            ends = [v["data_offsets"][1] for k, v in items.items() if k != "__metadata__"]
            if not ends or any(type(end) is not int for end in ends):
                raise ValueError("missing tensor offsets")
            if max(ends) != info.st_size - 8 - length:
                raise ValueError("tensor payload size differs from header")
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid safetensors header in {path}: {error}") from error
        after = path.stat()
        if (info.st_ino, info.st_size, info.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"Weight file changed during identification: {path}")
    return {
        "header_sha256": hashlib.sha256(header).hexdigest(),
        "header_size_bytes": length,
        "size_bytes": info.st_size,
    }
