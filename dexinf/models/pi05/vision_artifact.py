"""Strict TorchScript archive payload checks for reusing a plan's source file.

This permits only enumerated debug metadata differences. It does not establish
general numerical equivalence or transfer a model's quality evaluation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import zipfile


def plan_vision_source(plan: dict) -> tuple[Path, str] | None:
    """Resolve an explicitly declared original engine/calibration source."""
    record = plan.get("assets", {}).get("source_vision")
    if record is None:
        return None
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ValueError("TRT plan source vision record is invalid")
    path = Path(record["path"]).expanduser().resolve(strict=True)
    expected = record.get("sha256")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(c not in "0123456789abcdef" for c in expected)
        or plan.get("provenance", {}).get("vision_sha256") != expected
        or type(record.get("size_bytes")) is not int
        or not path.is_file()
        or path.stat().st_size != record["size_bytes"]
        or file_sha256(path) != expected
    ):
        raise ValueError("TRT plan source vision bytes differ from provenance")
    return path, expected


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_inventory(path: Path) -> dict:
    """Inspect all entries without unpickling or extracting the archive."""
    before = file_sha256(path)
    payload, metadata = {}, {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if not names or len(names) != len(set(names)):
            raise ValueError("TorchScript archive has missing or duplicate entries")
        for name in names:
            parts = PurePosixPath(name).parts
            if (
                name.startswith("/")
                or "\\" in name
                or ".." in parts
                or len(parts) < 2
                or "/".join(parts) != name
            ):
                raise ValueError("TorchScript archive has a noncanonical member name")
        root = names[0].split("/", 1)[0] + "/"
        if any(not name.startswith(root) for name in names):
            raise ValueError("TorchScript archive has mixed top-level roots")
        relatives = {name[len(root) :] for name in names}
        for item in archive.infolist():
            relative = item.filename[len(root) :]
            if item.is_dir() or item.flag_bits & 1:
                raise ValueError("TorchScript archive contains directory or encrypted entries")
            debug = relative.startswith("code/") and relative.endswith(".py.debug_pkl")
            if debug and relative[: -len(".debug_pkl")] not in relatives:
                raise ValueError("TorchScript debug sidecar has no matching code member")
            digest = hashlib.sha256()
            count = 0
            with archive.open(item) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    count += len(chunk)
                    digest.update(chunk)
            if count != item.file_size:
                raise ValueError("TorchScript member size changed")
            target = metadata if debug or relative == ".data/serialization_id" else payload
            target[relative] = {"sha256": digest.hexdigest(), "size_bytes": count}
    # PyTorch writes newer archive formats' version under .data/. Both
    # layouts remain payload: neither the path nor its bytes may drift.
    version_records = {"version", ".data/version"} & payload.keys()
    if (
        not {"data.pkl", "constants.pkl"} <= payload.keys()
        or len(version_records) != 1
        or not any(name.startswith("data/") for name in payload)
        or not any(name.startswith("code/") and name.endswith(".py") for name in payload)
    ):
        raise ValueError("TorchScript archive lacks executable, tensor, or version records")
    if before != file_sha256(path):
        raise ValueError("TorchScript artifact changed during verification")
    return {"sha256": before, "payload": payload, "metadata": metadata}


def verify_archive_payload_identity(fresh: Path, reference: Path) -> dict:
    """Fail unless both artifacts differ only in the narrow metadata whitelist."""
    new, old = archive_inventory(fresh), archive_inventory(reference)
    if new["payload"] != old["payload"]:
        raise ValueError("TorchScript executable/tensor archive payload differs")
    if new["metadata"].keys() != old["metadata"].keys():
        raise ValueError("TorchScript metadata member inventory differs")
    return {
        "scope": "pi05-torchscript-executable-tensor-archive-payload-identity-v1",
        "fresh": new,
        "adopted": old,
        "payload_entry_count": len(new["payload"]),
        "metadata_entry_count": len(new["metadata"]),
        "allowed_metadata_differences": sorted(
            name for name in new["metadata"] if new["metadata"][name] != old["metadata"][name]
        ),
        "payload_identity_passed": True,
        "quality_evidence_transferred": False,
    }


def verify_reuse_receipt(receipt: dict, adopted: Path) -> None:
    """Validate receipt structure and re-read the artifact actually packaged.

    The fresh side is an exporter build receipt; its large intermediate file
    need not be shipped. The selected artifact's complete inventory is verified.
    """
    if (
        receipt.get("scope") != "pi05-torchscript-executable-tensor-archive-payload-identity-v1"
        or receipt.get("payload_identity_passed") is not True
        or receipt.get("quality_evidence_transferred") is not False
    ):
        raise ValueError("TorchScript reuse receipt scope or claims differ")
    for side in ("fresh", "adopted"):
        inventory = receipt.get(side)
        if not isinstance(inventory, dict) or set(inventory) != {"sha256", "payload", "metadata"}:
            raise ValueError("TorchScript reuse receipt inventory is invalid")
        digest = inventory["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("TorchScript reuse receipt artifact SHA is invalid")
        for section in ("payload", "metadata"):
            if not isinstance(inventory[section], dict) or not inventory[section]:
                raise ValueError("TorchScript reuse receipt member map is empty")
            for record in inventory[section].values():
                if (
                    not isinstance(record, dict)
                    or set(record) != {"sha256", "size_bytes"}
                    or type(record["size_bytes"]) is not int
                    or record["size_bytes"] < 0
                    or not isinstance(record["sha256"], str)
                    or len(record["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in record["sha256"])
                ):
                    raise ValueError("TorchScript reuse receipt member record is invalid")
    fresh, selected = receipt["fresh"], receipt["adopted"]
    if (
        fresh["payload"] != selected["payload"]
        or fresh["metadata"].keys() != selected["metadata"].keys()
    ):
        raise ValueError("TorchScript reuse receipt payload or metadata inventory differs")
    for key, entries in (
        ("payload_entry_count", fresh["payload"]),
        ("metadata_entry_count", fresh["metadata"]),
    ):
        if type(receipt.get(key)) is not int or receipt[key] != len(entries):
            raise ValueError("TorchScript reuse receipt member count differs")
    allowed = sorted(
        name for name in fresh["metadata"] if fresh["metadata"][name] != selected["metadata"][name]
    )
    if receipt.get("allowed_metadata_differences") != allowed:
        raise ValueError("TorchScript reuse receipt metadata differences are inconsistent")
    if archive_inventory(adopted) != selected:
        raise ValueError("TorchScript reuse receipt does not describe the selected artifact")
