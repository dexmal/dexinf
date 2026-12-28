import copy
import hashlib
import zipfile

import pytest

from dexinf.models.pi05.vision_artifact import (
    archive_inventory,
    plan_vision_source,
    verify_archive_payload_identity,
    verify_reuse_receipt,
)


def write_archive(path, changes=None, *, root="vision", extra=()):
    files = {
        "data.pkl": b"module attributes",
        "constants.pkl": b"constant values",
        "data/0": b"tensor storage",
        "version": b"3\n",
        "code/__torch__.py": b"forward code",
        "code/__torch__.py.debug_pkl": b"source path",
        ".data/serialization_id": b"111",
    }
    files.update(changes or {})
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in files.items():
            if value is not None:
                archive.writestr(f"{root}/{name}", value)
        for name, value in extra:
            archive.writestr(name, value)
    return path


def test_exact_executable_payload_allows_only_named_metadata_drift(tmp_path):
    fresh = write_archive(tmp_path / "fresh.ts")
    reference = write_archive(
        tmp_path / "old.ts",
        {"code/__torch__.py.debug_pkl": b"other source path", ".data/serialization_id": b"222"},
        root="other_basename",
    )
    report = verify_archive_payload_identity(fresh, reference)
    assert report["payload_identity_passed"]
    assert report["fresh"]["sha256"] != report["adopted"]["sha256"]
    assert report["payload_entry_count"] == 5
    assert report["allowed_metadata_differences"] == [
        ".data/serialization_id",
        "code/__torch__.py.debug_pkl",
    ]
    assert report["quality_evidence_transferred"] is False


def test_current_torchscript_data_version_layout_is_payload(tmp_path):
    layout = {"version": None, ".data/version": b"10\n"}
    fresh = write_archive(tmp_path / "fresh.ts", layout)
    reference = write_archive(tmp_path / "old.ts", {**layout, ".data/serialization_id": b"222"})
    report = verify_archive_payload_identity(fresh, reference)
    assert ".data/version" in report["fresh"]["payload"]
    verify_reuse_receipt(report, reference)
    changed = write_archive(tmp_path / "changed.ts", {**layout, ".data/version": b"11\n"})
    with pytest.raises(ValueError, match="payload differs"):
        verify_archive_payload_identity(fresh, changed)


@pytest.mark.parametrize(
    "changes",
    [
        {"version": None},
        {".data/version": b"10\n"},
    ],
)
def test_missing_or_ambiguous_version_record_rejected(tmp_path, changes):
    path = write_archive(tmp_path / "bad.ts", changes)
    with pytest.raises(ValueError, match="version records"):
        archive_inventory(path)


@pytest.mark.parametrize(
    "member",
    [
        "data.pkl",
        "constants.pkl",
        "data/0",
        "version",
        "code/__torch__.py",
        "extra/unknown.debug_pkl",
        "code/unknown.debug_pkl",
        "byteorder",
    ],
)
def test_payload_changes_and_unknown_metadata_fail_closed(tmp_path, member):
    fresh = write_archive(tmp_path / "fresh.ts")
    reference = write_archive(tmp_path / "old.ts", {member: b"different"})
    with pytest.raises(ValueError, match="payload differs"):
        verify_archive_payload_identity(fresh, reference)


def test_metadata_member_inventory_cannot_change(tmp_path):
    fresh = write_archive(tmp_path / "fresh.ts")
    reference = write_archive(tmp_path / "old.ts", {".data/serialization_id": None})
    with pytest.raises(ValueError, match="metadata member inventory"):
        verify_archive_payload_identity(fresh, reference)


@pytest.mark.parametrize(
    "extra",
    [
        [("other/data/1", b"mixed root")],
        [("vision/../data", b"traversal")],
        [("vision/code/extra.py.debug_pkl", b"orphan debug")],
        [("vision/data/0", b"duplicate")],
    ],
)
def test_malformed_archives_fail_closed(tmp_path, extra):
    with pytest.warns(UserWarning) if extra[0][1] == b"duplicate" else _no_warning():
        path = write_archive(tmp_path / "bad.ts", extra=extra)
    with pytest.raises(ValueError):
        archive_inventory(path)


def _no_warning():
    from contextlib import nullcontext

    return nullcontext()


def test_plan_source_must_match_actual_bytes_and_engine_provenance(tmp_path):
    path = write_archive(tmp_path / "source.ts")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    plan = {
        "assets": {
            "source_vision": {
                "path": str(path),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
            }
        },
        "provenance": {"vision_sha256": digest},
    }
    assert plan_vision_source(plan) == (path, digest)
    for mutation in ("hash", "provenance", "size"):
        changed = copy.deepcopy(plan)
        if mutation == "hash":
            changed["assets"]["source_vision"]["sha256"] = "0" * 64
        elif mutation == "provenance":
            changed["provenance"]["vision_sha256"] = "0" * 64
        else:
            changed["assets"]["source_vision"]["size_bytes"] = True
        with pytest.raises(ValueError):
            plan_vision_source(changed)
    path.write_bytes(b"changed after plan")
    with pytest.raises(ValueError):
        plan_vision_source(plan)
    assert plan_vision_source({}) is None


@pytest.mark.parametrize(
    "mutation",
    [
        "payload",
        "count",
        "allowed",
        "adopted_member",
        "metadata_names",
        "claim",
    ],
)
def test_reuse_receipt_rejects_contradictions_even_with_pass_true(tmp_path, mutation):
    fresh = write_archive(tmp_path / "fresh.ts")
    reference = write_archive(tmp_path / "old.ts", {".data/serialization_id": b"222"})
    report = verify_archive_payload_identity(fresh, reference)
    verify_reuse_receipt(report, reference)
    if mutation == "payload":
        report["fresh"]["payload"]["data/0"]["sha256"] = "0" * 64
    elif mutation == "count":
        report["payload_entry_count"] += 1
    elif mutation == "allowed":
        report["allowed_metadata_differences"] = []
    elif mutation == "adopted_member":
        for side in ("fresh", "adopted"):
            report[side]["payload"]["data/0"]["sha256"] = "0" * 64
    elif mutation == "metadata_names":
        del report["fresh"]["metadata"][".data/serialization_id"]
    else:
        report["quality_evidence_transferred"] = True
    with pytest.raises(ValueError):
        verify_reuse_receipt(report, reference)
