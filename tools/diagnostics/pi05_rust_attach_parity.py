"""Bind an existing real Rust smoke to the normal bundle-start parity gate.

This rechecks the saved outputs; it does not run a model or certify task quality.
The bundle manifest, binaries and model assets remain unchanged.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from dexinf.artifacts import hash_file, load_bundle, write_json


def checked_record(
    manifest: dict, bundle_sha256: str, smoke: Path, fixtures: Path, normalized_reference: Path
) -> dict:
    summary = json.loads((smoke / "summary.json").read_text())
    source = manifest["source"]["model_sha256"]
    if (
        manifest.get("family") != "pi05"
        or summary.get("scope") != "pi05-rust-execution-bundle-cli-http-smoke"
        or summary.get("passed") is not True
        or summary.get("normalized_320_bitwise_equal") is not True
        or summary.get("final_70_bitwise_equal") is not True
        or summary.get("bundle_sha256") != bundle_sha256
        or summary.get("source_model_sha256") != source
    ):
        raise ValueError("Smoke is not a passing PI0.5 result for this bundle and model")
    evidence = summary.get("evidence_sha256", {})
    if not {"fixed.json", "fixed-trace.jsonl", "model.json"} <= evidence.keys():
        raise ValueError("Smoke lacks fixed-output evidence")
    for name, digest in evidence.items():
        if Path(name).name != name or (smoke / name).is_symlink():
            raise ValueError("Invalid smoke evidence path")
        if hash_file(smoke / name) != digest:
            raise ValueError(f"Smoke evidence changed: {name}")
    for path, key in [
        (fixtures / "request0.json", "request_sha256"),
        (fixtures / "noise.f32", "noise_sha256"),
        (normalized_reference, "normalized_reference_sha256"),
    ]:
        if hash_file(path) != summary.get(key):
            raise ValueError(f"Smoke fixture changed: {key}")
    trace = [json.loads(row) for row in (smoke / "fixed-trace.jsonl").read_text().splitlines()]
    fixed = json.loads((smoke / "fixed.json").read_text())
    model = json.loads((smoke / "model.json").read_text())
    if (
        len(trace) != 1
        or trace[0].get("bundle_sha256") != bundle_sha256
        or trace[0].get("noise_mode") != "fixed"
        or trace[0].get("noise_sha256") != summary["noise_sha256"]
        or fixed.get("bundle_sha256") != bundle_sha256
        or fixed.get("diagnostic_noise_sha256") != summary["noise_sha256"]
        or model.get("bundle_sha256") != bundle_sha256
        or model.get("source_model_sha256") != source
        or model.get("runtime") != "pi05-rust-libtorch"
    ):
        raise ValueError("Saved runtime/output/noise identities differ")
    normalized = np.asarray(trace[0]["normalized_actions"], dtype="<f4")
    final = np.asarray(fixed["actions"], dtype="<f4")
    if (
        normalized.shape != (320,)
        or not np.isfinite(normalized).all()
        or normalized.tobytes() != normalized_reference.read_bytes()
    ):
        raise ValueError("Full normalized output is not bitwise equal to the reference")
    if (
        final.shape != (10, 7)
        or not np.isfinite(final).all()
        or final.tobytes() != (fixtures / "expected0.actions.f32").read_bytes()
    ):
        raise ValueError("Final output is not bitwise equal to the reference")
    return {
        "schema_version": 1,
        "kind": "fixed_input_parity",
        "status": "passed",
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "bundle_sha256": bundle_sha256,
        "source": {"model_sha256": source},
        "coverage": {
            "cases": 1,
            "stages": ["normalized_actions", "actions"],
            "request_sha256": summary["request_sha256"],
            "noise_sha256": summary["noise_sha256"],
            "normalized_shape": [10, 32],
            "final_shape": [10, 7],
        },
        "comparison": "FP32 bitwise equality, all 320 normalized and 70 final values",
        "evidence": {
            "smoke_summary_sha256": hash_file(smoke / "summary.json"),
            "smoke_files": evidence,
            "normalized_reference_sha256": hash_file(normalized_reference),
            "final_reference_sha256": hash_file(fixtures / "expected0.actions.f32"),
        },
        "quality_claim": False,
    }


def attach(bundle: Path, smoke: Path, fixtures: Path, normalized_reference: Path) -> dict:
    manifest = load_bundle(bundle, require_parity=False)
    digest = hash_file(bundle / "manifest.json")
    destination = bundle / "validation"
    if destination.exists():
        raise FileExistsError("Existing validation is never overwritten")
    record = checked_record(manifest, digest, smoke, fixtures, normalized_reference)
    with tempfile.TemporaryDirectory(prefix=".pi05-validation-", dir=bundle) as temporary:
        stage = Path(temporary) / "validation"
        stage.mkdir()
        # Preserve the evidence used by the gate alongside the small record.
        saved = stage / "evidence"
        saved.mkdir()
        for name in ("summary.json", *record["evidence"]["smoke_files"]):
            shutil.copyfile(smoke / name, saved / name)
        for original, name in [
            (fixtures / "request0.json", "request0.json"),
            (fixtures / "noise.f32", "noise.f32"),
            (fixtures / "expected0.actions.f32", "expected.actions.f32"),
            (normalized_reference, "expected.normalized.f32"),
        ]:
            shutil.copyfile(original, saved / name)
        expected_saved = {
            **record["evidence"]["smoke_files"],
            "summary.json": record["evidence"]["smoke_summary_sha256"],
            "request0.json": record["coverage"]["request_sha256"],
            "noise.f32": record["coverage"]["noise_sha256"],
            "expected.actions.f32": record["evidence"]["final_reference_sha256"],
            "expected.normalized.f32": record["evidence"]["normalized_reference_sha256"],
        }
        if any(hash_file(saved / name) != digest for name, digest in expected_saved.items()):
            raise ValueError("Evidence changed while copying validation records")
        record["saved_evidence"] = {
            str(p.relative_to(stage)): hash_file(p) for p in saved.iterdir()
        }
        write_json(stage / "fixed-input.json", record)
        status = {
            "schema_version": 1,
            "bundle_sha256": digest,
            "fixed_input": {
                "status": "passed",
                "record": "validation/fixed-input.json",
                "record_sha256": hash_file(stage / "fixed-input.json"),
            },
            "quality": {"status": "pending"},
        }
        write_json(stage / "status.json", status)
        if hash_file(bundle / "manifest.json") != digest:
            raise ValueError("Bundle manifest changed during validation attachment")
        stage.rename(destination)
    load_bundle(bundle, require_parity=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "smoke", "fixtures", "normalized-reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(attach(**vars(parser.parse_args())), indent=2))
