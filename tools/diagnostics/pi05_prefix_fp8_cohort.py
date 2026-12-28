"""Validate four-suite PI0.5 FP8 capture splits and emit native manifests."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

from dexinf.models.pi05.tokenizer import Pi05Tokenizer


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
NAME = re.compile(
    r"(calibration|validation)-task([0-9]{2})-episode([0-9]{2})-replan([0-9]{3})\.npz"
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def semantic(path: Path, tokenizer: Pi05Tokenizer) -> tuple[str, str, int]:
    with np.load(path, allow_pickle=False) as data:
        base, wrist = data["base_image"], data["wrist_image"]
        prompt = str(data["prompt"])
    if (
        base.shape != (224, 224, 3)
        or wrist.shape != base.shape
        or base.dtype != np.uint8
        or wrist.dtype != np.uint8
    ):
        raise ValueError(f"Invalid prefix semantic input: {path}")
    tokens, mask = tokenizer.tokenize(prompt)
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    value = hashlib.sha256()
    for name, array in (("base", base), ("wrist", wrist), ("tokens", tokens), ("token_mask", mask)):
        value.update(name.encode() + b"\0")
        value.update(np.ascontiguousarray(array).tobytes())
    return value.hexdigest(), cleaned, int(mask.sum())


def run(args: argparse.Namespace) -> dict:
    tokenizer = Pi05Tokenizer(args.bundle / "model/paligemma_tokenizer.model")
    excluded: dict[str, str] = {}
    for root in args.exclude_root:
        for path in sorted(root.rglob("*.npz")):
            try:
                key, _, _ = semantic(path, tokenizer)
            except (KeyError, ValueError):
                continue
            # Raw captures and prepared replays may contain the same historical
            # input. A single occurrence is sufficient for the exclusion set.
            excluded.setdefault(key, str(path))
    records = {"calibration": [], "validation": []}
    semantics: dict[str, tuple[str, str]] = {}
    for suite in SUITES:
        directory = args.capture_root / suite / "capture"
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.glob("*.npz")):
            match = NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected FP8 capture filename: {path}")
            role, task_text, episode_text, replan_text = match.groups()
            task, episode, replan = map(int, (task_text, episode_text, replan_text))
            metadata = json.loads(path.with_suffix(".json").read_text())
            expected_episode = 1 if role == "calibration" else 2
            if (
                metadata.get("scope") != "pi05-prefix-fp8-real-rollout-input"
                or metadata.get("suite") != suite
                or metadata.get("role") != role
                or (metadata.get("task"), metadata.get("episode"), metadata.get("replan"))
                != (task, episode, replan)
                or episode != expected_episode
                or metadata.get("fixture_sha256") != digest(path)
                or metadata.get("sampled_rust_policy") is not True
            ):
                raise ValueError(f"FP8 capture provenance differs: {path}")
            key, cleaned, token_count = semantic(path, tokenizer)
            if key in excluded:
                raise ValueError(
                    f"New {role} input overlaps excluded parity/replay semantics: "
                    f"{path} == {excluded[key]}"
                )
            if key in semantics:
                prior_role, prior_path = semantics[key]
                raise ValueError(
                    f"Duplicate/overlapping {role} semantic input: {path}; "
                    f"prior {prior_role}: {prior_path}"
                )
            semantics[key] = (role, str(path))
            records[role].append(
                {
                    "file": str(path.resolve()),
                    "sha256": digest(path),
                    "semantic_sha256": key,
                    "suite": suite,
                    "task": task,
                    "episode": episode,
                    "replan": replan,
                    "selection": metadata["selection"],
                    "normalized_prompt": cleaned,
                    "valid_token_count": token_count,
                }
            )
    for role, expected in (("calibration", 120), ("validation", 40)):
        rows = records[role]
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} {role} inputs, got {len(rows)}")
        tasks = {(row["suite"], row["task"]) for row in rows}
        if len(tasks) != 40:
            raise ValueError(f"{role} does not cover all 40 suite/task pairs")
        per_task = 3 if role == "calibration" else 1
        if any(
            sum(row["suite"] == suite and row["task"] == task for row in rows) != per_task
            for suite, task in tasks
        ):
            raise ValueError(f"{role} per-task selection differs")
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    bundle_sha = digest(args.bundle / "manifest.json")
    outputs = {}
    args.out.mkdir(parents=True, exist_ok=False)
    exclusion_record = {
        "roots": [str(path.resolve()) for path in args.exclude_root],
        "semantic_count": len(excluded),
        "semantic_sha256": sorted(excluded),
    }
    for role in ("calibration", "validation"):
        value = {
            "format": "pi05-prefix-fp8-native-cohort-v2",
            "scope": f"pi05-prefix-fp8-{role}",
            "split": role,
            "created_at_utc8": timestamp,
            "bundle_manifest_sha256": bundle_sha,
            "semantic_definition": "sha256 tagged base/wrist uint8 bytes + exact token ids + token mask",
            "disjoint_from_parity_replay_and_other_split": True,
            "excluded": exclusion_record,
            "samples": records[role],
            "quality_claim": False,
        }
        target = args.out / f"{role}-manifest.json"
        target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        outputs[role] = {
            "file": str(target),
            "sha256": digest(target),
            "samples": len(records[role]),
        }
    report = {
        "timestamp_utc8": timestamp,
        "scope": "pi05-prefix-fp8-native-cohort-validation",
        "bundle_manifest_sha256": bundle_sha,
        "capture_root": str(args.capture_root.resolve()),
        "outputs": outputs,
        "excluded_semantics": len(excluded),
        "all_semantically_disjoint": True,
        "quality_claim": False,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--exclude-root", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), indent=2))
