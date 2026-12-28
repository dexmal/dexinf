"""Bind a native DM1 HTTP replay and an original direct-engine reference to a bundle."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from dexinf.artifacts import hash_file, load_bundle, read_json, write_json
from dexinf.models.dm1.checkpoint import CHECKPOINTS
from dexinf.models.dm1.parity import (
    direct_identity,
    reference_sources,
    require_hardware,
    validate_parity,
)
from tools import benchmark_dm1 as bench

LIBRARY = "runtime/lib/libdexinf_dm1.so"


def _model(manifest, digest):
    model_id = manifest.get("model_id")
    release = CHECKPOINTS.get(model_id)
    if manifest["family"] != "dm1" or release is None:
        raise ValueError("Expected a DM1 bundle with a pinned checkpoint")
    if manifest.get("runtime", {}).get("library") != LIBRARY:
        raise ValueError("Expected a native DM1 bundle with an inventoried runtime library")
    cot = manifest["contract"]["enable_cot"]
    cfg = manifest["runtime_config"]
    weights, tp = cfg["model_safetensors_sha256"], cfg["tp_size"]
    if weights != release["weights_sha256"]:
        raise ValueError("DM1 bundle weights differ from the pinned checkpoint")
    model = {
        "model_id": model_id,
        "bundle_sha256": digest,
        "backend": "native",
        "model_safetensors_sha256": weights,
        "enable_cot": cot,
        "tp_size": tp,
        "target": manifest["target"]["name"],
        "engine_profile": {"mode": "cot" if cot else "nocot", "tp": tp},
        "engine_sha": manifest["files"][LIBRARY]["sha256"],
    }
    bench.service_profile(model)
    return model


def _verify_engine(root, model, direct):
    """Require the measured engine tree and the component hashes logged at inference."""
    tp = model["tp_size"]
    mode = model["engine_profile"]["mode"]
    components = reference_sources(root)
    if any(row.get("component_sha") != components for row in direct):
        raise ValueError("Direct replay lacks matching engine components")
    return direct_identity(model["target"], tp, mode)


def _check_actions(response, stats):
    # Reproduce the direct engine's FP32 PiperX transform independently of the Rust adapter.
    normalized = np.asarray(response["normalized"], dtype="<f4")
    low, high = (np.asarray(stats[name], dtype="<f4") for name in ("min", "max"))
    if low.shape != (64,) or high.shape != (64,) or not np.all(low <= high):
        raise ValueError("Expected 64 DM1 action bounds")
    expected = (normalized + 1.0) * 0.5 * (high - low) + low
    expected[:, [13, 27]] = np.clip(normalized[:, [13, 27]], low[[13, 27]], high[[13, 27]])
    expected[:, 63] = normalized[:, 63]
    expected[:, :7] = expected[:, 14:21] = expected[:, 28:63] = 0
    actions = np.asarray(response["actions"], dtype="<f4")
    if actions.tobytes() != expected.tobytes():
        raise ValueError("DM1 denormalized actions differ from the reference transform")
    return hashlib.sha256(actions).hexdigest()


def _check(model, replay, reference, inputs, trial, stats, reference_engine):
    direct = bench.reference_rows(reference, trial, model)
    profile = _verify_engine(reference_engine, model, direct)
    observed = bench.reference_rows(replay, 1, model, comparison=bench.NATIVE_HTTP)
    hardware = observed[0].get("hardware")
    direct_hardware = direct[0].get("hardware")
    require_hardware(hardware, direct_hardware, model["tp_size"])
    if any(row.get("hardware") != hardware for row in observed) or any(
        row.get("hardware") != direct_hardware for row in direct
    ):
        raise ValueError("DM1 hardware changed during replay")
    with replay.open() as stream:
        if sum(1 for _ in stream) != len(observed):
            raise ValueError("Expected a single 28-request HTTP replay")
    videos = {name + "-slow": bench.load_clip(inputs / name)[1] for name in bench.EPISODES}
    sessions, requests, noise = {}, [], []
    for row, ref in zip(observed, direct, strict=True):
        case, frame = ref["case"], ref["frame"]
        step, seed = frame * 6, 42 + frame
        if row.get("comparison", bench.ORIGINAL_ENGINE) != bench.ORIGINAL_ENGINE:
            raise ValueError(
                "Expected a replay against the original engine or an unannotated replay"
            )
        if (
            row.get("mismatches", []) != []
            or type(row.get("seed")) is not int
            or row["seed"] != seed
        ):
            raise ValueError(f"Failed or unseeded replay at {case}/{frame}")
        if row.get("phase") != ("cold" if frame == bench.FRAMES.start else "steady") or ref.get(
            "phase"
        ) != row.get("phase"):
            raise ValueError("Unexpected replay phase")
        response = row["response"]
        req = response["request_id"]
        match = re.fullmatch(r"dm1-([0-9a-f]{32})-" + str(step), req)
        if not match or sessions.setdefault(case, match[1]) != match[1]:
            raise ValueError("HTTP session or control step differs from the replay")
        payload = {"request_id": req, "seed": seed, "enable_cot": model["enable_cot"]}
        # Recompute both tensor and token hashes from the response, ignoring any pass flag.
        actual = bench.record(response, payload, model, row["timings"]["client_ms"])
        for key in ("noise_sha", "prompt", "tokens", "token_sha", "action_sha"):
            if actual[key] != row[key] or actual[key] != ref[key]:
                raise ValueError(f"{key} mismatch at {case}/{frame}")
        if videos[case] != row["video_sha"] or videos[case] != ref["video_sha"]:
            raise ValueError(f"Decoded RGB mismatch at {case}/{frame}")
        actions_sha = _check_actions(response, stats)
        requests.append(
            {
                "case": case,
                "frame": frame,
                "control_step": step,
                "video_sha": videos[case],
                "history_frames": list(range(frame - 80, frame, 5)),
                "prompt_tokens": actual["prompt"],
                "tokens": actual["tokens"],
                "token_sha256": actual["token_sha"],
                "normalized_sha256": actual["action_sha"],
                "actions_sha256": actions_sha,
            }
        )
        noise.append({"case": case, "frame": frame, "seed": seed, "sha256": actual["noise_sha"]})
    if len(set(sessions.values())) != len(bench.EPISODES):
        raise ValueError("Expected independent replay sessions")
    return (
        requests,
        noise,
        {
            "direct_engine_sha": direct[0]["engine_sha"],
            "direct_profile": profile,
            "hardware": hardware,
            "direct_hardware": direct_hardware,
        },
    )


def attach(
    bundle: Path,
    replay: Path,
    reference: Path,
    inputs: Path,
    reference_engine: Path,
    trial: int = 1,
):
    destination = bundle / "validation"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    paths = {"bundle": bundle / "manifest.json", "http": replay, "direct": reference}
    digests = {k: hash_file(path) for k, path in paths.items()}
    manifest = load_bundle(bundle, require_parity=False)
    try:
        model = _model(manifest, digests["bundle"])
        stats = read_json(bundle / "norm_stats.json")["norm_stats"]["action"]
        requests, noise, identity = _check(
            model, replay, reference, inputs, trial, stats, reference_engine
        )
    except (KeyError, TypeError, OverflowError) as e:
        raise ValueError("Incomplete DM1 replay evidence") from e
    with tempfile.TemporaryDirectory(dir=bundle, prefix=".validation-") as temp:
        stage = Path(temp)
        write_json(
            stage / "requests.json",
            {
                "instruction": bench.INSTRUCTION,
                "cameras": bench.CAMERAS,
                "state": [0.0] * 14,
                "enable_cot": model["enable_cot"],
                "requests": requests,
            },
        )
        write_json(stage / "noise.json", {"noise": noise})
        record = {
            "schema_version": 1,
            "kind": "fixed_input_parity",
            "status": "passed",
            "bundle_sha256": digests["bundle"],
            "source": {"model_sha256": manifest["source"]["model_sha256"]},
            "coverage": {
                "cases": len(requests),
                "stages": ["normalized_actions", "cot_tokens", "actions"],
                "request_sha256": hash_file(stage / "requests.json"),
                "noise_sha256": hash_file(stage / "noise.json"),
            },
            "evidence": {
                "comparison": bench.ORIGINAL_ENGINE,
                "backend": model["backend"],
                "target": model["target"],
                "http_sha256": digests["http"],
                "direct_sha256": digests["direct"],
                **identity,
                "trial": trial,
                "engine_sha": model["engine_sha"],
                "engine_profile": model["engine_profile"],
            },
            "quality_claim": False,
        }
        validate_parity(bundle, manifest, record, directory=stage.name)
        write_json(stage / "fixed-input.json", record)
        status = {
            "schema_version": 1,
            "bundle_sha256": digests["bundle"],
            "fixed_input": {
                "status": "passed",
                "record": "validation/fixed-input.json",
                "record_sha256": hash_file(stage / "fixed-input.json"),
            },
            "quality": {"status": "pending"},
        }
        write_json(stage / "status.json", status)
        if any(hash_file(path) != digests[k] for k, path in paths.items()):
            raise ValueError("Bundle or evidence changed during verification")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    load_bundle(bundle, require_parity=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "replay", "reference", "inputs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--reference-engine",
        type=Path,
        required=True,
        help="Clean reference engine source checkout used by replay_dm1_reference",
    )
    parser.add_argument("--trial", type=int, default=1)
    print(json.dumps(attach(**vars(parser.parse_args())), indent=2))
