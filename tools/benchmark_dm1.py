"""Replay DM1's two PiperX clips over HTTP with lossless RGB and explicit history.

Run with python -m tools.benchmark_dm1. Each input directory (joint, eef)
contains 0000 through 0149, with front.jpg, left.jpg and right.jpg per frame.
The JSONL stores the raw response for every measured request. Use --reference
with the original direct engine JSONL. Use --native-reference with a native
HTTP replay from the same library and route for regression testing.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import requests
from PIL import Image

from dexinf import Client
from dexinf.client import _multipart_form
from dexinf.models.dm1 import parity
from dexinf.models.dm1.checkpoint import CHECKPOINTS
from dexinf.models.dm1.source import MODEL_ID, contract

WEIGHTS_SHA256 = CHECKPOINTS[MODEL_ID]["weights_sha256"]
CAMERAS = contract(True)["cameras"]
EPISODES = parity.EPISODES
INSTRUCTION = parity.INSTRUCTION
FRAMES = parity.FRAMES
TIMERS = ("model_ms", "total", "server_ms", "client_ms")
REPLAY_FIELDS = ("video_sha", "noise_sha", "prompt", "tokens", "token_sha", "action_sha")
ORIGINAL_ENGINE = parity.ORIGINAL_ENGINE
NATIVE_HTTP = "native_vs_native"


def load_clip(folder):
    """Hash all decoded frames in camera order, retaining only the 1 Hz samples."""
    video = hashlib.sha256()
    frames = []
    for i in range(150):
        views = []
        for name in ("front", "left", "right"):
            with Image.open(folder / f"{i:04d}" / f"{name}.jpg") as image:
                if image.size != (640, 480):
                    raise ValueError(f"Expected 640 x 480 images in {folder}")
                pixels = np.asarray(image.convert("RGB"))
            video.update(pixels)
            views.append(pixels)
        if i % 5 == 0:
            frames.append(views)
    return frames, video.hexdigest()


def warmup_frames():
    rng = np.random.default_rng(128)
    return [
        [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in CAMERAS] for _ in range(19)
    ]


def service_profile(model):
    target, tp, cot = model.get("target"), model.get("tp_size"), model.get("enable_cot")
    expected = {"mode": "cot" if cot else "nocot", "tp": tp}
    actual = model.get("engine_profile")
    if (
        model.get("backend") != "native"
        or not isinstance(target, str)
        or target not in parity.ROUTES
        or type(cot) is not bool
        or type(tp) is not int
        or str(tp) not in parity.ROUTES[target]
        or not isinstance(actual, dict)
        or type(actual.get("tp")) is not int
        or actual != expected
        or not _valid_sha(model.get("engine_sha"))
    ):
        raise ValueError("Expected native DM1 service metadata with the matching engine profile")
    return expected


def _valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def direct_profile(target, tp, mode):
    spec = parity.direct_engine(target, tp, mode)
    return {
        "target": target,
        **spec,
        "widths": "2,3,4,6,8,12" if tp == 8 else "2,3,4,6,8",
    }


def check_direct(row, expected):
    target = expected["target"]
    device = row.get("device")
    matches = (
        (target == "nvidia/rtx4090" and device == "NVIDIA GeForce RTX 4090")
        or (target == "nvidia/h100" and device == "NVIDIA H100 80GB HBM3")
        or (
            target == "nvidia/pro6000"
            and isinstance(device, str)
            and (device == "NVIDIA RPBZZZ6" or device.startswith("NVIDIA RTX PRO 6000 Blackwell"))
        )
    )
    if not matches:
        raise ValueError(f"Expected original reference device for {target}, got {device!r}")
    if row.get("engine_sha") != expected["engine_sha"]:
        raise ValueError("Direct reference engine_sha differs from the pinned original engine")
    if (
        type(row.get("mode")) is not int
        or row["mode"] != expected["policy"]
        or type(row.get("policy")) is not int
        or row.get("extension") != "none"
        or row.get("plan") != "sd"
        or any(
            row.get(k) != expected[k]
            for k in (
                "target",
                "route",
                "policy",
                "variant",
                "transport",
                "engine_revision",
                "source_revision",
                "profile_sha256",
                "vision",
                "widths",
            )
        )
    ):
        raise ValueError(
            "Direct reference mode or policy differs from the pinned engine components"
        )


def reference_rows(path, trial, model, *, comparison=ORIGINAL_ENGINE):
    if type(trial) is not int or trial < 1:
        raise ValueError("Expected a positive DM1 trial number")
    if comparison not in (ORIGINAL_ENGINE, NATIVE_HTTP):
        raise ValueError(f"Unsupported DM1 comparison {comparison!r}")
    route = service_profile(model)
    cot = model["enable_cot"]
    target = model["target"]
    original = (
        direct_profile(target, route["tp"], route["mode"])
        if comparison == ORIGINAL_ENGINE
        else None
    )
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected DM1 replay objects")
    if any(row.get("status") == "failed" for row in rows):
        raise ValueError("Cannot use a failed DM1 replay as parity evidence")
    selected = [
        r
        for r in rows
        if r.get("cot") is cot and type(r.get("trial", 1)) is int and r.get("trial", 1) == trial
    ]
    expected = [(name + "-slow", i) for name in EPISODES for i in FRAMES]
    if [(r.get("case"), r.get("frame")) for r in selected] != expected or any(
        type(row["frame"]) is not int for row in selected
    ):
        raise ValueError(
            "Expected one complete, ordered 28-request reference for this mode and trial"
        )
    for row in selected:
        if (
            row.get("weight_sha") != model["model_safetensors_sha256"]
            or type(row.get("tp")) is not int
            or row["tp"] != route["tp"]
        ):
            raise ValueError(
                "Reference checkpoint or tensor parallelism does not match the service"
            )
        if original is not None:
            if "response" in row or row.get("backend") == "native":
                raise ValueError("Expected an independent original engine replay")
            check_direct(row, original)
        else:
            if row.get("backend") != "native" or not isinstance(row.get("response"), dict):
                raise ValueError("Expected a native HTTP regression replay")
            if row.get("engine_sha") != model["engine_sha"]:
                raise ValueError("HTTP reference engine_sha differs from the service library")
            if (
                row.get("target") != target
                or not isinstance(row.get("engine_profile"), dict)
                or type(row["engine_profile"].get("tp")) is not int
                or row["engine_profile"] != route
            ):
                raise ValueError("HTTP reference target or engine profile differs from the service")
        if (
            any(
                not _valid_sha(row.get(key))
                for key in ("video_sha", "noise_sha", "token_sha", "action_sha")
            )
            or type(row.get("prompt")) is not int
            or row["prompt"] <= 0
            or type(row.get("tokens")) is not int
            or row["tokens"] < 0
            or bool(row["tokens"]) != cot
        ):
            raise ValueError("Expected replay hashes, prompt length and token count")
    return selected


def record(response, payload, model, client_ms):
    expected = {
        "schema_version": 1,
        "model_id": model["model_id"],
        "bundle_sha256": model["bundle_sha256"],
        "request_id": payload["request_id"],
        "execution_mode": f"piperx_{model['engine_profile']['mode']}_tp{model['tp_size']}",
        "shape": [50, 64],
    }
    for key, value in expected.items():
        if response.get(key) != value:
            raise ValueError(f"Unexpected {key} in DM1 response")
    normalized = np.asarray(response.get("normalized"), dtype="<f4")
    actions = np.asarray(response.get("actions"), dtype="<f4")
    for key, values in (("actions", actions), ("normalized", normalized)):
        if values.shape != (50, 64) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite 50 x 64 {key}")
    cot = payload["enable_cot"]
    info = response["cot"]
    ids = info["token_ids"]
    if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 2**32 for i in ids):
        raise ValueError("Invalid token IDs")
    if (
        info["enabled"] is not cot
        or bool(ids) != cot
        or info["stopped"] is not cot
        or (cot and (ids[-1] != 248046 or 248046 in ids[:-1]))
        or any(info[key] != len(ids) for key in ("token_count", "cot_tokens") if key in info)
    ):
        raise ValueError("Unexpected CoT mode or incomplete generation")
    noise = response.get("noise_sha256")
    if not _valid_sha(noise):
        raise ValueError("Missing seeded noise identity")
    prompt = info["prompt_tokens"]
    if type(prompt) is not int or prompt <= 0:
        raise ValueError("Missing or invalid prompt token count")
    timing = {**response["timings"], "client_ms": client_ms}
    if timing.get("history_slots") != 16:
        raise ValueError("DM1 did not consume all 16 history observations")
    for name in TIMERS:
        v = timing.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Missing or invalid {name}")
    return {
        "cot": cot,
        "tp": model["tp_size"],
        "backend": model["backend"],
        "target": model["target"],
        "engine_profile": model["engine_profile"],
        "engine_sha": model["engine_sha"],
        "hardware": model.get("hardware"),
        "weight_sha": model["model_safetensors_sha256"],
        "seed": payload["seed"],
        "noise_sha": noise,
        "prompt": prompt,
        "tokens": len(ids),
        "token_sha": hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest(),
        "action_sha": hashlib.sha256(normalized).hexdigest(),
        "timings": timing,
        "response": response,
    }


def infer(client, model, session, frames, step, seed, instruction):
    payload = {
        "schema_version": 1,
        "session_id": session,
        "request_id": f"{session}-{step}",
        "expected_bundle_sha256": model["bundle_sha256"],
        "diagnostics": True,
        "instruction": instruction,
        "control_step": step,
        "enable_cot": model["enable_cot"],
        "seed": seed,
        "state": [0.0] * 14,
    }
    images = dict(zip(CAMERAS, frames[-1], strict=True))
    history = {camera: [views[k] for views in frames[:-1]] for k, camera in enumerate(CAMERAS)}
    start = perf_counter()
    form = _multipart_form(payload, images, history, CAMERAS, "rgb")
    result = client._session.post(
        f"{client.url}/v1/infer",
        data=form,
        headers={"Content-Type": form.content_type},
        timeout=client.timeout,
    )
    result.raise_for_status()
    try:
        response = result.json()
        return record(response, payload, model, (perf_counter() - start) * 1000)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        raise requests.RequestException(
            f"Invalid DM1 response: {error}", response=result
        ) from error


def _failure(error):
    row = {"status": "failed", "error": str(error)}
    response = getattr(error, "response", None)
    if response is not None:
        row["http_status"] = response.status_code
        try:
            body = response.json()
            json.dumps(body, allow_nan=False)
        except ValueError:
            body = response.text
        row["response"] = body
    return row


def _still_ready(client, model):
    try:
        reply = client._session.get(f"{client.url}/ready", timeout=client.timeout)
        reply.raise_for_status()
        status = reply.json()
        return (
            isinstance(status, dict)
            and status.get("status") == "ready"
            and status.get("bundle_sha256") == model["bundle_sha256"]
        )
    except (requests.RequestException, ValueError):
        return False


def replay(client, model, inputs, output, reference, *, comparison=ORIGINAL_ENGINE):
    rows = []
    targets = iter(reference or ())

    def save(row):
        output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        output.flush()
        rows.append(row)

    for name in ("warm", *EPISODES):
        warm = name == "warm"
        case = name if warm else name + "-slow"
        frames, video = (warmup_frames(), None) if warm else load_clip(inputs / name)
        session = "dm1-" + uuid4().hex
        try:
            for n in range(16, len(frames)):
                i = n * 5
                seed = 42 if warm else 42 + i
                # Consume the matching reference even if this frame fails.
                target = next(targets) if reference and not warm else None
                try:
                    row = infer(
                        client,
                        model,
                        session,
                        frames[n - 16 : n + 1],
                        i * 6,
                        seed,
                        "Pick up the green block." if warm else INSTRUCTION,
                    )
                except requests.RequestException as error:
                    row = _failure(error)
                    row.update(request_id=f"{session}-{i * 6}", seed=seed, cot=model["enable_cot"])
                else:
                    if warm:
                        continue
                row.update(
                    case=case,
                    frame=i,
                    video_sha=video,
                    phase="warmup" if warm else "cold" if n == 16 else "steady",
                )
                failed = row.get("status") == "failed"
                if target is not None and not failed:
                    row["comparison"] = comparison
                    row["mismatches"] = [
                        field for field in REPLAY_FIELDS if row[field] != target[field]
                    ]
                save(row)
                if failed and not _still_ready(client, model):
                    return rows
        finally:
            try:
                client.reset_session(session)
            except Exception as error:  # noqa: BLE001
                # Preserve the original failed request if cleanup also fails.
                save({**_failure(error), "case": case, "phase": "reset", "session_id": session})
        if rows and rows[-1]["phase"] == "reset":
            break
    return rows


def summarize(rows):
    failures = [
        {key: row[key] for key in ("case", "frame", "phase", "http_status", "error") if key in row}
        for row in rows
        if row.get("status") == "failed"
    ]
    if failures:
        # A partial or failed run cannot produce comparable latency percentiles.
        return {
            "requests": sum(r["phase"] in ("cold", "steady") for r in rows),
            "failures": failures,
        }
    steady = [r for r in rows if r["phase"] == "steady"]
    if len(rows) != 28 or len(steady) != 26:
        raise ValueError("Incomplete DM1 replay")
    summary = {"requests": len(rows), "steady": len(steady)}
    for key in TIMERS:
        p50, p95 = np.percentile([r["timings"][key] for r in steady], [50, 95])
        summary[key] = {"p50": float(p50), "p95": float(p95)}
    if "mismatches" in rows[0]:
        summary["comparison"] = rows[0]["comparison"]
        summary["mismatches"] = [
            [r["case"], r["frame"], r["mismatches"]] for r in rows if r["mismatches"]
        ]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--mode", choices=("cot", "nocot"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--reference", type=Path, help="Original direct engine JSONL")
    references.add_argument("--native-reference", type=Path, help="Native HTTP regression JSONL")
    parser.add_argument("--trial", type=int, default=1, help="Reference trial number (default 1)")
    args = parser.parse_args()
    cot = args.mode == "cot"
    with Client(args.url) as client:
        client._session.trust_env = False
        model = client.model()
        if "flash_modes" in model:
            parser.error(
                "This fixed-input replay requires a server exposing the raw DM1 diagnostics"
            )
        release = CHECKPOINTS.get(model.get("model_id"))
        if (
            release is None
            or model.get("model_safetensors_sha256") != release["weights_sha256"]
            or model.get("enable_cot") is not cot
            or model.get("cameras") != CAMERAS
            or not model.get("multipart_diagnostics")
            or model.get("history_frames") != 16
        ):
            parser.error("Expected a pinned DM1 checkpoint with matching mode and RGB diagnostics")
        comparison = NATIVE_HTTP if args.native_reference else ORIGINAL_ENGINE
        reference = args.native_reference or args.reference
        try:
            ref = None
            if reference is None:
                service_profile(model)
            else:
                ref = reference_rows(reference, args.trial, model, comparison=comparison)
        except ValueError as error:
            parser.error(str(error))
        with args.out.open("x") as output:
            stats = summarize(
                replay(client, model, args.inputs, output, ref, comparison=comparison)
            )
    print(json.dumps(stats, indent=2))
    if stats.get("mismatches") or stats.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
