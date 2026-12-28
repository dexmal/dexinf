"""Compare PI0.5 execution bundles with one identical request and fixed noise."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from dexinf.artifacts import (
    hash_file,
    load_bundle,
    runtime_command,
    runtime_environment_name,
    runtime_executable,
)


def stats(candidate: np.ndarray, control: np.ndarray) -> dict:
    difference = candidate.astype(np.float64) - control.astype(np.float64)
    return {
        "max_abs": float(np.max(np.abs(difference))),
        "mean_abs": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "float32_mismatches": int(np.count_nonzero(candidate != control)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", action="append", required=True, help="label=/absolute/execution-bundle"
    )
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    bundles = {}
    for item in args.bundle:
        label, separator, value = item.partition("=")
        if not separator or not label or label in bundles:
            raise ValueError(f"Invalid or duplicate bundle label: {item}")
        bundles[label] = Path(value).resolve(strict=True)
    if args.control not in bundles:
        raise ValueError("Control label is absent")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    lock = Path(f"/tmp/dexinf-pi05-gpu{args.gpu}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    used = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(args.gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )
    if used >= 1500:
        raise RuntimeError(f"GPU {args.gpu} is busy: {used} MiB")
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True
    ).strip()
    noise_sha256 = hash_file(args.noise)
    request_sha256 = hash_file(args.request)
    outputs = {}
    commands = {}
    for label, bundle in bundles.items():
        manifest = load_bundle(bundle, require_parity=False)
        trace = args.out / f"{label}-trace.jsonl"
        result = args.out / f"{label}-result.json"
        infer_program = bundle / runtime_executable(manifest, "infer")
        trace_env = runtime_environment_name(infer_program, "DEXINF_PI05_TRACE")
        command = [
            "docker",
            "run",
            "--rm",
            "--gpus",
            f"device={args.gpu}",
            "--ipc",
            "host",
            "-v",
            "/data:/data",
            "-e",
            f"{trace_env}={trace}",
            "--entrypoint",
            str(infer_program),
            image_id,
            "infer",
            "--bundle",
            str(bundle),
            "--candidate",
            "--request",
            str(args.request),
            "--noise-fp32",
            str(args.noise),
            "--out",
            str(result),
        ]
        commands[label] = command
        with (args.out / f"{label}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if len(rows) != 1 or rows[0].get("noise_sha256") != noise_sha256:
            raise ValueError(f"Fixed-noise trace differs: {label}")
        normalized = np.asarray(rows[0]["normalized_actions"], dtype=np.float32)
        actions = np.asarray(json.loads(result.read_text())["actions"], dtype=np.float32)
        if (
            normalized.shape != (320,)
            or actions.shape != (10, 7)
            or not np.isfinite(normalized).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid fixed-noise output: {label}")
        outputs[label] = {
            "manifest_sha256": hash_file(bundle / "manifest.json"),
            "plan": manifest["plan"],
            "normalized": normalized,
            "actions": actions,
            "normalized_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
            "actions_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
        }
    control = outputs[args.control]
    report = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-rust-fixed-noise-trt-bundle-comparison",
        "gpu": args.gpu,
        "image_id": image_id,
        "request_sha256": request_sha256,
        "noise_sha256": noise_sha256,
        "control": args.control,
        "commands": commands,
        "outputs": {
            label: {
                key: value for key, value in output.items() if key not in {"normalized", "actions"}
            }
            for label, output in outputs.items()
        },
        "errors_vs_control": {
            label: {
                "normalized_10x32": stats(output["normalized"], control["normalized"]),
                "denormalized_actions_10x7": stats(output["actions"], control["actions"]),
            }
            for label, output in outputs.items()
            if label != args.control
        },
        "all_outputs_finite": True,
        "accepted_error_threshold": None,
        "quality_claim": False,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
