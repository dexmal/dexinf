"""Build exact prepared-input fixtures, then run the same-process Rust model."""

from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from dexinf.artifacts import hash_file as sha256


def load_probe_candidate(bundle: Path) -> dict:
    """The historical standalone probes do not load TRT or NVFP4 calibration."""
    from dexinf.models.pi05.candidate_bundle import verify_candidate_bundle

    if json.loads((bundle / "manifest.json").read_text()).get("kind") == "execution_bundle":
        raise ValueError("Use tools.diagnostics.pi05_rust_execution_smoke for execution bundles")
    manifest = verify_candidate_bundle(bundle)
    stage = json.loads((bundle / "native/build-manifest.json").read_text())
    if stage.get("precision", "bf16") != "bf16":
        raise ValueError(
            "Standalone Rust probes require BF16; Thor FP8 needs verified TRT/calibration "
            "through tools.diagnostics.pi05_rust_execution_smoke"
        )
    return manifest


def run(bundle: Path, probe: Path, observations: list[Path], noise: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    manifest = load_probe_candidate(bundle)
    import torch
    from dexinf.models.pi05.reference import upstream_observation
    from tools.scripts.pi05_candidate_native_server import Pi05CandidateNative
    from tools.scripts.pi05_candidate_dead_output_action_parity import _request

    out.mkdir(parents=True)
    backend = Pi05CandidateNative(
        bundle / "model",
        bundle / "vision/pi05-vision.ts",
        bundle / "vision/report.json",
        bundle / "native",
        device="cuda:0",
        noise_path=noise,
        prefix_execution="device_kv",
        expert_execution="full_graph",
    )
    cases = []
    captured = []
    original = backend.frontend.output

    def capture(value):
        captured.append(np.asarray(value).copy())
        return original(value)

    backend.frontend.output = capture
    try:
        for index, observation in enumerate(observations):
            target = out / f"case{index}"
            target.mkdir()
            request = _request(observation)
            inputs = backend.frontend.model_inputs(
                backend.frontend.input(upstream_observation(request)), device="cuda:0"
            )
            images, image_masks, tokens, masks, _ = inputs
            if [bool(x.item()) for x in image_masks] != [True, True, False]:
                raise ValueError("PI0.5 image-mask contract differs")
            np.stack([x.cpu().numpy()[0] for x in images]).astype("<f4").tofile(
                target / "images.f32"
            )
            tokens.cpu().numpy().astype("<i4").tofile(target / "tokens.i32")
            masks.cpu().numpy().astype("u1").tofile(target / "mask.u8")
            backend.noise.astype("<f4").tofile(target / "noise.f32")
            captured.clear()
            actions = np.asarray(backend.infer(request)["actions"], dtype=np.float32)
            if len(captured) != 1 or captured[0].shape != (10, 32):
                raise ValueError("PI0.5 normalized capture differs")
            captured[0].astype("<f4").tofile(target / "expected.f32")
            actions.astype("<f4").tofile(target / "expected-actions.f32")
            cases.append(
                {
                    "observation_sha256": sha256(observation),
                    "files": {p.name: sha256(p) for p in sorted(target.iterdir())},
                }
            )
        identity = backend.identity
    finally:
        backend.frontend.output = original
        backend.close()
    del backend, inputs, images, image_masks, tokens, masks, original
    gc.collect()
    torch.cuda.empty_cache()
    # Same process revisits A after B: exercises current KV, mask, and graph reuse.
    paths = [str(out / f"case{i}") for i in range(len(cases))]
    command = [
        str(probe),
        str(bundle / "vision/pi05-vision.ts"),
        str(bundle / "model/weights.safetensors"),
        manifest["files"]["model/weights.safetensors"]["sha256"],
        "0",
        *paths,
        paths[0],
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    (out / "native.stdout.jsonl").write_text(completed.stdout)
    (out / "native.stderr.log").write_text(completed.stderr)
    completed.check_returncode()
    rows = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != len(cases) + 1 or any(
        row["case"] != i or row["elements"] != 320 or row["fp32_mismatches"]
        for i, row in enumerate(rows)
    ):
        raise RuntimeError("Rust PI0.5 normalized action coverage/parity differs")
    linked = subprocess.check_output(["ldd", str(probe)], text=True)
    if "not found" in linked or "libpython" in linked:
        raise RuntimeError("Rust PI0.5 linkage differs")
    linked_paths = [
        Path(line.split("=>", 1)[1].strip().split()[0])
        for line in linked.splitlines()
        if "=> /" in line
    ]
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-rust-libtorch-prepared-model-parity",
        "command": command,
        "probe_sha256": sha256(probe),
        "script_sha256": sha256(Path(__file__).resolve()),
        "linked_library_sha256": {str(p): sha256(p) for p in linked_paths if "pi05" in p.name},
        "bundle_content_sha256": manifest["content_sha256"],
        "candidate_runtime_identity": identity,
        "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "cases": cases,
        "results": rows,
        "all_fp32_equal": True,
        "no_libpython_dependency": True,
        "limitations": "Prepared CPU images/tokens/fixed noise to normalized actions. Full same-process Rust/C++ model, not yet shared factory/HTTP or closed-loop quality. Short probe latencies are diagnostic only.",
    }
    (out / "parity.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--observation", type=Path, action="append", required=True)
    parser.add_argument("--noise", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(run(args.bundle, args.probe, args.observation, args.noise, args.out), indent=2)
    )
