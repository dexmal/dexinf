"""Compare native Policy inputs and final actions with the frozen candidate."""

from __future__ import annotations
import argparse
import base64
from datetime import datetime, timedelta, timezone
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image

from dexinf.artifacts import hash_file as sha256


def run(bundle: Path, probe: Path, observations: list[Path], noise: Path, out: Path) -> dict:
    from tools.diagnostics.pi05_rust_model_parity import load_probe_candidate

    if out.exists():
        raise FileExistsError(out)
    manifest = load_probe_candidate(bundle)
    import torch
    from dexinf.models.pi05.reference import upstream_observation
    from tools.scripts.pi05_candidate_native_server import Pi05CandidateNative
    from tools.scripts.pi05_candidate_dead_output_action_parity import _request

    out.mkdir(parents=True)
    requests = [_request(path) for path in observations]
    labels = [path.stem for path in observations]
    # Deliberate texture catches JPEG rounding differences hidden by smooth scenes.
    rng = np.random.default_rng(20261013)
    texture = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    for subsampling, progressive in [(0, False), (2, False), (2, True)]:
        image = io.BytesIO()
        Image.fromarray(texture).save(
            image, format="JPEG", quality=91, subsampling=subsampling, progressive=progressive
        )
        request = json.loads(json.dumps(requests[0]))
        request["images"]["agentview_image"] = {
            "encoding": "jpeg",
            "data": base64.b64encode(image.getvalue()).decode(),
        }
        requests.append(request)
        labels.append(f"jpeg-subsampling{subsampling}-progressive{progressive}")
    requests.append(requests[0])
    labels.append("return-to-first")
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
    paths = []
    cases = []
    try:
        backend.noise.astype("<f4").tofile(out / "noise.f32")
        lut = (
            (torch.arange(256, device="cuda:0", dtype=torch.uint8).float() / 255.0 * 2.0 - 1.0)
            .cpu()
            .numpy()
        )
        lut.tofile(out / "image-lut.f32")
        for index, request in enumerate(requests):
            path = out / f"request{index}.json"
            paths.append(path)
            path.write_text(json.dumps(request) + "\n")
            transformed = backend.frontend.input(upstream_observation(request))
            images, _, tokens, mask, _ = backend.frontend.model_inputs(transformed, device="cuda:0")
            np.stack([v.cpu().numpy()[0] for v in images]).astype("<f4").tofile(
                out / f"expected{index}.images.f32"
            )
            tokens.cpu().numpy().astype("<i4").tofile(out / f"expected{index}.tokens.i32")
            mask.cpu().numpy().astype("u1").tofile(out / f"expected{index}.mask.u8")
            actions = np.asarray(backend.infer(request)["actions"], dtype=np.float32)
            actions.tofile(out / f"expected{index}.actions.f32")
            cases.append(
                {
                    "label": labels[index],
                    "request_sha256": sha256(path),
                    "expected_actions_sha256": sha256(out / f"expected{index}.actions.f32"),
                }
            )
        identity = backend.identity
    finally:
        backend.close()
    del backend, images, tokens, mask
    gc.collect()
    torch.cuda.empty_cache()
    command = [str(probe), str(bundle), str(out / "noise.f32"), *[str(path) for path in paths]]
    completed = subprocess.run(command, text=True, capture_output=True)
    (out / "native.stdout.jsonl").write_text(completed.stdout)
    (out / "native.stderr.log").write_text(completed.stderr)
    completed.check_returncode()
    rows = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != len(cases):
        raise ValueError("Policy case coverage differs")
    lut_equal = (out / "image-lut.f32").read_bytes() == Path(
        str(paths[0]) + ".image-lut.f32"
    ).read_bytes()
    checks = []
    for index, (row, path) in enumerate(zip(rows, paths, strict=True)):
        checks.append(
            {
                "case": index,
                "label": labels[index],
                "inputs": {
                    suffix: (out / f"expected{index}.{suffix}").read_bytes()
                    == Path(str(path) + "." + suffix).read_bytes()
                    for suffix in ["images.f32", "tokens.i32", "mask.u8"]
                },
            }
        )
        actions = np.asarray(row["result"]["actions"], dtype=np.float32)
        expected = np.fromfile(out / f"expected{index}.actions.f32", dtype=np.float32).reshape(
            10, 7
        )
        checks[-1].update(
            {
                "action_fp32_mismatches": int(
                    np.count_nonzero(actions.view(np.uint32) != expected.view(np.uint32))
                ),
                "action_max_abs": float(np.max(np.abs(actions - expected))),
                "timings": row["result"]["timings"],
            }
        )
    passed = lut_equal and all(
        all(c["inputs"].values()) and c["action_fp32_mismatches"] == 0 for c in checks
    )
    result = {
        "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "pi05-rust-complete-policy-fixed-parity",
        "probe_sha256": sha256(probe),
        "script_sha256": sha256(Path(__file__).resolve()),
        "command": command,
        "bundle_content_sha256": manifest["content_sha256"],
        "candidate_runtime_identity": identity,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "image_lut_all_256_equal": lut_equal,
        "cases": cases,
        "checks": checks,
        "passed": passed,
        "limitations": "Fixed-input full Policy diagnostic, not shared HTTP/quality or formal latency. Request state is unused by this profile; Rust shared request stores it as FP32.",
    }
    (out / "parity.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not passed:
        raise ValueError("Rust Policy input or action parity differs; see parity.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["bundle", "probe", "noise", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--observation", type=Path, action="append", required=True)
    args = parser.parse_args()
    print(
        json.dumps(run(args.bundle, args.probe, args.observation, args.noise, args.out), indent=2)
    )
