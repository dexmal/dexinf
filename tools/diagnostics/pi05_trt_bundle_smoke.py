"""Fresh-load one PI0.5 execution bundle and record mapped TRT assets."""

from __future__ import annotations
import argparse, hashlib, json, subprocess, time
from pathlib import Path
import numpy as np
import requests
from dexinf.artifacts import (
    load_bundle,
    runtime_command,
    runtime_environment_name,
    runtime_executable,
)
from dexinf.client import Client


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--probe-oversize", action="store_true")
    a = p.parse_args()
    manifest = load_bundle(a.bundle, require_parity=False)
    a.out.mkdir(parents=True, exist_ok=False)
    cid, log_path = a.out / "server.cid", a.out / "server.log"
    server_program = a.bundle / runtime_executable(manifest, "server")
    trace_env = runtime_environment_name(server_program, "DEXINF_PI05_TRACE")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--cidfile",
        str(cid),
        "--gpus",
        f"device={a.gpu}",
        "--network",
        "host",
        "--ipc",
        "host",
        "-v",
        "/data:/data",
        "-e",
        f"{trace_env}={a.out / 'policy-calls.jsonl'}",
        "--entrypoint",
        str(server_program),
        a.image,
        *runtime_command(a.bundle, manifest, "serve")[1:],
        "--bundle",
        str(a.bundle),
        "--candidate",
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
    ]
    (a.out / "command.json").write_text(json.dumps(cmd) + "\n")
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if process.poll() is not None:
                    raise RuntimeError(log_path.read_text()[-4000:])
                try:
                    response = requests.get(f"http://127.0.0.1:{a.port}/v1/model", timeout=1)
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("PI0.5 server readiness timed out")
            container = cid.read_text().strip()
            inspect = json.loads(
                subprocess.check_output(["docker", "inspect", container], text=True)
            )[0]
            maps = Path(f"/proc/{inspect['State']['Pid']}/maps").read_text()
            mapped = sorted(
                {
                    line.split()[-1]
                    for line in maps.splitlines()
                    if "/" in line and ("libnvinfer" in line or "libpi05-vision-trt" in line)
                }
            )
            oversize = None
            if a.probe_oversize:
                client = Client(f"http://127.0.0.1:{a.port}", timeout=120)
                image = np.zeros((224, 224, 3), dtype=np.uint8)
                state = np.zeros(8, dtype=np.float32)
                first = client.infer(
                    instruction="open the drawer",
                    images={"agentview_image": image, "robot0_eye_in_hand_image": image},
                    state=state,
                    request_id="oversize-recovery-before",
                )
                error = None
                try:
                    client.infer(
                        instruction=" ".join(["different"] * 100),
                        images={"agentview_image": image, "robot0_eye_in_hand_image": image},
                        state=state,
                        request_id="oversize-must-reject",
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                if error is None:
                    raise ValueError("Oversize PI0.5 instruction was accepted")
                second = client.infer(
                    instruction="open the drawer",
                    images={"agentview_image": image, "robot0_eye_in_hand_image": image},
                    state=state,
                    request_id="oversize-recovery-after",
                )
                client.close()
                trace = [
                    json.loads(line)
                    for line in (a.out / "policy-calls.jsonl").read_text().splitlines()
                ]
                if (
                    [row["result"]["request_id"] for row in trace]
                    != ["oversize-recovery-before", "oversize-recovery-after"]
                    or len({row["noise_sha256"] for row in trace}) != 2
                    or first.request_id != "oversize-recovery-before"
                    or second.request_id != "oversize-recovery-after"
                ):
                    raise ValueError("Oversize rejection changed PI0.5 trace/recovery contract")
                oversize = {
                    "rejected": True,
                    "error": error,
                    "valid_calls": len(trace),
                    "unique_noise_hashes": 2,
                    "service_recovered": True,
                }
            result = {
                "bundle": str(a.bundle),
                "manifest_sha256": hashlib.sha256(
                    (a.bundle / "manifest.json").read_bytes()
                ).hexdigest(),
                "model": response.json(),
                "readiness_seconds": time.monotonic() - started,
                "container_id": container,
                "container_pid": inspect["State"]["Pid"],
                "mapped_trt": mapped,
                "oversize_probe": oversize,
            }
            (a.out / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            print(json.dumps(result, indent=2, sort_keys=True))
        finally:
            if cid.exists():
                subprocess.run(
                    ["docker", "stop", "--time", "30", cid.read_text().strip()],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=60)


if __name__ == "__main__":
    main()
