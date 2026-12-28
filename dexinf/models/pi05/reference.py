"""dexinf HTTP contract over the official openpi PI0.5 LIBERO policy.

This is a correctness reference for model-family validation. It runs the
upstream JAX/PyTorch policy, not the optimized dexinf native runtime.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from dexinf.artifacts import ArtifactError, canonical_digest
from dexinf.models import resolve_model
from dexinf.models.pi05.upstream import verify_lerobot, verify_tokenizer, verify_upstream

CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
MAX_BODY = 8 * 1024 * 1024


def reference_identity(
    model_sha: str, source_sha: str, lerobot_sha: str, tokenizer_sha: str, noise_sha: str | None
) -> str:
    return canonical_digest(
        {
            "runtime": "openpi-reference",
            "model": model_sha,
            "source": source_sha,
            "lerobot": lerobot_sha,
            "tokenizer": tokenizer_sha,
            "steps": 10,
            "fixed_noise_sha256": noise_sha,
        }
    )


def runtime_environment(jax, jaxlib) -> dict:
    """Report the numerical stack separately from checkpoint/source identity."""
    devices = jax.local_devices()
    config = jax.config
    return {
        "backend": "jax",
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "default_backend": jax.default_backend(),
        "jax_default_matmul_precision": str(config.jax_default_matmul_precision),
        "jax_enable_x64": bool(config.jax_enable_x64),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": [
            {
                "platform": getattr(device, "platform", "unknown"),
                "kind": getattr(device, "device_kind", "unknown"),
                "platform_version": getattr(device, "platform_version", "unknown"),
            }
            for device in devices
        ],
        "response_action_dtype": "float32",
    }


def decode_image(value: dict) -> np.ndarray:
    if not isinstance(value, dict) or value.get("encoding") not in {"png", "jpeg"}:
        raise ValueError("PI0.5 images must use PNG or JPEG encoding")
    try:
        encoded = value["data"]
        if not isinstance(encoded, str):
            raise ValueError("Image data must be base64 text")
        binary = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(binary)) as image:
            if image.mode != "RGB" or image.size != (224, 224):
                raise ValueError("PI0.5 LIBERO expects 224x224 RGB images")
            image.load()
            return np.asarray(image).copy()
    except (OSError, KeyError, binascii.Error) as error:
        raise ValueError("Invalid encoded image") from error


def upstream_observation(request: dict) -> dict:
    if not isinstance(request, dict) or request.get("schema_version") != 1:
        raise ValueError("Unsupported inference request")
    instruction = request.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Instruction must be nonempty")
    images = request.get("images")
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError("PI0.5 LIBERO requires agentview and wrist images")
    try:
        # The official LIBERO client passes float64 NumPy state before the
        # openpi normalization transforms; preserve that rounding boundary.
        state = np.asarray(request["state"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid PI0.5 state") from error
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("PI0.5 LIBERO requires eight finite state values")
    return {
        "observation/image": decode_image(images[CAMERAS[0]]),
        "observation/wrist_image": decode_image(images[CAMERAS[1]]),
        "observation/state": state,
        "prompt": instruction,
    }


class Reference:
    def __init__(self, checkpoint: Path, *, fixed_noise: Path | None = None):
        import jax
        import jaxlib
        from openpi.policies import policy_config
        from openpi.training import config as training_config
        import lerobot

        source = resolve_model(checkpoint)
        if source.model_id != "pi05-libero":
            raise ArtifactError("Reference server only supports pi05-libero")
        source_sha = verify_upstream(
            Path(training_config.__file__).resolve().parents[3], source.definition
        )
        lerobot_sha = verify_lerobot(Path(lerobot.__file__).resolve().parents[1])
        tokenizer_sha = verify_tokenizer()
        self.noise = None
        if fixed_noise is not None:
            self.noise = np.load(fixed_noise, allow_pickle=False)
            if (
                self.noise.shape != (10, 32)
                or self.noise.dtype != np.float32
                or not np.isfinite(self.noise).all()
            ):
                raise ValueError("Fixed noise must be a finite float32 (10,32) array")
        noise_sha = (
            hashlib.sha256(self.noise.tobytes()).hexdigest() if self.noise is not None else None
        )
        self.identity = reference_identity(
            source.identity["model_sha256"], source_sha, lerobot_sha, tokenizer_sha, noise_sha
        )
        self.policy = policy_config.create_trained_policy(
            training_config.get_config("pi05_libero"), source.path, sample_kwargs={"num_steps": 10}
        )
        self.lock = threading.Lock()
        self.capabilities = {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "family": "pi05",
            "variant": "base",
            "cameras": list(CAMERAS),
            "state_dim": 8,
            "action_dim": 7,
            "chunk_size": 10,
            "batch_size": 1,
            "bundle_sha256": self.identity,
            "candidate": True,
            "runtime": "openpi-reference",
            "sampling_steps": 10,
            "noise_mode": "fixed" if noise_sha else "sampled",
            "fixed_noise_sha256": noise_sha,
            "runtime_environment": runtime_environment(jax, jaxlib),
        }

    def infer(self, request: dict) -> dict:
        if not isinstance(request, dict):
            raise ValueError("Inference request must be an object")
        if request.get("expected_bundle_sha256") not in (None, self.identity):
            raise ValueError("Reference runtime identity mismatch")
        observation = upstream_observation(request)
        start = time.perf_counter()
        with self.lock:
            output = self.policy.infer(observation, noise=self.noise)
        elapsed = (time.perf_counter() - start) * 1000
        actions = np.asarray(output["actions"], dtype=np.float32)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise RuntimeError("openpi returned invalid PI0.5 actions")
        return {
            "schema_version": 1,
            "model_id": "pi05-libero",
            "bundle_sha256": self.identity,
            "actions": actions.tolist(),
            "shape": [10, 7],
            "timings": {"policy_wall_ms": elapsed},
            "request_id": request.get("request_id"),
        }


def serve(reference: Reference, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status: int, value: dict) -> None:
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/model":
                self.send_json(200, reference.capabilities)
            elif self.path == "/health":
                self.send_json(200, {"status": "ready"})
            else:
                self.send_json(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if self.path != "/v1/infer":
                return self.send_json(404, {"error": "unknown endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 2 or length > MAX_BODY:
                    raise ValueError("Invalid request length")
                request = json.loads(self.rfile.read(length))
                response = reference.infer(request)
            except (ValueError, KeyError, TypeError) as error:
                return self.send_json(400, {"error": str(error)})
            except Exception:
                logging.exception("PI0.5 reference inference failed")
                return self.send_json(500, {"error": "reference inference failed"})
            self.send_json(200, response)

    ThreadingHTTPServer((host, port), Handler).serve_forever()
