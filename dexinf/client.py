"""HTTP SDK. Images are encoded here; no model or native library is loaded."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests
from PIL import Image
from urllib3.fields import RequestField


@dataclass(frozen=True)
class InferenceResult:
    actions: np.ndarray
    model_id: str
    timings: dict
    bundle_sha256: str
    request_id: str | None = None
    noise_sha256: str | None = None
    execution_mode: str | None = None
    cot: dict | None = None


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return int(value)


def _rgb_array(value) -> np.ndarray:
    if isinstance(value, (str, Path)):
        value = Path(value).read_bytes()
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as image:
            if image.mode != "RGB":
                raise ValueError("Encoded images must contain RGB pixels")
            image.load()
            array = np.asarray(image)
    elif isinstance(value, Image.Image):
        if value.mode != "RGB":
            raise ValueError("PIL images must use RGB mode")
        array = np.asarray(value)
    else:
        array = np.asarray(value)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Images must be RGB uint8 arrays with shape (H, W, 3)")
    if not array.shape[0] or not array.shape[1]:
        raise ValueError("Images cannot be empty")
    return array


def _encode_image(value) -> dict:
    array = _rgb_array(value)
    stream = io.BytesIO()
    # Lower compression preserves every pixel while reducing control-loop CPU time.
    Image.fromarray(np.ascontiguousarray(array)).save(stream, format="PNG", compress_level=1)
    return {"encoding": "png", "data": base64.b64encode(stream.getvalue()).decode("ascii")}


def _camera_values(images, contract):
    cameras = contract["cameras"]
    aliases = contract.get("camera_aliases", {})
    if not aliases and contract.get("family") == "dm1":
        from dexinf.models.dm1 import CAMERA_ALIASES

        aliases = CAMERA_ALIASES
    if not isinstance(images, Mapping):
        raise ValueError(f"Expected images named {cameras}")
    values = {aliases.get(key, key): value for key, value in images.items()}
    if len(values) != len(images) or set(values) != set(cameras):
        raise ValueError(f"Expected images named {cameras}")
    return {name: values[name] for name in cameras}


def _history_length(views, limit):
    length = None
    for frames in views.values():
        if not isinstance(frames, (tuple, list)) and not (
            isinstance(frames, np.ndarray) and frames.ndim == 4
        ):
            raise ValueError("history_images requires a sequence of past frames per camera")
        if length is not None and len(frames) != length:
            raise ValueError("history_images must contain the same number of frames per camera")
        length = len(frames)
    if length is None or length > limit:
        raise ValueError(f"history_images accepts up to {limit} past frames per camera")
    return length


def _encode_history(images, contract):
    views = _camera_values(images, contract)
    _history_length(views, contract.get("history_frames", 16))
    return {name: [_encode_image(frame) for frame in frames] for name, frames in views.items()}


_MULTIPART_RGB_SHAPE = (480, 640, 3)
_DM1_FLASH_ID = "dm1-3view-midtrain-ecot10-6000"


def _multipart_rgb(value):
    array = _rgb_array(value)
    if array.shape != _MULTIPART_RGB_SHAPE:
        raise ValueError("Multipart images must be 640 x 480 RGB")
    return np.ascontiguousarray(array)


def _multipart_jpeg(value):
    if isinstance(value, (str, Path)):
        value = Path(value).read_bytes()
    if isinstance(value, bytes):
        with Image.open(io.BytesIO(value)) as image:
            if image.format == "JPEG":
                if image.mode != "RGB" or image.size != (640, 480):
                    raise ValueError("Multipart images must be 640 x 480 RGB")
                return value
    stream = io.BytesIO()
    Image.fromarray(_multipart_rgb(value)).save(stream, format="JPEG", quality=90)
    return stream.getvalue()


class _MultipartForm:
    """Replayable HTTP body with a known length and no joined RGB buffer."""

    def __init__(self, fields):
        boundary = uuid4().hex
        self.content_type = f"multipart/form-data; boundary={boundary}"
        delimiter = f"--{boundary}\r\n".encode("ascii")
        self._chunks = []
        for name, filename, content_type, buffers in fields:
            field = RequestField(name, None, filename=filename)
            field.make_multipart(content_type=content_type)
            self._chunks.extend((delimiter, field.render_headers().encode("utf-8")))
            self._chunks.extend(buffers)
            self._chunks.append(b"\r\n")
        self._chunks.append(f"--{boundary}--\r\n".encode("ascii"))
        self._length = sum(map(len, self._chunks))

    def __len__(self):
        return self._length

    def __iter__(self):
        return iter(self._chunks)


def _multipart_form(payload, images, history, cameras, image_encoding):
    fields = []
    for name, value in payload.items():
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value, allow_nan=False, separators=(",", ":"))
        )
        fields.append((name, None, None, (text.encode("utf-8"),)))

    if len(cameras) != 3:
        raise ValueError("DM1 multipart requires three cameras")
    if image_encoding == "rgb":
        current = [memoryview(_multipart_rgb(images[name])).cast("B") for name in cameras]
        fields.append(("rgb", "rgb.bin", "application/octet-stream", current))
        if history is not None:
            count = _history_length(history, 16)
            past = [
                memoryview(_multipart_rgb(history[name][index])).cast("B")
                for index in range(count)
                for name in cameras
            ]
            fields.append(("history_rgb", "history_rgb.bin", "application/octet-stream", past))
    elif image_encoding == "jpeg":
        if history is not None:
            raise ValueError("JPEG multipart accepts current views only")
        for name in cameras:
            fields.append((name, f"{name}.jpg", "image/jpeg", (_multipart_jpeg(images[name]),)))
    else:
        raise ValueError("Multipart image_encoding must be 'rgb' or 'jpeg'")
    return _MultipartForm(fields)


def _session_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("session_id must be a nonempty string")
    return value


class Client:
    def __init__(self, url: str, *, timeout: float = 60.0):
        if not url.startswith(("http://", "https://")):
            raise ValueError("Client URL must use http:// or https://")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._model = None

    def close(self):
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def model(self) -> dict:
        response = self._session.get(f"{self.url}/v1/model", timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        if result.get("schema_version") != 1:
            raise ValueError("Unsupported server protocol version")
        for key in (
            "model_id",
            "bundle_sha256",
            "cameras",
            "state_dim",
            "chunk_size",
            "action_dim",
        ):
            if key not in result:
                raise ValueError(f"Server model contract lacks {key}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(result["bundle_sha256"])):
            raise ValueError("Server has no valid bundle identity")
        self._model = copy.deepcopy(result)
        return copy.deepcopy(result)

    def reset_session(self, session_id: str) -> dict:
        """Clear the history and drafts for one named session."""
        return self._reset(_session_id(session_id))

    def reset_all_sessions(self) -> dict:
        """Clear every client's session on this server."""
        return self._reset(None)

    def _reset(self, session_id: str | None) -> dict:
        contract = self._model or self.model()
        if contract["model_id"] == _DM1_FLASH_ID:
            raise ValueError("Use the scoped start_episode and end_episode endpoints for DM1-Flash")
        payload = {"schema_version": 1, "expected_bundle_sha256": contract["bundle_sha256"]}
        if session_id is None:
            payload["all"] = True
        else:
            payload["session_id"] = session_id
        response = self._session.post(
            f"{self.url}/v1/reset_session", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        result = response.json()
        if (
            result.get("schema_version") != 1
            or result.get("ok") is not True
            or result.get("session_id") != session_id
            or result.get("bundle_sha256") != contract["bundle_sha256"]
        ):
            raise ValueError("Invalid session reset acknowledgement")
        return result

    def infer_dm1(
        self, *, text, states, images, transport="json", request_id=None, **options
    ) -> dict:
        """Send ordered DM1-Flash views. Omitted routing fields use server defaults."""
        if not isinstance(images, (tuple, list)) or not images:
            raise ValueError("Supply a nonempty sequence of images in model camera order")
        if "seed" in options:
            options["seed"] = _seed(options["seed"])
        payload = {"text": text, "states": np.asarray(states).tolist(), **options}
        headers = {} if request_id is None else {"X-Request-ID": request_id}
        url = f"{self.url}/v1/infer"
        if transport == "json":
            payload["images"] = [_encode_image(im)["data"] for im in images]
            response = self._session.post(url, headers=headers, json=payload, timeout=self.timeout)
        elif transport == "multipart":
            fields = {
                k: v if isinstance(v, str) else json.dumps(v, allow_nan=False)
                for k, v in payload.items()
            }
            files = []
            for index, im in enumerate(images):
                stream = io.BytesIO()
                Image.fromarray(_rgb_array(im)).save(stream, format="PNG", compress_level=1)
                files.append(("image", (f"view{index}.png", stream.getvalue(), "image/png")))
            response = self._session.post(
                url, headers=headers, data=fields, files=files, timeout=self.timeout
            )
        else:
            raise ValueError("transport must be json or multipart")
        response.raise_for_status()
        if request_id is not None and response.headers.get("X-Request-ID") != request_id:
            raise ValueError("Response request_id does not match the request")
        value = response.json()
        actions = np.asarray(value["actions"], dtype=np.float32)
        if (
            actions.ndim != 2
            or actions.shape[0] != 50
            or not actions.size
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Expected 50 finite DM1-Flash action rows")
        return value

    def infer(
        self,
        *,
        instruction: str,
        images: dict,
        state,
        request_id: str | None = None,
        session_id: str | None = None,
        obs_timestamp_s: float | None = None,
        history_images: dict | None = None,
        enable_cot: bool | None = None,
        seed: int | None = None,
        image_encoding: str = "png",
    ) -> InferenceResult:
        """Infer from current views and optional chronological, strictly past views.

        DM1-Flash uses PiperX joint input and TCP output here. For other robots,
        server defaults or multipart, use infer_dm1 with ordered images.
        Earlier DM1 accepts lossless RGB multipart for current and past views,
        and JPEG multipart for current views. PNG uses the default JSON transport.
        """
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty string")
        if request_id is not None and not isinstance(request_id, str):
            raise ValueError("request_id must be a string")
        contract = self._model or self.model()
        if contract["model_id"] == _DM1_FLASH_ID:
            if any(x is not None for x in (session_id, obs_timestamp_s, history_images)):
                raise ValueError("Use infer_dm1 with DM1-Flash history fields")
            if image_encoding != "png":
                raise ValueError("Use infer_dm1 for DM1-Flash multipart requests")
            if enable_cot is not None and not isinstance(enable_cot, bool):
                raise ValueError("enable_cot must be a boolean")
            views = _camera_values(images, contract)
            value = self.infer_dm1(
                text=instruction,
                states=state,
                images=list(views.values()),
                request_id=request_id,
                robot_type="piperx",
                output="tcp",
                state_space="joint",
                mode="cot" if enable_cot else "no_cot",
                **({"seed": seed} if seed is not None else {}),
            )
            if (value.get("model_id"), value.get("bundle_sha256")) != (
                contract["model_id"],
                contract["bundle_sha256"],
            ):
                raise ValueError("DM1-Flash model or bundle changed during inference")
            actions = np.asarray(value["actions"], dtype=np.float32)
            if actions.shape != (contract["chunk_size"], 14):
                raise ValueError("Expected 14 values per PiperX TCP action")
            return InferenceResult(
                actions,
                contract["model_id"],
                value.get("timings", {}),
                contract["bundle_sha256"],
                request_id,
                cot={"thinking": value["cot"], "answer": value.get("answer")}
                if "cot" in value
                else None,
            )
        if image_encoding not in ("png", "rgb", "jpeg"):
            raise ValueError("image_encoding must be 'png', 'rgb', or 'jpeg'")
        if image_encoding != "png":
            encodings = contract.get("multipart_encodings", ())
            if image_encoding not in encodings:
                raise ValueError(f"Model does not advertise {image_encoding} multipart")
        images = _camera_values(images, contract)
        vector = np.asarray(state, dtype=np.float64)
        if vector.shape != (contract["state_dim"],) or not np.isfinite(vector).all():
            raise ValueError(f"Expected {contract['state_dim']} finite state values")
        payload = {
            "schema_version": 1,
            "instruction": instruction,
            "expected_bundle_sha256": contract["bundle_sha256"],
            "state": vector.tolist(),
        }
        if request_id is not None:
            payload["request_id"] = request_id
        if session_id is not None:
            payload["session_id"] = _session_id(session_id)
        if obs_timestamp_s is not None:
            if (
                isinstance(obs_timestamp_s, bool)
                or not isinstance(obs_timestamp_s, Real)
                or not math.isfinite(obs_timestamp_s)
            ):
                raise ValueError("obs_timestamp_s must be a finite number")
            payload["obs_timestamp_s"] = float(obs_timestamp_s)
        if enable_cot is not None:
            if not isinstance(enable_cot, bool):
                raise ValueError("enable_cot must be a boolean")
            payload["enable_cot"] = enable_cot
        if seed is not None:
            payload["seed"] = _seed(seed)
        url = f"{self.url}/v1/infer"
        if image_encoding == "png":
            payload["images"] = {name: _encode_image(image) for name, image in images.items()}
            if history_images is not None:
                payload["history_images"] = _encode_history(history_images, contract)
            response = self._session.post(url, json=payload, timeout=self.timeout)
        else:
            history = None if history_images is None else _camera_values(history_images, contract)
            body = _multipart_form(payload, images, history, contract["cameras"], image_encoding)
            response = self._session.post(
                url, data=body, headers={"Content-Type": body.content_type}, timeout=self.timeout
            )
        response.raise_for_status()
        value = response.json()
        if value.get("schema_version") != 1 or value.get("model_id") != contract["model_id"]:
            raise ValueError("Server response has changed model identity or protocol version")
        if value.get("bundle_sha256") != contract["bundle_sha256"]:
            raise ValueError(
                "Server response belongs to another bundle; reconnect after the model restart"
            )
        shape = (contract["chunk_size"], contract["action_dim"])
        actions = np.asarray(value["actions"], dtype=np.float32)
        if (
            actions.shape != shape
            or tuple(value.get("shape", ())) != shape
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid action response; expected finite {shape}")
        if request_id is not None and value.get("request_id") != request_id:
            raise ValueError("Response request_id does not match the request")
        noise_sha256 = value.get("noise_sha256")
        if noise_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", str(noise_sha256)):
            raise ValueError("Response noise_sha256 is invalid")
        execution_mode = value.get("execution_mode")
        if execution_mode is not None and not isinstance(execution_mode, str):
            raise ValueError("Response execution_mode must be a string or null")
        cot = value.get("cot")
        if cot is not None and not isinstance(cot, dict):
            raise ValueError("Response cot must be an object or null")
        # An owned array remains valid across subsequent requests.
        return InferenceResult(
            actions.copy(),
            contract["model_id"],
            value.get("timings", {}),
            contract["bundle_sha256"],
            value.get("request_id"),
            noise_sha256,
            execution_mode,
            cot,
        )
