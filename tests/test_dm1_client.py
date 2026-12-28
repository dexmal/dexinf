import base64
import io
import json
from email.parser import BytesParser
from email.policy import default

import numpy as np
import pytest
import requests
from PIL import Image

from dexinf import Client
from dexinf.models.dm1.source import contract

MODEL_ID = "dm1-3view-120k"


@pytest.fixture
def client(monkeypatch):
    model = {
        "schema_version": 1,
        "family": "dm1",
        "model_id": MODEL_ID,
        "bundle_sha256": "a" * 64,
        **contract(True),
    }
    calls = []
    result = {"cot": {"thinking": "reach", "answer": "grasp"}}

    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def post(url, *, json, timeout):
        calls.append((url, json))
        if url.endswith("/v1/reset_session"):
            return Response(
                {
                    "schema_version": 1,
                    "ok": True,
                    "session_id": json.get("session_id"),
                    "bundle_sha256": model["bundle_sha256"],
                }
            )
        return Response(
            {
                **result,
                "schema_version": 1,
                "model_id": MODEL_ID,
                "bundle_sha256": model["bundle_sha256"],
                "request_id": json.get("request_id"),
                "actions": np.zeros((50, 64), dtype=np.float32).tolist(),
                "shape": [50, 64],
            }
        )

    api = Client("http://localhost:8000")
    monkeypatch.setattr(api._session, "get", lambda *a, **kw: Response(model))
    monkeypatch.setattr(api._session, "post", post)
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    return api, calls, result, {alias: image for alias in model["camera_aliases"]}


def test_history_client_preserves_order_and_resets_one_session(client):
    api, calls, result, views = client
    past = {name: [rgb + 12, rgb + 34] for name, rgb in views.items()}
    chunk = api.infer(
        instruction="reach",
        images=views,
        state=[0] * 14,
        session_id="episode-A",
        request_id="observation-2",
        obs_timestamp_s=12.125,
        history_images=past,
        enable_cot=False,
    )
    url, payload = calls[0]
    assert url.endswith("/v1/infer")
    assert payload["obs_timestamp_s"] == 12.125
    assert payload["enable_cot"] is False
    assert payload["session_id"] == "episode-A"
    assert (
        list(payload["history_images"])
        == list(payload["images"])
        == ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]
    )
    history = payload["history_images"]["head_camera_rgb"]
    for image, expected in zip(history, [12, 34], strict=True):
        with Image.open(io.BytesIO(base64.b64decode(image["data"]))) as frame:
            assert np.all(np.asarray(frame) == expected)
    assert chunk.actions.dtype == np.float32 and chunk.actions.shape == (50, 64)
    assert chunk.cot == result["cot"]
    assert api.reset_session("episode-A")["session_id"] == "episode-A"
    assert calls[-1] == (
        "http://localhost:8000/v1/reset_session",
        {"schema_version": 1, "session_id": "episode-A", "expected_bundle_sha256": "a" * 64},
    )
    assert "all" not in calls[-1][1]


def test_reset_requires_an_explicit_scope(client):
    api, calls, *_ = client
    with pytest.raises(TypeError):
        api.reset_session()
    for invalid in (None, "", " ", False):
        with pytest.raises(ValueError, match="session_id"):
            api.reset_session(invalid)
    assert not calls
    assert api.reset_all_sessions()["session_id"] is None
    assert calls == [
        (
            "http://localhost:8000/v1/reset_session",
            {"schema_version": 1, "all": True, "expected_bundle_sha256": "a" * 64},
        )
    ]


@pytest.mark.parametrize(
    "option",
    [
        {"obs_timestamp_s": np.nan},
        {"obs_timestamp_s": False},
        {"session_id": " "},
        {"enable_cot": 1},
    ],
)
def test_invalid_optional_inference_fields(client, option):
    api, calls, _, views = client
    with pytest.raises(ValueError):
        api.infer(instruction="reach", images=views, state=[0] * 14, **option)
    assert not calls


def test_legacy_request_omits_optional_fields_and_rejects_bad_cot(client):
    api, calls, result, views = client
    # Native model metadata may advertise just the canonical names and family.
    api.model()
    api._model.pop("camera_aliases")
    result.clear()
    assert api.infer(instruction="reach", images=views, state=[0] * 14).cot is None
    assert set(calls[0][1]) == {
        "schema_version",
        "instruction",
        "expected_bundle_sha256",
        "images",
        "state",
    }
    result["cot"] = []
    with pytest.raises(ValueError, match="cot must be an object"):
        api.infer(instruction="reach", images=views, state=[0] * 14)


def test_invalid_camera_history_is_rejected_before_post(client):
    api, calls, _, views = client
    history = {name: [] for name in views}
    history["front"] = [views["front"]]
    with pytest.raises(ValueError, match="same number"):
        api.infer(instruction="reach", images=views, state=[0] * 14, history_images=history)
    with pytest.raises(ValueError, match="up to 16"):
        api.infer(
            instruction="reach",
            images=views,
            state=[0] * 14,
            history_images={k: [v] * 17 for k, v in views.items()},
        )
    with pytest.raises(ValueError, match="images named"):
        api.infer(
            instruction="reach", images={**views, "head_camera_rgb": views["front"]}, state=[0] * 14
        )
    assert not calls


def test_raw_multipart_preserves_pixels_and_explicit_empty_history(client, monkeypatch):
    api, calls, _, _ = client
    model = api.model()
    api._model["multipart_encodings"] = ["rgb", "jpeg"]
    cameras = model["cameras"]
    current = {
        name: np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)[:, ::-1] + index
        for index, name in enumerate(cameras)
    }
    past = {name: [image + 20, image + 40] for name, image in current.items()}
    forms = []

    def read_form(url, *, data, headers, timeout):
        prepared = requests.Request("POST", url, data=data, headers=headers).prepare()
        wire = b"".join(prepared.body)
        assert len(wire) == int(prepared.headers["Content-Length"])
        assert "Transfer-Encoding" not in prepared.headers
        content_type = prepared.headers["Content-Type"].encode()
        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type + b"\r\n\r\n" + wire
        )
        fields = {
            part.get_param("name", header="content-disposition"): part
            for part in message.iter_parts()
        }
        forms.append(fields)
        payload = {"request_id": fields["request_id"].get_payload(decode=True).decode()}
        return monkeypatch_post(url, json=payload, timeout=timeout)

    monkeypatch_post = api._session.post
    monkeypatch.setattr(api._session, "post", read_form)
    for history in (past, {name: [] for name in cameras}, None):
        result = api.infer(
            instruction="reach",
            images=current,
            state=[0] * 14,
            history_images=history,
            session_id="episode",
            request_id="obs",
            obs_timestamp_s=1.25,
            seed=np.uint64(17),
            enable_cot=False,
            image_encoding="rgb",
        )
        assert result.request_id == "obs"
    full, empty, stateful = forms
    assert full["rgb"].get_content_type() == "application/octet-stream"
    assert full["rgb"].get_payload(decode=True) == b"".join(
        current[name].tobytes() for name in cameras
    )
    assert full["history_rgb"].get_payload(decode=True) == b"".join(
        past[name][step].tobytes() for step in range(2) for name in cameras
    )
    assert json.loads(full["seed"].get_payload(decode=True)) == 17
    assert json.loads(full["obs_timestamp_s"].get_payload(decode=True)) == 1.25
    assert json.loads(full["enable_cot"].get_payload(decode=True)) is False
    assert empty["history_rgb"].get_payload(decode=True) == b""
    assert "history_rgb" not in stateful
    assert len(calls) == 3


def test_jpeg_multipart_uses_existing_jpeg_and_validates_history(client, monkeypatch):
    api, calls, _, _ = client
    model = api.model()
    api._model["multipart_encodings"] = ["rgb", "jpeg"]
    cameras = model["cameras"]
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="JPEG", quality=85)
    jpeg = stream.getvalue()
    images = dict(zip(cameras, [jpeg, image, image], strict=True))
    monkeypatch_post = api._session.post

    def post(url, *, data, headers, timeout):
        # Passing camera JPEG bytes avoids a second lossy round trip.
        chunks = list(data)
        assert any(chunk is jpeg for chunk in chunks)
        assert sum(bytes(chunk).startswith(b"\xff\xd8\xff") for chunk in chunks) == 3
        return monkeypatch_post(url, json={}, timeout=timeout)

    monkeypatch.setattr(api._session, "post", post)
    api.infer(instruction="reach", images=images, state=[0] * 14, image_encoding="jpeg")
    with pytest.raises(ValueError, match="current views only"):
        api.infer(
            instruction="reach",
            images=images,
            state=[0] * 14,
            history_images={name: [] for name in cameras},
            image_encoding="jpeg",
        )
    assert len(calls) == 1


@pytest.mark.parametrize("transport", ["json", "multipart"])
def test_flash_body_client(client, monkeypatch, transport):
    api, calls, _, images = client
    image = next(iter(images.values()))

    class Response:
        headers = {"X-Request-ID": "trial"}

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "actions": [[0.0] * 14] * 50,
                "model_id": "dm1-3view-midtrain-ecot10-6000",
                "bundle_sha256": "a" * 64,
            }

    def capture(url, **kwargs):
        assert url.endswith("/v1/infer")
        assert kwargs["headers"]["X-Request-ID"] == "trial"
        calls.append(kwargs)
        return Response()

    monkeypatch.setattr(api._session, "post", capture)
    result = api.infer_dm1(
        text="pick",
        states=np.zeros(14),
        images=[image] * 3,
        transport=transport,
        mode="no_cot",
        robot_type="piperx",
        output="tcp",
        request_id="trial",
    )
    assert len(result["actions"]) == 50
    if transport == "json":
        assert calls[-1]["json"]["images"][0].startswith("iVBOR")
        assert calls[-1]["json"]["robot_type"] == "piperx"
    else:
        assert [k for k, _ in calls[-1]["files"]] == ["image"] * 3
        assert calls[-1]["data"]["output"] == "tcp"
    api.model()
    api._model["model_id"] = Response().json()["model_id"]
    result = api.infer(instruction="pick", images=images, state=[0] * 14, request_id="trial")
    assert result.actions.shape == (50, 14)


@pytest.mark.parametrize("seed", [True, 1.9, "123", -1, 2**64])
def test_flash_seed_is_unsigned_integer(client, seed):
    api, calls, _, images = client
    api.model()
    api._model["model_id"] = "dm1-3view-midtrain-ecot10-6000"
    with pytest.raises(ValueError, match="unsigned"):
        api.infer(instruction="pick", images=images, state=[0] * 14, seed=seed)
    assert not calls
