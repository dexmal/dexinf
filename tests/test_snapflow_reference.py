"""Reference wire contract and real tiny-DM05 fixed-input one-step tests."""

import base64
import copy
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import threading

import numpy as np
from PIL import Image
import pytest

from tools.scripts.eval.serve_snapflow_reference import (
    ReferencePolicy,
    create_app,
    split_multipart,
)


def _png(color):
    buffer = BytesIO()
    Image.new("RGB", (19, 11), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _wire(count=1, *, batched=False, bad_second=False):
    boundary = "test-boundary"
    chunks = []

    def field(name, value, filename=None):
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        chunks.extend([f"--{boundary}\r\n{disposition}\r\n\r\n".encode(), value, b"\r\n"])

    if batched:
        field("batch_size", str(count).encode())
    for index in range(count):
        field("text", f"task-{index}".encode())
        state = [2.0, -2.0] + [0.0] * (11 if bad_second and index == 1 else 12)
        field("states", json.dumps(state).encode())
        for camera, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
            field("image", _png(color), f"{camera}.png")
    chunks.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def test_transport_keeps_item_camera_and_raw_rgb_order():
    content_type, body = _wire(2, batched=True)
    batched, items = split_multipart(content_type, body)
    assert batched and [item["text"] for item in items] == ["task-0", "task-1"]
    for item in items:
        assert [Image.open(value).getpixel((0, 0)) for value in item["images"]] == [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
        ]
        assert len(json.loads(item["states"])) == 14


@pytest.mark.parametrize("kind", ["bad_type", "batch_mismatch", "too_large_batch", "wrong_file"])
def test_bad_transport_fails_before_policy(kind):
    content_type, body = _wire(2, batched=True)
    if kind == "bad_type":
        content_type = "application/json"
    elif kind == "batch_mismatch":
        body = body.replace(b'"batch_size"\r\n\r\n2', b'"batch_size"\r\n\r\n1')
    elif kind == "too_large_batch":
        body = body.replace(b'"batch_size"\r\n\r\n2', b'"batch_size"\r\n\r\n5')
    else:
        body = body.replace(b'name="image"', b'name="history_images"', 1)
    with pytest.raises(ValueError):
        split_multipart(content_type, body)


class TinyProcessor:
    """A finite-vocabulary processor fixture; actual OpenDM transforms wrap it."""

    def __init__(self):
        self.tokenizer = self
        self.messages = []
        self.inputs = []

    def convert_tokens_to_ids(self, token):
        return 0

    def apply_chat_template(self, messages, **kwargs):
        import torch

        self.messages.append(copy.deepcopy(messages))
        content = messages[0]["content"]
        images = [part["image"] for part in content if part["type"] == "image"]
        ids = torch.tensor([[2] + [3] * (4 * len(images)) + [1]])
        pixels = torch.stack(
            [
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 127.5 - 1
                for image in images
            ]
        )
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "token_type_ids": torch.tensor([[0] + [1] * (4 * len(images)) + [0]]),
            "pixel_values": pixels,
        }
        self.inputs.append({key: value.clone() for key, value in inputs.items()})
        return inputs


def _student(tmp_path, assets=None):
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from test_snapflow_dm05 import _adapter, _batch, _source
    from dexinf.artifacts import file_record, write_json
    from dexinf.distill.method import DistillationModule

    adapter = _adapter("dm05-robotwin2")
    loss = DistillationModule(adapter, adapter.recipe)(_batch("dm05-robotwin2")).loss
    loss.backward()
    optimizer = torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad), lr=1e-3)
    optimizer.step()
    source = _source(adapter, tmp_path / "source")
    write_json(
        source.path / "norm_stats.json",
        {
            "norm_stats": {
                "state": {
                    "q01": [-1.0] * 14,
                    "q99": [1.0] * 14,
                    "mean": [0.0] * 14,
                    "std": [1.0] * 14,
                },
                "action": {
                    "q01": [-2.0] * 14,
                    "q99": [2.0] * 14,
                    "mean": [0.0] * 14,
                    "std": [1.0] * 14,
                },
            }
        },
    )
    source.identity["files"]["norm_stats.json"] = file_record(source.path / "norm_stats.json")
    if assets is not None:
        for name in (
            "norm_stats.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
        ):
            shutil.copyfile(assets / name, source.path / name)
            source.identity["files"][name] = file_record(source.path / name)
    source.identity["files"]["model.safetensors"] = {
        "sha256": "a" * 64,
        "size_bytes": 1,
    }
    return adapter.export(tmp_path / "student", source=source, step=1, data_digest="tiny")


@pytest.fixture
def reference(tmp_path, monkeypatch):
    package = _student(tmp_path)
    from transformers import AutoProcessor

    processor = TinyProcessor()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: processor)
    # The production factory really calls load_student and reloads all weights.
    return ReferencePolicy.load(package, device="cpu", seed=42), processor


def test_optional_public_processor_matches_official_initializer(tmp_path, monkeypatch):
    assets = os.environ.get("DEXINF_TEST_ROBOTWIN_ASSETS")
    request_dir = os.environ.get("DEXINF_TEST_ROBOTWIN_REQUEST")
    if not assets or not request_dir:
        pytest.skip(
            "Set public processor assets and a real RoboTwin request directory for frontend parity"
        )
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendm")
    from opendm.exp.dm05_exp import DM05InferenceConfig

    # The optional probe never executes the public 5B model or requires a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    package = _student(tmp_path, Path(assets))
    ref = ReferencePolicy.load(package, device="cpu", seed=42)
    official = DM05InferenceConfig(
        backend="default",
        output_action_dim=14,
        image_prompts=list(ref.config.image_prompts),
        clip_to_bounds=True,
    )
    official.default_robot_type = ref.config.default_robot_type
    official.default_state_desc = ref.config.default_state_desc
    official._initialize(
        ref.adapter.model,
        str(package),
        str(package / "norm_stats.json"),
        256,
        1024,
        False,
        add_state=True,
        is_history=False,
    )
    request_dir = Path(request_dir)
    payload = json.loads((request_dir / "request.json").read_text())

    def prepare_kwargs():
        return {
            "text": payload["text"],
            "states": payload["states"],
            "robot_type": None,
            "images": [BytesIO((request_dir / path).read_bytes()) for path in payload["images"]],
        }

    actual = ref.input_transform(ref.prepare(**prepare_kwargs()))
    expected = official.input_transform(official._prepare_model_input(**prepare_kwargs()))
    for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values"):
        assert actual[key].dtype == expected[key].dtype
        assert torch.equal(actual[key], expected[key]), key
    assert actual["pixel_values"].shape == (3, 3, 448, 448)
    assert actual["input_ids"].shape[1] <= 1024


def test_real_single_step_matches_prepared_tensor_api_and_public_denormalization(
    reference,
):
    import torch

    ref, processor = reference
    _, items = split_multipart(*_wire())
    data = ref.prepare(**items[0])
    before = torch.get_rng_state().clone()
    noise = torch.ones(1, 50, 32)
    actual, elapsed = ref.predict(data, initial_noise=noise)
    tensor_inputs = processor.inputs[-1]
    mask = torch.zeros(1, 1, 32, dtype=torch.bool)
    mask[..., :14] = True
    normalized = ref.adapter.inference_action(
        initial_noise=noise, action_mask=mask, **tensor_inputs
    )
    expected = (normalized.float().numpy()[0, :, :14] + 1) / 2 * (4 + 1e-6) - 2
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (50, 14) and elapsed >= 0
    assert torch.equal(before, torch.get_rng_state())
    content = processor.messages[-1][0]["content"]
    text = "".join(part["text"] for part in content if part["type"] == "text")
    assert "Robot: Aloha RoboTwin2" in text and "Overall speed: 0.5" in text
    assert "Head image:" in text and "Left wrist image:" in text and "Right wrist image:" in text
    assert "States: 254 0 " in text  # Public epsilon and 256-bin floor, no rounding rewrite.
    pixels = tensor_inputs["pixel_values"]
    assert tuple(pixels.shape) == (3, 3, 448, 448)
    assert pixels[0, 0, 224, 224] == 1 and pixels[0, 2, 224, 224] == -1
    assert pixels[2, 2, 224, 224] == 1 and pixels[2, 0, 224, 224] == -1
    np.testing.assert_array_equal(data["state"], [2.0, -2.0] + [0.0] * 12)


def test_warp_batch_shapes_seed_isolation_and_preflight(reference):
    import torch

    ref, _ = reference
    client = create_app(ref).test_client()
    stream_before = ref.generator.get_state().clone()
    kind, body = _wire(2, batched=True, bad_second=True)
    assert client.post("/process_frame", data=body, content_type=kind).status_code == 400
    assert torch.equal(stream_before, ref.generator.get_state())
    kind, body = _wire(2, batched=True)
    response = client.post("/process_frame", data=body, content_type=kind)
    assert response.status_code == 200
    value = response.get_json()
    assert np.asarray(value["response"]).shape == (2, 50, 14)
    assert value["model_batch_size"] == 1 and value["transport_batch_size"] == 2
    assert not torch.equal(stream_before, ref.generator.get_state())
    kind, body = _wire()
    assert np.asarray(
        client.post("/process_frame", data=body, content_type=kind).get_json()["response"]
    ).shape == (50, 14)
    health = client.get("/health").get_json()
    assert health["backend"] == "python_snapflow_reference_evaluation_only"
    assert health["source_model_sha256"] == "f" * 64 and health["source_weights_sha256"] == "a" * 64


def test_v1_fixed_one_step_seed_is_request_local(reference):
    import torch

    ref, _ = reference
    body = {
        "observation": {
            "images": {
                str(i + 1): base64.b64encode(_png(c)).decode()
                for i, c in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255)))
            },
            "state": [0.0] * 14,
            "prompt": "pick object",
        },
        "sampling": {"num_steps": 1, "seed": 17},
    }
    client = create_app(ref).test_client()
    before = ref.generator.get_state().clone()
    first = client.post("/v1/infer", json=body)
    second = client.post("/v1/infer", json=body)
    assert first.status_code == second.status_code == 200
    assert first.get_json()["actions"] == second.get_json()["actions"]
    assert torch.equal(before, ref.generator.get_state())
    body["sampling"]["num_steps"] = 10
    assert client.post("/v1/infer", json=body).status_code == 400
    body["sampling"]["num_steps"] = 1
    body["observation"]["state"] = [0.0] * 13
    assert client.post("/v1/infer", json=body).status_code == 400


def test_concurrent_calls_serialize_before_model_invocation(reference, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import time

    ref, _ = reference
    _, items = split_multipart(*_wire())
    data = ref.prepare(**items[0])
    original = ref.adapter.inference_action
    active, maximum = 0, 0
    counter = threading.Lock()

    def observed(**kwargs):
        nonlocal active, maximum
        with counter:
            active += 1
            maximum = max(maximum, active)
        try:
            time.sleep(0.01)
            return original(**kwargs)
        finally:
            with counter:
                active -= 1

    monkeypatch.setattr(ref.adapter, "inference_action", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: ref.predict(data, seed=3)[0], range(2)))
    assert maximum == 1
    np.testing.assert_array_equal(*results)


def _public_warp_wire(count=1, *, batched=False, temperature="1.0", duplicate=False):
    """Real requests serialization, with Warp's ordered batch part convention."""
    import requests
    from urllib3.filepost import encode_multipart_formdata

    requests_parts = []
    prepared = None
    for index in range(count):
        fields = [
            ("text", f"task-{index}"),
            ("temperature", temperature),
            ("robot_type", "Aloha RoboTwin2"),
            ("states", json.dumps([0.0] * 14)),
        ]
        if duplicate:
            fields.append(("temperature", "1.0"))
        images = [("image", _png(color)) for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
        prepared = requests.Request(
            "POST", "http://example.invalid/process_frame", data=fields, files=images
        ).prepare()
        requests_parts.extend(fields)
        requests_parts.extend(
            (name, (name, data, "application/octet-stream")) for name, data in images
        )
    if not batched:
        assert count == 1
        return prepared.headers["Content-Type"], prepared.body
    body, content_type = encode_multipart_formdata([("batch_size", str(count)), *requests_parts])
    return content_type, body


class _TransportPolicy:
    """No model: verifies parser rejection happens before any stateful call."""

    def __init__(self):
        self.lock = threading.RLock()
        self.prepared = []
        self.predicted = []

    def prepare(self, **kwargs):
        assert "temperature" not in kwargs
        assert kwargs["robot_type"] == "Aloha RoboTwin2"
        self.prepared.append(kwargs)
        return kwargs

    def predict(self, item):
        self.predicted.append(item)
        return np.zeros((50, 14)), 1.0


@pytest.mark.parametrize("count,batched", [(1, False), (1, True), (4, True)])
def test_public_warp_temperature_real_multipart_single_and_batch(count, batched):
    policy = _TransportPolicy()
    content_type, body = _public_warp_wire(count, batched=batched)
    response = (
        create_app(policy)
        .test_client()
        .post("/process_frame", data=body, content_type=content_type)
    )
    assert response.status_code == 200
    assert len(policy.predicted) == count
    expected_shape = (count, 50, 14) if batched else (50, 14)
    assert np.asarray(response.json["response"]).shape == expected_shape
    assert [item["text"] for item in policy.prepared] == [f"task-{i}" for i in range(count)]
    for item in policy.prepared:
        assert [Image.open(im).getpixel((0, 0)) for im in item["images"]] == [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
        ]


@pytest.mark.parametrize(
    "temperature,duplicate",
    [
        ("0", False),
        ("0.5", False),
        ("2", False),
        ("nan", False),
        ("inf", False),
        ("-inf", False),
        ("invalid", False),
        ("1.0", True),
    ],
)
@pytest.mark.parametrize("batched", [False, True])
def test_unsupported_or_duplicate_temperature_rejected_before_policy(
    temperature, duplicate, batched
):
    policy = _TransportPolicy()
    content_type, body = _public_warp_wire(
        2 if batched else 1,
        batched=batched,
        temperature=temperature,
        duplicate=duplicate,
    )
    response = (
        create_app(policy)
        .test_client()
        .post("/process_frame", data=body, content_type=content_type)
    )
    assert response.status_code == 400
    assert not policy.prepared and not policy.predicted
