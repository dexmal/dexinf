"""CPU checks for DM1's reproducible HTTP replay and direct-engine comparisons."""

import hashlib
import io
import json

import numpy as np
import pytest

from tools import benchmark_dm1 as replay


def response():
    return {
        "schema_version": 1,
        "model_id": replay.MODEL_ID,
        "request_id": "request",
        "execution_mode": "piperx_cot_tp1",
        "bundle_sha256": "b" * 64,
        "shape": [50, 64],
        "noise_sha256": "c" * 64,
        "actions": np.ones((50, 64)).tolist(),
        "normalized": np.zeros((50, 64)).tolist(),
        "cot": {"enabled": True, "token_ids": [10, 248046], "stopped": True, "prompt_tokens": 2488},
        "timings": {"history_slots": 16, "model_ms": 7, "total": 10, "server_ms": 15},
    }


def service(target="nvidia/rtx4090", tp=1, cot=True):
    return {
        "model_id": replay.MODEL_ID,
        "bundle_sha256": "b" * 64,
        "backend": "native",
        "model_safetensors_sha256": replay.WEIGHTS_SHA256,
        "tp_size": tp,
        "enable_cot": cot,
        "target": target,
        "engine_profile": {"mode": "cot" if cot else "nocot", "tp": tp},
        "engine_sha": "d" * 64,
    }


def record(result):
    payload = {"request_id": "request", "seed": 122, "enable_cot": True}
    return replay.record(result, payload, service(), 17)


def test_reference_uses_raw_fp32_actions_and_int64_token_ids():
    row = record(response())
    for key in ("backend", "target", "engine_profile", "engine_sha"):
        assert row[key] == service()[key]
    assert row["action_sha"] == hashlib.sha256(bytes(50 * 64 * 4)).hexdigest()
    assert row["token_sha"] == hashlib.sha256(np.array([10, 248046], dtype="<i8")).hexdigest()
    assert [row["timings"][name] for name in replay.TIMERS] == [7, 10, 15, 17]


@pytest.mark.parametrize(
    "key", ["bundle_sha256", "request_id", "normalized", "noise_sha256", "execution_mode"]
)
def test_reject_missing_identity_or_raw_output(key):
    result = response()
    del result[key]
    with pytest.raises(ValueError):
        record(result)


def test_reject_incomplete_cot_or_history():
    result = response()
    result["cot"]["token_ids"].pop()
    with pytest.raises(ValueError, match="incomplete generation"):
        record(result)
    result = response()
    result["timings"]["history_slots"] = 15
    with pytest.raises(ValueError, match="16 history"):
        record(result)


def test_replay_control_steps_and_cold_frames(monkeypatch, tmp_path):
    calls, resets = [], []
    frames = list(range(30))
    monkeypatch.setattr(replay, "warmup_frames", lambda: frames[:19])
    monkeypatch.setattr(
        replay, "load_clip", lambda path: (frames, hashlib.sha256(path.name.encode()).hexdigest())
    )

    def fake_infer(client, model, session, history, step, seed, instruction):
        calls.append((session, history, step, seed, instruction))
        return {
            "timings": dict.fromkeys(replay.TIMERS, 100 if step == 480 else 1),
            "cot": False,
            "tp": 1,
            "backend": "native",
            "target": model["target"],
            "engine_sha": model["engine_sha"],
            "engine_profile": model["engine_profile"],
            "response": {},
            "weight_sha": replay.WEIGHTS_SHA256,
            "action_sha": "a" * 64,
            "token_sha": hashlib.sha256(b"").hexdigest(),
            "prompt": 2490,
            "tokens": 0,
            "noise_sha": "c" * 64,
        }

    monkeypatch.setattr(replay, "infer", fake_infer)

    class Client:
        reset_session = staticmethod(resets.append)

    output = io.StringIO()
    model = service(cot=False)
    rows = replay.replay(Client(), model, tmp_path, output, None)
    assert len(resets) == len(set(resets)) == 3
    assert [c[0] for c in calls] == [resets[0]] * 3 + [resets[1]] * 14 + [resets[2]] * 14
    assert calls[0][2:] == (480, 42, "Pick up the green block.")
    assert calls[3][1:] == (frames[:17], 480, 122, "pick up the blue block")
    assert calls[-1][1:] == (frames[-17:], 870, 187, "pick up the blue block")
    summary = replay.summarize(rows)
    assert summary["steady"] == 26
    assert summary["model_ms"] == {"p50": 1, "p95": 1}
    assert "mismatches" not in summary
    path = tmp_path / "reference.jsonl"
    path.write_text(output.getvalue())
    reference = replay.reference_rows(path, 1, model, comparison=replay.NATIVE_HTTP)
    reference[0]["action_sha"] = "bad"
    reference[-1]["token_sha"] = "bad"
    run = replay.replay(
        Client(), model, tmp_path, io.StringIO(), reference, comparison=replay.NATIVE_HTTP
    )
    assert replay.summarize(run)["comparison"] == "native_vs_native"
    assert replay.summarize(run)["mismatches"] == [
        ["joint-slow", 80, ["action_sha"]],
        ["eef-slow", 145, ["token_sha"]],
    ]
    with pytest.raises(ValueError, match="parallelism"):
        replay.reference_rows(path, 1, service(tp=2, cot=False), comparison=replay.NATIVE_HTTP)
    path.write_text("\n".join(map(json.dumps, reference[:-1])))
    with pytest.raises(ValueError, match="28-request"):
        replay.reference_rows(path, 1, model, comparison=replay.NATIVE_HTTP)


def write_reference(path, row, **last):
    rows = [
        dict(row, case=f"{name}-slow", frame=i, video_sha="1" * 64)
        for name in replay.EPISODES
        for i in replay.FRAMES
    ]
    rows[-1].update(last)
    path.write_text("\n".join(map(json.dumps, rows)))


@pytest.mark.parametrize(
    "target,device,policies",
    [
        ("nvidia/rtx4090", "NVIDIA GeForce RTX 4090", (-908, -8, -908, -908)),
        ("nvidia/pro6000", "NVIDIA RPBZZZ6", (-908, -2806, -908, -2806)),
        ("nvidia/pro6000", "NVIDIA RTX PRO 6000 Blackwell", (-908, -2806, -908, -2806)),
        ("nvidia/h100", "NVIDIA H100 80GB HBM3", (-2304, -2206, -908, -908)),
    ],
)
@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize("cot", (True, False))
def test_direct_reference_identity(tmp_path, target, device, tp, cot, policies):
    model = service(target, tp, cot)
    route = replay.direct_profile(target, tp, model["engine_profile"]["mode"])
    policy = policies[tp.bit_length() - 1] if cot else 0
    assert route["policy"] == policy
    assert route["engine_sha"] == "a2cc0735648356d9bbd3e80a5c69e0dad60282576e359cd023735a892d4b1aed"
    assert route["source_revision"] == "d61f36306373dbe7762d93f56f17382204aa31d7"
    row = {
        "weight_sha": replay.WEIGHTS_SHA256,
        "tp": tp,
        "cot": cot,
        "device": device,
        **route,
        "plan": "sd",
        "extension": "none",
        "mode": policy,
        "trial": 2,
        "noise_sha": "e" * 64,
        "prompt": 2488,
        "tokens": 2 if cot else 0,
        "token_sha": "2" * 64 if cot else hashlib.sha256(b"").hexdigest(),
        "action_sha": "3" * 64,
    }
    path = tmp_path / "direct.jsonl"
    write_reference(path, row)
    assert len(replay.reference_rows(path, 2, model)) == 28
    for key, wrong in (
        ("device", "NVIDIA GeForce RTX 4090 D"),
        ("device", None),
        ("mode", None),
        ("mode", -1508),
        ("policy", -1508),
        ("extension", "prior"),
        ("route", "unverified"),
        ("profile_sha256", "0" * 64),
        ("source_revision", "0" * 40),
        ("vision", "prestackfast"),
        ("widths", "2,3,4"),
        ("plan", "eager"),
        ("variant", "wrong"),
        ("transport", "wrong"),
        ("engine_revision", "0" * 64),
        ("engine_sha", model["engine_sha"]),
    ):
        if key in row and row[key] == wrong:
            continue
        write_reference(path, row, **{key: wrong})
        with pytest.raises(ValueError, match="device|mode or policy|engine_sha"):
            replay.reference_rows(path, 2, model)


def test_http_reference_and_service_bind_same_route(tmp_path):
    model = service()
    row = record(response())
    path = tmp_path / "http.jsonl"
    write_reference(path, row)
    assert len(replay.reference_rows(path, 1, model, comparison=replay.NATIVE_HTTP)) == 28
    with pytest.raises(ValueError, match="independent original engine"):
        replay.reference_rows(path, 1, model)
    for change in (
        {"target": "nvidia/pro6000"},
        {"engine_sha": "e" * 64},
        {"engine_profile": {**row["engine_profile"], "variant": "packet"}},
        {"backend": "python"},
    ):
        write_reference(path, row, **change)
        with pytest.raises(ValueError, match="target or engine profile|engine_sha|native HTTP"):
            replay.reference_rows(path, 1, model, comparison=replay.NATIVE_HTTP)
    for key, wrong in (
        ("mode", "nocot"),
        ("tp", True),
        ("tp", 2),
        ("variant", "packet"),
        ("policy", -908),
        ("engine_revision", "0" * 64),
    ):
        bad = {**model, "engine_profile": {**model["engine_profile"], key: wrong}}
        with pytest.raises(ValueError, match="service metadata"):
            replay.service_profile(bad)
    with pytest.raises(ValueError, match="service metadata"):
        replay.service_profile({**model, "backend": "python"})


def test_lossless_multipart_keeps_chronological_camera_order(monkeypatch):
    import dexinf.client
    from dexinf import Client

    monkeypatch.setattr(dexinf.client, "_MULTIPART_RGB_SHAPE", (1, 1, 3))
    frames = [[np.full((1, 1, 3), n * 3 + cam, np.uint8) for cam in range(3)] for n in range(17)]
    result = response()
    result["execution_mode"] = "piperx_nocot_tp1"
    result["request_id"] = "episode-480"
    result["cot"] = {"enabled": False, "token_ids": [], "stopped": False, "prompt_tokens": 2490}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return result

    def post(url, *, data, headers, timeout):
        assert url == "http://localhost:8000/v1/infer"
        assert headers["Content-Type"] == data.content_type
        chunks = list(data)
        # Three current views, then 16 past triplets from oldest to newest.
        pixels = [bytes(chunk) for chunk in chunks if isinstance(chunk, memoryview)]
        assert pixels == [bytes([i]) * 3 for i in (48, 49, 50, *range(48))]
        assert b"true" in chunks and b"false" in chunks and b"122" in chunks
        return Reply()

    with Client("http://localhost:8000") as client:
        monkeypatch.setattr(client._session, "post", post)
        model = service(cot=False)
        row = replay.infer(client, model, "episode", frames, 480, 122, "pick up the blue block")
        assert row["token_sha"] == hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize(
    ("failure_call", "case", "frame", "phase"),
    [(0, "warm", 80, "warmup"), (3, "joint-slow", 80, "cold"), (4, "joint-slow", 85, "steady")],
)
def test_recoverable_http_failure_continues_but_blocks_parity(
    monkeypatch, tmp_path, capsys, failure_call, case, frame, phase
):
    from types import SimpleNamespace

    import requests

    model = {
        **service(),
        "model_id": replay.MODEL_ID,
        "cameras": replay.CAMERAS,
        "multipart_diagnostics": True,
        "history_frames": 16,
    }
    client = replay.Client("http://localhost:8000")
    monkeypatch.setattr(replay, "Client", lambda url: client)
    monkeypatch.setattr(client, "model", lambda: model)
    monkeypatch.setattr(client, "reset_session", lambda session: None)
    frames = [[None] * 3] * 30
    monkeypatch.setattr(replay, "warmup_frames", lambda: frames[:19])
    monkeypatch.setattr(replay, "load_clip", lambda path: (frames, "e" * 64))
    monkeypatch.setattr(
        replay,
        "_multipart_form",
        lambda payload, *args: SimpleNamespace(content_type="multipart", payload=payload),
    )

    def reply(status, body):
        result = requests.Response()
        result.status_code = status
        result._content = json.dumps(body).encode()
        return result

    calls = []
    probes = []

    def post(url, *, data, **kwargs):
        calls.append(data.payload["request_id"])
        if len(calls) - 1 == failure_call:
            return reply(500, {"error": "incomplete CoT"})
        result = response()
        result["request_id"] = calls[-1]
        result["cot"]["prompt_tokens"] = data.payload["seed"]
        return reply(200, result)

    def ready(url, **kwargs):
        probes.append(url)
        return reply(200, {"status": "ready", "bundle_sha256": model["bundle_sha256"]})

    monkeypatch.setattr(client._session, "post", post)
    monkeypatch.setattr(client._session, "get", ready)
    output = tmp_path / "observed.jsonl"
    reference = tmp_path / "reference.jsonl"
    original = record(response())
    write_reference(reference, original)
    records = [json.loads(line) for line in reference.read_text().splitlines()]
    for row in records:
        row.update(video_sha="e" * 64, prompt=42 + row["frame"])
    reference.write_text("\n".join(map(json.dumps, records)))
    args = [
        "bench",
        "--url",
        client.url,
        "--mode",
        "cot",
        "--inputs",
        str(tmp_path),
        "--out",
        str(output),
        "--native-reference",
        str(reference),
    ]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as failed:
        replay.main()
    assert failed.value.code == 1
    assert len(calls) == 31 and probes == [client.url + "/ready"]
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 28 + (phase == "warmup")
    (bad,) = [r for r in rows if r.get("status") == "failed"]
    assert (bad["case"], bad["frame"], bad["phase"]) == (case, frame, phase)
    assert bad["response"] == {"error": "incomplete CoT"}
    assert bad["http_status"] == 500 and bad["request_id"] == calls[failure_call]
    assert rows[-1]["response"]["request_id"] == calls[-1]
    assert all(row["mismatches"] == [] for row in rows if row is not bad)
    stats = json.loads(capsys.readouterr().out)
    assert stats["requests"] == 28 and stats["failures"][0]["frame"] == frame
    assert "model_ms" not in stats
    with pytest.raises(ValueError, match="failed DM1 replay"):
        replay.reference_rows(output, 1, model, comparison=replay.NATIVE_HTTP)


def test_lost_service_and_reset_failure_preserve_the_original_error(monkeypatch, tmp_path):
    import requests

    def infer(*args):
        raise requests.ConnectionError("inference disconnected")

    def reset(session):
        raise requests.ConnectionError("reset disconnected")

    with replay.Client("http://localhost:8000") as client:
        monkeypatch.setattr(replay, "warmup_frames", lambda: list(range(19)))
        monkeypatch.setattr(replay, "infer", infer)
        monkeypatch.setattr(client._session, "get", lambda *args, **kwargs: infer())
        monkeypatch.setattr(client, "reset_session", reset)
        out = io.StringIO()
        rows = replay.replay(client, service(), tmp_path, out, None)
    assert rows == [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r["phase"] for r in rows] == ["warmup", "reset"]
    assert [r["error"] for r in rows] == ["inference disconnected", "reset disconnected"]


def test_reference_capture_rejects_existing_data_and_custom_profiles(tmp_path, monkeypatch):
    from tools.diagnostics.replay_dm1_reference import replay as capture

    checkout = tmp_path / "clean"
    original = tmp_path / "previous.jsonl"
    original.write_bytes(b"existing\n")
    args = checkout, tmp_path, tmp_path, "cot"
    with pytest.raises(FileExistsError):
        capture(*args, original)
    assert original.read_bytes() == b"existing\n"
    with pytest.raises(ValueError, match="outside the reference"):
        capture(*args, checkout / "trial.jsonl")
    monkeypatch.setenv("FLA_CACHE_MODE", "enabled")
    with pytest.raises(ValueError, match="diagnostic"):
        capture(*args, tmp_path / "trial.jsonl")
    monkeypatch.delenv("FLA_CACHE_MODE")
    monkeypatch.setenv("DM05_04_EXTENSION", "prior")
    with pytest.raises(ValueError, match="default reference engine"):
        capture(*args, tmp_path / "trial.jsonl")
    assert not (tmp_path / "trial.jsonl").exists()


def test_reference_module_shadowing_is_rejected(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from tools.diagnostics.replay_dm1_reference import _loaded_sources

    monkeypatch.setitem(
        sys.modules, "dexbotic.shadow", SimpleNamespace(__file__=str(tmp_path / "other.py"))
    )
    with pytest.raises(ValueError, match="outside the pinned checkout"):
        _loaded_sources(tmp_path / "clean")


def test_reference_view_converts_only_pinned_public_files(tmp_path):
    from tools.diagnostics.replay_dm1_reference import _legacy_view

    root = tmp_path / "model"
    root.mkdir()
    old = b'{"model_type":"dexbotic_dm05_qwen35","architectures":["DM05Qwen35ForCausalLM"]}'
    new = b'{"model_type":"dm1_flash","architectures":["DM1FlashForCausalLM"]}'
    processor = b'{"dm1_history_config":{"history_aug_policy":"dm1_flash"}}'
    legacy = b'{"dm05_history_config":{"history_aug_policy":"dm05_qwen35"}}'
    (root / "config.json").write_bytes(new)
    (root / "processor_config.json").write_bytes(processor)
    (root / "model.safetensors").write_bytes(b"weights")

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    release = {
        "dm1_flash_metadata": {"config.json": sha(new)},
        "hf_metadata": {"config.json": sha(old)},
        "reference_metadata": {"processor_config.json": "original"},
        "public_processors": {"hf_metadata": sha(legacy), "dm1_flash_metadata": sha(processor)},
    }
    view = _legacy_view(root, tmp_path / "legacy", release)
    assert (view / "config.json").read_bytes() == old
    assert (view / "processor_config.json").read_bytes() == legacy
    assert (view / "model.safetensors").samefile(root / "model.safetensors")
    assert (root / "config.json").read_bytes() == new
    (root / "processor_config.json").write_bytes(legacy)
    with pytest.raises(ValueError, match="processor configuration"):
        _legacy_view(root, tmp_path / "invalid", release)
