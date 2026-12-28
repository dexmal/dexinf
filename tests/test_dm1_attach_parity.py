"""Exercise DM1 fixed-input parity attachment without loading weights or a GPU."""

import hashlib
import json
import struct

import pytest

from dexinf.artifacts import hash_file, write_json
from dexinf.models.dm1 import parity as spec
from tools import benchmark_dm1 as bench
from tools.diagnostics import attach_dm1_parity as parity

LIBRARY = "runtime/lib/libdexinf_dm1.so"
DIRECT_ENGINE_SHA = hashlib.sha256(b"original").hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def evidence(tmp_path, monkeypatch, request):
    cot = getattr(request, "param", True)
    bundle, inputs = tmp_path / "bundle", tmp_path / "inputs"
    replay, reference = tmp_path / "http.jsonl", tmp_path / "direct.jsonl"
    bundle.mkdir()
    mode = "cot" if cot else "nocot"
    engine = tmp_path / "engine"
    tree = engine / "reference/engine"
    tree.mkdir(parents=True)
    (tree / "multigpu_engine.py").write_bytes(b"original")
    (tree / "custom_allreduce.py").write_bytes(b"host")
    base = spec._REFERENCE["engines"]["host"]
    monkeypatch.setitem(spec._REFERENCE, "engines", {"host": base})
    monkeypatch.setitem(base, "engine_sha", DIRECT_ENGINE_SHA)
    revision = sha(
        b"".join(
            f"reference/engine/{file.name}".encode()
            + b"\0"
            + hashlib.sha256(file.read_bytes()).digest()
            for file in sorted(tree.iterdir())
        )
    )
    monkeypatch.setitem(base, "engine_revision", revision)
    route = bench.direct_profile("nvidia/rtx4090", 1, mode)
    write_json(
        bundle / "norm_stats.json",
        {"norm_stats": {"action": {"min": [-1.0] * 64, "max": [1.0] * 64}}},
    )
    manifest = {
        "family": "dm1",
        "model_id": bench.MODEL_ID,
        "contract": bench.contract(cot),
        "runtime_config": {"tp_size": 1, "model_safetensors_sha256": bench.WEIGHTS_SHA256},
        "runtime": {"library": LIBRARY},
        "target": {"name": "nvidia/rtx4090"},
        "source": {"model_sha256": "a" * 64, "external_weights": {"sha256": bench.WEIGHTS_SHA256}},
        "files": {LIBRARY: {"sha256": "b" * 64}},
    }
    write_json(bundle / "manifest.json", manifest)
    monkeypatch.setattr(parity, "load_bundle", lambda path, *, require_parity=True: manifest)
    monkeypatch.setattr(bench, "load_clip", lambda path: ([], sha(path.name.encode())))
    hardware = {
        "host_sha256": sha(b"host"),
        "gpu_uuid_sha256": [sha(b"gpu")],
        "routing_sha256": sha(b"routing"),
    }
    model = {
        "model_id": bench.MODEL_ID,
        "hardware": hardware,
        "bundle_sha256": hash_file(bundle / "manifest.json"),
        "backend": "native",
        "model_safetensors_sha256": bench.WEIGHTS_SHA256,
        "tp_size": 1,
        "enable_cot": cot,
        "target": "nvidia/rtx4090",
        "engine_sha": manifest["files"][LIBRARY]["sha256"],
        "engine_profile": {"mode": mode, "tp": 1},
    }
    http, direct = [], []
    for index, name in enumerate(("joint", "eef"), start=1):
        (inputs / name).mkdir(parents=True)
        for frame in range(80, 150, 5):
            session = f"dm1-{index:032x}"
            payload = {
                "seed": 42 + frame,
                "enable_cot": cot,
                "request_id": f"{session}-{6 * frame}",
            }
            noise = sha(str(payload["seed"]).encode())
            ids = [frame, 248046] if cot else []
            prompt = 2488 if cot else 2490
            output = [[0] * 64 for _ in range(50)]
            output[-1][-1] = frame
            response = {
                "schema_version": 1,
                "model_id": bench.MODEL_ID,
                "bundle_sha256": model["bundle_sha256"],
                "request_id": payload["request_id"],
                "execution_mode": f"piperx_{mode}_tp1",
                "shape": [50, 64],
                "actions": output,
                "normalized": output,
                "noise_sha256": noise,
                "cot": {"enabled": cot, "stopped": cot, "token_ids": ids, "prompt_tokens": prompt},
                "timings": {"history_slots": 16, "model_ms": 7, "total": 10, "server_ms": 15},
            }
            case = {
                "case": name + "-slow",
                "frame": frame,
                "video_sha": sha(name.encode()),
                "phase": "cold" if frame == 80 else "steady",
            }
            http.append(
                {
                    **bench.record(response, payload, model, 17),
                    **case,
                    "comparison": bench.ORIGINAL_ENGINE,
                    "mismatches": [],
                }
            )
            direct.append(
                {
                    **case,
                    "cot": cot,
                    "tp": 1,
                    "device": "NVIDIA GeForce RTX 4090",
                    "hardware": {**hardware, "routing_sha256": sha(b"direct_routing")},
                    **route,
                    "extension": "none",
                    "mode": -908 if cot else 0,
                    "plan": "sd",
                    "component_sha": {
                        "custom_allreduce": sha(b"host"),
                        "multigpu_engine": DIRECT_ENGINE_SHA,
                    },
                    "engine_sha": DIRECT_ENGINE_SHA,
                    "weight_sha": bench.WEIGHTS_SHA256,
                    "tokens": len(ids),
                    "prompt": prompt,
                    "noise_sha": noise,
                    "token_sha": sha(struct.pack("<2q", *ids) if cot else b""),
                    "action_sha": sha(bytes(3199 * 4) + struct.pack("<f", frame)),
                }
            )
    write_rows(replay, http)
    write_rows(reference, direct)
    return bundle, replay, reference, inputs, engine


@pytest.mark.parametrize("evidence", [True, False], indirect=True)
def test_attach_records_bound_parity_once(evidence):
    bundle = evidence[0]
    status = parity.attach(*evidence)
    assert status == json.loads((bundle / "validation/status.json").read_text())
    assert status["bundle_sha256"] == hash_file(bundle / "manifest.json")
    passed = status["fixed_input"]
    assert passed["status"] == "passed"
    record = bundle / passed["record"]
    assert hash_file(record) == passed["record_sha256"]
    result = json.loads(record.read_text())
    assert result["source"]["model_sha256"] == "a" * 64
    assert result["coverage"]["cases"] == 28
    assert result["coverage"]["request_sha256"] == hash_file(record.parent / "requests.json")
    assert result["coverage"]["noise_sha256"] == hash_file(record.parent / "noise.json")
    assert result["evidence"]["http_sha256"] == hash_file(evidence[1])
    assert result["evidence"]["direct_sha256"] == hash_file(evidence[2])
    assert result["evidence"]["comparison"] == "native_vs_original_engine"
    assert result["evidence"]["backend"] == "native"
    assert result["evidence"]["hardware"] == read_rows(evidence[1])[0]["hardware"]
    assert result["evidence"]["direct_hardware"] == read_rows(evidence[2])[0]["hardware"]
    assert result["evidence"]["engine_sha"] == "b" * 64
    assert result["evidence"]["direct_engine_sha"] == DIRECT_ENGINE_SHA
    assert result["evidence"]["engine_profile"] == read_rows(evidence[1])[0]["engine_profile"]
    assert result["quality_claim"] is False
    assert status["quality"]["status"] == "pending"
    with pytest.raises(FileExistsError):
        parity.attach(*evidence)


def test_selected_trial_allows_unannotated_http_replay(evidence):
    bundle, replay, reference, _, _ = evidence
    rows = read_rows(replay)
    for row in rows:
        del row["comparison"]
        del row["mismatches"]
    write_rows(replay, rows)
    direct = read_rows(reference)
    bad = [dict(row, trial=1, action_sha="0" * 64) for row in direct]
    write_rows(reference, bad + [dict(row, trial=2) for row in direct])
    with pytest.raises(ValueError):
        parity.attach(*evidence)
    status = parity.attach(*evidence, trial=2)
    record = bundle / status["fixed_input"]["record"]
    assert json.loads(record.read_text())["evidence"]["trial"] == 2


def test_http_cannot_attest_itself(evidence):
    bundle, replay, reference, _, _ = evidence
    reference.write_bytes(replay.read_bytes())
    with pytest.raises(ValueError, match="independent original engine"):
        parity.attach(*evidence)
    assert not (bundle / "validation/status.json").exists()


def test_native_comparison_cannot_attest_parity(evidence):
    bundle, replay, _, _, _ = evidence
    write_rows(replay, [dict(row, comparison=bench.NATIVE_HTTP) for row in read_rows(replay)])
    with pytest.raises(ValueError, match="original engine or an unannotated replay"):
        parity.attach(*evidence)
    assert not (bundle / "validation/status.json").exists()


@pytest.mark.parametrize("side", [1, 2], ids=["http", "direct"])
def test_missing_cold_frame_rejected(evidence, side):
    path = evidence[side]
    write_rows(path, read_rows(path)[1:])
    with pytest.raises(ValueError):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation/status.json").exists()


@pytest.mark.parametrize(
    "edit",
    [
        "normalized",
        "token_ids",
        "bundle",
        "engine_sha",
        "session",
        "shared_session",
        "seed",
        "phase",
        "mismatches",
    ],
)
def test_recompute_http_evidence_before_attaching(evidence, edit):
    bundle, replay, _, _, _ = evidence
    rows = read_rows(replay)
    row = rows[-1]
    response = row["response"]
    if edit == "normalized":
        response["normalized"][49][63] += 1
    elif edit == "token_ids":
        response["cot"]["token_ids"][0] += 1
    elif edit == "bundle":
        response["bundle_sha256"] = "c" * 64
    elif edit == "engine_sha":
        row["engine_sha"] = DIRECT_ENGINE_SHA
    elif edit == "session":
        response["request_id"] = rows[13]["response"]["request_id"]
    elif edit == "shared_session":
        for first, second in zip(rows[:14], rows[14:], strict=True):
            second["response"]["request_id"] = first["response"]["request_id"]
    elif edit == "seed":
        row["seed"] += 1
    elif edit == "phase":
        row["phase"] = "cold"
    else:
        row["mismatches"] = ["action_sha"]
    write_rows(replay, rows)
    with pytest.raises(ValueError):
        parity.attach(*evidence)
    assert not (bundle / "validation/status.json").exists()


@pytest.mark.parametrize(
    "field",
    [
        "device",
        "engine_sha",
        "token_sha",
        "action_sha",
        "noise_sha",
        "prompt",
        "tokens",
        "component_sha",
        "route",
        "extension",
        "profile_sha256",
        "source_revision",
        "transport",
        "engine_revision",
        "vision",
    ],
)
def test_direct_row_must_match(evidence, field):
    bundle, _, reference, _, _ = evidence
    rows = read_rows(reference)
    rows[14][field] = 0 if field in ("tokens", "prompt") else "c" * 64
    write_rows(reference, rows)
    with pytest.raises(ValueError):
        parity.attach(*evidence)
    assert not (bundle / "validation/status.json").exists()


def test_video_must_match_actual_inputs_even_if_logs_agree(evidence):
    bundle, replay, reference, _, _ = evidence
    for path in (replay, reference):
        rows = read_rows(path)
        for row in rows:
            if row["case"] == "eef-slow":
                row["video_sha"] = "c" * 64
        write_rows(path, rows)
    with pytest.raises(ValueError):
        parity.attach(*evidence)
    assert not (bundle / "validation/status.json").exists()


@pytest.mark.parametrize("dim", [0, 7, 13, 21, 27, 63])
def test_correct_normalized_with_wrong_physical_actions_rejected(evidence, dim):
    rows = read_rows(evidence[1])
    rows[0]["response"]["actions"][0][dim] += 1
    write_rows(evidence[1], rows)
    with pytest.raises(ValueError, match="denormalized actions"):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation").exists()


@pytest.mark.parametrize("field", ["component_sha", "plan", "widths", "vision"])
def test_sparse_direct_reference_cannot_attest(evidence, field):
    rows = read_rows(evidence[2])
    del rows[0][field]
    write_rows(evidence[2], rows)
    with pytest.raises(ValueError, match="engine components"):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation").exists()


@pytest.mark.parametrize("name", ["profile.json", "reference/engine/custom_allreduce.py"])
def test_wrong_engine_tree_cannot_attest(evidence, name):
    (evidence[4] / name).write_text("{}")
    with pytest.raises(ValueError, match="Reference engine"):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation").exists()


def test_different_noise_for_same_seed_leaves_no_status(evidence):
    for path in evidence[1:3]:
        rows = read_rows(path)
        rows[0]["noise_sha"] = "a" * 64
        if "response" in rows[0]:
            rows[0]["response"]["noise_sha256"] = rows[0]["noise_sha"]
        write_rows(path, rows)
    with pytest.raises(ValueError, match="parity evidence"):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation").exists()


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("change", ["legacy", "different_host", "different_gpu", "route_drift"])
def test_hardware_identity_required_on_every_row(evidence, side, change):
    rows = read_rows(evidence[side])
    for index, row in enumerate(rows):
        if change == "legacy":
            del row["hardware"]
        elif change == "different_host":
            row["hardware"]["host_sha256"] = sha(b"other_host")
        elif change == "different_gpu":
            row["hardware"]["gpu_uuid_sha256"] = [sha(b"other_gpu")]
        elif index == 27:
            row["hardware"]["routing_sha256"] = sha(b"other_route")
    write_rows(evidence[side], rows)
    with pytest.raises(ValueError, match="hardware|ordered GPUs"):
        parity.attach(*evidence)
    assert not (evidence[0] / "validation").exists()


def test_hardware_collector_uses_ordered_devices_and_falls_back_without_machine_id(monkeypatch):
    from tools.diagnostics import dm1_hardware

    monkeypatch.setattr(dm1_hardware, "_thread_policy", lambda: b"policy")

    monkeypatch.delenv("FLA_CACHE_MODE", raising=False)

    def read_host(path, encoding):
        if path.name == "boot_id":
            return "00112233-4455-6677-8899-aabbccddeeff"
        raise FileNotFoundError

    monkeypatch.setattr(dm1_hardware.Path, "read_text", read_host)
    monkeypatch.setattr(dm1_hardware, "_gpu_hashes", lambda ids: [sha(bytes([i])) for i in ids])
    monkeypatch.setenv("NCCL_P2P_DISABLE", "1")
    first = dm1_hardware.collect_hardware([2, 1])
    assert first["host_sha256"] == sha(bytes.fromhex("00112233445566778899aabbccddeeff"))
    assert first["gpu_uuid_sha256"] == [sha(bytes([2])), sha(bytes([1]))]
    with pytest.raises(ValueError, match="distinct"):
        dm1_hardware.collect_hardware([2, 2])
    with pytest.raises(ValueError, match="ordered GPUs"):
        spec.require_hardware(first, dm1_hardware.collect_hardware([1, 2]), 2)
    monkeypatch.setenv("NCCL_P2P_DISABLE", "0")
    assert first["routing_sha256"] != dm1_hardware.collect_hardware([2, 1])["routing_sha256"]


@pytest.mark.parametrize("key", ["NCCL_TOPO_FILE", "NCCL_CONF_FILE"])
def test_routing_identity_includes_configuration_bytes(tmp_path, monkeypatch, key):
    from tools.diagnostics import dm1_hardware

    monkeypatch.setattr(dm1_hardware, "_thread_policy", lambda: b"policy")
    path = tmp_path / "config"
    monkeypatch.setenv(key, str(path))
    path.write_bytes(b"abc")
    first = dm1_hardware._routing_hash()
    path.write_bytes(b"def")
    assert dm1_hardware._routing_hash() != first
    path.unlink()
    with pytest.raises(ValueError, match="regular NCCL file"):
        dm1_hardware._routing_hash()


def test_diagnostic_fla_config_cannot_attest(monkeypatch):
    from tools.diagnostics import dm1_hardware

    monkeypatch.setenv("FLA_CACHE_MODE", "default")
    with pytest.raises(ValueError, match="diagnostic only"):
        dm1_hardware.collect_hardware([0])


def test_implicit_nccl_config_and_numa_policy_affect_routing(tmp_path, monkeypatch):
    from tools.diagnostics import dm1_hardware

    monkeypatch.delenv("NCCL_CONF_FILE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(dm1_hardware, "_thread_policy", lambda: b"mode-1")
    first = dm1_hardware._routing_hash()
    config = tmp_path / ".nccl.conf"
    config.write_text("NCCL_P2P_DISABLE=1")
    second = dm1_hardware._routing_hash()
    assert first != second
    config.write_text("NCCL_P2P_DISABLE=0")
    third = dm1_hardware._routing_hash()
    assert third != second
    monkeypatch.setattr(dm1_hardware, "_thread_policy", lambda: b"mode-2")
    assert third != dm1_hardware._routing_hash()
