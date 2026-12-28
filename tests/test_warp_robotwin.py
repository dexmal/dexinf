"""Offline preparation and selected-episode auditing; no platform or GPU access."""

import copy
import csv
import importlib.util
import io
import json
from pathlib import Path

import pytest

from dexinf.artifacts import file_record, read_json, write_json
from dexinf.models import get_definition, resolve_model

_SPEC = importlib.util.spec_from_file_location(
    "warp_robotwin", Path(__file__).parents[1] / "tools/scripts/eval/warp_robotwin.py"
)
warp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(warp)


H20 = "volcx:fixture-h20:h20"
RTX4090 = "volcx:fixture-4090:rtx4090"


@pytest.fixture
def case(tmp_path):
    student = tmp_path / "student"
    student.mkdir()
    (student / "model.safetensors").write_bytes(b"fixture weights; never tensor-loaded")
    for name in (
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    ):
        write_json(student / name, {})
    config = {"model_type": "dm05", "action_dim": 32, "chunk_size": 50}
    write_json(student / "config.json", config)
    definition = get_definition("dm05-robotwin2")
    definition["sampling"] = {"method": "snapflow1", "steps": 1}
    effective = {
        **config,
        "dexinfer": {
            key: definition[key]
            for key in (
                "model_id",
                "family",
                "cameras",
                "image_prompts",
                "state_dim",
                "action_dim",
                "chunk_size",
                "add_state",
                "sampling",
            )
        },
    }
    write_json(
        student / "manifest.json",
        {
            "schema_version": 1,
            "kind": "model_package",
            "variant": "snapflow1",
            "model_id": "dm05-robotwin2",
            "family": "dm05",
            "definition": definition,
            "effective_config": effective,
            "source": {"model_sha256": "a" * 64},
            "files": {p.name: file_record(p) for p in student.iterdir()},
            "distillation": {"step": 20},
        },
    )
    source = resolve_model(student)
    service = tmp_path / "service"
    entry = service / warp.ENTRY
    entry.parent.mkdir(parents=True)
    entry.write_text("# fixture source, never executed\n")
    evaluator = tmp_path / "evaluator"
    evaluator.mkdir()
    tasks = ["adjust_bottle", "blocks_ranking_rgb", *[f"task-{i}" for i in range(48)]]
    seed_manifest = {
        "manifest_version": "fixture-v1",
        "task_configs": [
            {"task_name": t, "task_config": s, "seeds": list(range(100, 200))}
            for t in tasks
            for s in warp.SETTINGS
        ],
    }
    write_json(evaluator / "seeds.json", seed_manifest)
    write_json(evaluator / "ROBOTWIN2_WARP_SNAPSHOT.json", {"fixture": True})
    template = {
        "tasks": tasks,
        "task_configs": warp.SETTINGS,
        "eval_code_path": str(evaluator),
        "seed_manifest_path": "seeds.json",
        "seed_manifest_version": "fixture-v1",
        "seed_manifest_sha256": file_record(evaluator / "seeds.json")["sha256"],
        "eval_primary_queue_ids": [H20, RTX4090],
        "eval_fallback_queue_ids": [],
        "eval_h20_primary_queue_ids": [H20],
        "eval_h20_fallback_queue_ids": [],
        "eval_4090_primary_queue_ids": [RTX4090],
        "eval_4090_fallback_queue_ids": [],
        "service_primary_queue_ids": [RTX4090],
        "service_fallback_queue_ids": [],
        "dw05_placement_override_enabled": False,
        "eval_preemptible": False,
    }
    write_json(tmp_path / "template.json", template)
    health = {
        "ready": True,
        "backend": "python_snapflow_reference_evaluation_only",
        "public_rgb_encoding_required": True,
        "source_model_sha256": "a" * 64,
        "model_sha256": source.identity["model_sha256"],
        "model_id": "dm05-robotwin2",
        "weights_sha256": source.identity["files"]["model.safetensors"]["sha256"],
        "reference_entry_sha256": file_record(entry)["sha256"],
        "shared_transport_sha256": file_record(entry)["sha256"],
        "diffusion_steps": 1,
        "current_time": 1,
        "target_time": 0,
        "chunk_size": 50,
        "action_dim": 14,
        "state_dim": 14,
        "noise_protocol": "fixture request-local seed",
    }
    write_json(tmp_path / "health.json", health)
    cfg = {
        **template,
        "cameras": warp.CAMERAS,
        "action_mode": "absolute",
        "action_horizon": 50,
        "service_chunk_size": 50,
        "output_action_dim": 14,
        "public_rgb_encoding": True,
        "diffusion_steps": 1,
    }
    root = tmp_path / "fixture-run"
    root.mkdir()
    run = {
        "id": root.name,
        "status": "succeeded",
        "workload_type": "robotwin2",
        "service_model_path": str(student),
        "service_code_path": str(service),
        "eval_code_path": str(evaluator),
        "workload_config": cfg,
        "suites": tasks[:2],
        "episodes_per_task": 2,
        "work_items": [],
        "aggregate": {"total_episodes": 8, "successful_episodes": 4},
    }
    for i, (task, setting) in enumerate((t, s) for t in tasks[:2] for s in warp.SETTINGS):
        result = {
            "task": task,
            "task_config": setting,
            "trial_start": 0,
            "trial_end": 1,
            "total_episodes": 2,
            "successful_episodes": 1,
            "seeds": [100, 101],
            "public_rgb_encoding": True,
        }
        path = root / f"result-{i}.json"
        write_json(path, result)
        run["work_items"].append(
            {
                "id": str(i),
                "status": "succeeded",
                "task_name": task,
                "task_config": setting,
                "trial_start": 0,
                "trial_end": 1,
                "trial_count": 2,
                "total_episodes": 2,
                "successful_episodes": 1,
                "episode_statuses": ["failed", "success"],
                "result_file": str(path),
            }
        )
    write_json(tmp_path / "run.json", run)
    return {
        "tmp": tmp_path,
        "student": student,
        "service": service,
        "evaluator": evaluator,
        "template": template,
        "root": root,
        "run": run,
        "health": health,
    }


def export(case, run=None, out="export"):
    if run is not None:
        write_json(case["tmp"] / "run.json", run)
    return warp.export_record(
        case["tmp"] / "run.json",
        case["student"],
        case["tmp"] / "health.json",
        result_root=case["root"],
        out=case["tmp"] / out,
    )


def test_prepare_api_step_string_and_required_inactive_lane(case):
    out = warp.prepare(
        case["student"],
        case["tmp"] / "template.json",
        mode="smoke",
        service_code=case["service"],
        service_image="example.invalid/model@sha256:" + "b" * 64,
        out=case["tmp"] / "smoke",
    )
    payload = read_json(out / "create-payload.json")
    assert payload["checkpoint_step"] == "20"
    assert payload["auto_submit"] is False
    assert payload["eval_job_shards"] == 1
    assert payload["service_primary_queue_ids"] == case["template"]["service_primary_queue_ids"]
    assert payload["eval_h20_primary_queue_ids"] == [H20]
    assert payload["eval_4090_primary_queue_ids"] == [RTX4090]
    assert payload["heterogeneous_eval_capacity_enabled"] is False
    assert len(json.loads((out / "expected-episodes.json").read_text())) == 4
    assert payload["diffusion_steps"] == 1 and payload["service_chunk_size"] == 50


def test_full_prepare_preserves_only_the_operator_template_resources(case):
    template = read_json(case["tmp"] / "template.json")
    template["eval_4090_fallback_queue_ids"] = ["ssh_docker:fixture-remote:one-gpu"]
    template["eval_fallback_queue_ids"] = template["eval_4090_fallback_queue_ids"]
    template["service_primary_queue_ids"] = ["site-service-resource"]
    write_json(case["tmp"] / "site.json", template)
    prepared = warp.prepare(
        case["student"],
        case["tmp"] / "site.json",
        mode="full",
        service_code=case["service"],
        service_image="example.invalid/model@sha256:" + "b" * 64,
        out=case["tmp"] / "full",
    )
    payload = read_json(prepared / "create-payload.json")
    for field, resources in template.items():
        if field.endswith("queue_ids"):
            assert payload[field] == resources


@pytest.mark.parametrize("field", ["eval_h20_primary_queue_ids", "eval_4090_primary_queue_ids"])
def test_empty_lane_is_rejected_even_for_single_job(case, field):
    payload = copy.deepcopy(case["template"])
    payload.update({field: [], "heterogeneous_eval_capacity_enabled": False, "eval_job_shards": 1})
    with pytest.raises(ValueError, match="nonempty"):
        warp.check_placement(payload)


@pytest.mark.parametrize(
    "update",
    [
        {"eval_preemptible": True},
        {"dw05_placement_override_enabled": True},
        {"eval_4090_primary_queue_ids": [H20]},
        {"eval_h20_primary_queue_ids": [RTX4090]},
        {"service_primary_queue_ids": [H20, RTX4090]},
        {"eval_fallback_queue_ids": ["undeclared-resource"]},
    ],
)
def test_resource_contract_rejects_unapproved_or_wrong_lane(case, update):
    with pytest.raises(ValueError):
        warp.check_placement({**case["template"], **update})


def test_seed_manifest_rejects_duplicate_seed_even_with_matching_hash(case):
    path = case["evaluator"] / "seeds.json"
    manifest = read_json(path)
    manifest["task_configs"][0]["seeds"] = [100, 100]
    write_json(path, manifest)
    payload = {
        **case["template"],
        "episodes_per_task": 1,
        "seed_manifest_sha256": file_record(path)["sha256"],
    }
    with pytest.raises(ValueError, match="Malformed seed list"):
        warp.expected_episodes(payload)


def test_snapshot_omits_provider_fields_and_roundtrips_through_export(case, monkeypatch):
    run = copy.deepcopy(case["run"])
    items = run.pop("work_items")
    items[0]["provider_command"] = "fixture-ignored-command"
    run["eval_shards"] = [{"tasks": items}]
    run["aggregate"]["provider_metadata"] = "fixture-ignored-aggregate"
    run["workload_config"]["provider_environment"] = {"private": "fixture-ignored-config"}
    run["workload_config"] = json.dumps(run["workload_config"])
    monkeypatch.setattr(
        warp, "urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps({"run": run}).encode())
    )
    snapshot = case["tmp"] / "snapshot.json"
    warp.snapshot("https://example.invalid", run["id"], snapshot)
    assert "fixture-ignored" not in snapshot.read_text()
    out = warp.export_record(
        snapshot,
        case["student"],
        case["tmp"] / "health.json",
        result_root=case["root"],
        out=case["tmp"] / "exported-snapshot",
    )
    assert len(read_json(out / "evaluation.json")["episodes"]) == 8


def test_export_uses_ordered_outcomes_not_aggregate_and_keeps_smoke_unqualified(case):
    out = export(case)
    record = read_json(out / "evaluation.json")
    assert record["kind"] == "snapflow_smoke_evaluation"
    assert record["evidence"]["release_quality"] == "not_certified"
    assert len(record["episodes"]) == 8
    assert all(e["success"] == (e["seed"] == 101) for e in record["episodes"])
    assert b"\r\n" not in (out / "episodes.csv").read_bytes()
    with (out / "episodes.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 8
    with pytest.raises(FileExistsError):
        export(case)


@pytest.mark.parametrize(
    "change,match",
    [
        ("missing", "Incomplete exact"),
        ("duplicate_id", "Duplicate or incomplete"),
        ("overlap", "Duplicate, unexpected"),
        ("incomplete", "Duplicate or incomplete"),
        ("partial_labels", "Partial labels"),
        ("wrong_outcomes", "Ordered outcome"),
        ("wrong_aggregate", "Run aggregate"),
    ],
)
def test_export_rejects_incomplete_or_overlapping_selected_evidence(case, change, match):
    run = copy.deepcopy(case["run"])
    if change == "missing":
        run["work_items"].pop()
    elif change in {"duplicate_id", "overlap"}:
        item = copy.deepcopy(run["work_items"][0])
        if change == "overlap":
            item["id"] = "different-id-same-episodes"
        run["work_items"].append(item)
    elif change == "incomplete":
        run["work_items"][0]["status"] = "claimed"
    elif change == "partial_labels":
        run["work_items"][0]["episode_statuses"] = ["success"]
    elif change == "wrong_outcomes":
        run["work_items"][0]["episode_statuses"] = ["success", "success"]
    else:
        run["aggregate"]["successful_episodes"] = 8
    with pytest.raises(ValueError, match=match):
        export(case, run)
    assert not (case["tmp"] / "export").exists()


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("public_rgb_encoding", False, "Wrong-color"),
        ("seeds", [100, 102], "wrong-manifest"),
        ("seeds", [100, 100], "wrong-manifest"),
        ("successful_episodes", 2, "canonical successful_episodes"),
    ],
)
def test_export_rejects_wrong_selected_result(case, field, value, match):
    path = Path(case["run"]["work_items"][0]["result_file"])
    result = read_json(path)
    result[field] = value
    write_json(path, result)
    with pytest.raises(ValueError, match=match):
        export(case)


def test_export_rejects_wrong_served_student_identity(case):
    health = {**case["health"], "model_sha256": "c" * 64}
    write_json(case["tmp"] / "health.json", health)
    with pytest.raises(ValueError, match="Health identity mismatch: model_sha256"):
        export(case)


def _teacher(case):
    path = case["student"] / "manifest.json"
    manifest = read_json(path)
    definition = get_definition("dm05-robotwin2")
    manifest.update(variant="base", definition=definition)
    manifest["effective_config"]["dexinfer"]["sampling"] = definition["sampling"]
    manifest.pop("distillation")
    write_json(path, manifest)
    source = resolve_model(case["student"])
    entry = case["service"] / warp.TEACHER_ENTRY
    entry.write_text("# fixture original-teacher entry; never executed\n")
    health = {
        **case["health"],
        "backend": "python_opendm_fast_teacher_evaluation_only",
        "model_sha256": source.identity["model_sha256"],
        "source_model_sha256": source.identity["model_sha256"],
        "diffusion_steps": 10,
        "sampling_method": "legacy_euler",
        "target_time_embedding": False,
        "reference_entry_sha256": file_record(entry)["sha256"],
    }
    health.pop("current_time")
    health.pop("target_time")
    write_json(case["tmp"] / "health.json", health)
    run = copy.deepcopy(case["run"])
    run["workload_config"]["diffusion_steps"] = 10
    write_json(case["tmp"] / "run.json", run)
    return source


def test_teacher_prepare_and_confirmation_preserve_original_identity(case):
    source = _teacher(case)
    prepared = warp.prepare(
        case["student"],
        case["tmp"] / "template.json",
        mode="smoke",
        service_code=case["service"],
        service_image="example.invalid/teacher@sha256:" + "b" * 64,
        out=case["tmp"] / "teacher-prepare",
        teacher=True,
    )
    payload = read_json(prepared / "create-payload.json")
    assert payload["diffusion_steps"] == 10
    assert payload["service_exp_path"] == warp.TEACHER_ENTRY
    assert payload["auto_submit"] is False
    assert read_json(prepared / "teacher-identity.json") == source.identity
    out = warp.export_record(
        case["tmp"] / "run.json",
        case["student"],
        case["tmp"] / "health.json",
        result_root=case["root"],
        out=case["tmp"] / "teacher-export",
        phase="confirmation",
        teacher=True,
    )
    record = read_json(out / "evaluation.json")
    assert record["model_sha256"] == source.identity["model_sha256"]
    assert record["phase"] == "confirmation" and record["evidence"]["evaluated_role"] == "teacher"
    assert record["kind"] == "snapflow_smoke_evaluation"
    assert len(record["episodes"]) == 8


def test_teacher_export_rejects_student_or_selection_phase(case):
    with pytest.raises(ValueError, match="original 10-step teacher"):
        warp.model_contract(case["student"], teacher=True)
    _teacher(case)
    with pytest.raises(ValueError, match="confirmation only"):
        warp.export_record(
            case["tmp"] / "run.json",
            case["student"],
            case["tmp"] / "health.json",
            result_root=case["root"],
            out=case["tmp"] / "teacher-export",
            teacher=True,
        )
    with pytest.raises(ValueError, match="SnapFlow student"):
        export(case)


@pytest.mark.parametrize(
    "field,value",
    [
        ("diffusion_steps", 1),
        ("target_time_embedding", True),
        ("sampling_method", "snapflow1"),
        ("backend", "python_snapflow_reference_evaluation_only"),
    ],
)
def test_teacher_confirmation_rejects_relabelled_sampling(case, field, value):
    _teacher(case)
    health = read_json(case["tmp"] / "health.json")
    health[field] = value
    write_json(case["tmp"] / "health.json", health)
    with pytest.raises(ValueError, match="Health identity mismatch|Wrong served runtime"):
        warp.export_record(
            case["tmp"] / "run.json",
            case["student"],
            case["tmp"] / "health.json",
            result_root=case["root"],
            out=case["tmp"] / "teacher-export",
            phase="confirmation",
            teacher=True,
        )


def test_expert_cache_identity_is_evidence_not_policy_protocol(case):
    first = read_json(export(case) / "evaluation.json")
    run = copy.deepcopy(case["run"])
    run["workload_config"]["expert_cache_version"] = "independent-confirmation-cache"
    second = read_json(export(case, run, out="another-export") / "evaluation.json")
    assert second["protocol"] == first["protocol"]
    assert second["evidence"]["expert_cache_version"] == "independent-confirmation-cache"
    # This does not permit overlap: select independently checks every seed key.


@pytest.mark.parametrize("value", [None, "0" * 64])
def test_teacher_confirmation_binds_shared_transport(case, value):
    _teacher(case)
    health = read_json(case["tmp"] / "health.json")
    health["shared_transport_sha256"] = value
    write_json(case["tmp"] / "health.json", health)
    with pytest.raises(ValueError, match="teacher transport differs"):
        warp.export_record(
            case["tmp"] / "run.json",
            case["student"],
            case["tmp"] / "health.json",
            result_root=case["root"],
            out=case["tmp"] / "teacher-export",
            phase="confirmation",
            teacher=True,
        )
