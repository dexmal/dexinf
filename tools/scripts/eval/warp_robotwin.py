#!/usr/bin/env python3
"""Prepare RoboTwin Warp payloads and audit/export completed reference records.

No command creates, starts, stops or updates a platform run. Snapshot uses GET
only. Export checks selected work items against their result files and the
locked seed manifest; it never infers individual outcomes from aggregate counts.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexinf.artifacts import file_record, read_json, utc8_now, write_json  # noqa: E402
from dexinf.models import resolve_model  # noqa: E402

SETTINGS = ["demo_clean", "demo_randomized"]
CAMERAS = ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]
ENTRY = "tools/scripts/eval/serve_snapflow_reference.py"
TEACHER_ENTRY = "tools/scripts/eval/serve_teacher_reference.py"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_contract(model, *, teacher=False):
    source = resolve_model(model)
    path = source.path / "manifest.json"
    manifest = read_json(path) if path.is_file() else {}
    require(source.model_id == "dm05-robotwin2", "Expected RoboTwin2 model")
    if teacher:
        require(
            manifest.get("variant", "base") == "base"
            and source.definition["sampling"] == {"method": "legacy_euler", "steps": 10},
            "Expected original 10-step teacher, not a student",
        )
    else:
        require(
            manifest.get("variant") == "snapflow1", "Expected a complete RoboTwin2 SnapFlow student"
        )
    return (
        source,
        manifest,
        {
            "entry": TEACHER_ENTRY if teacher else ENTRY,
            "steps": 10 if teacher else 1,
            "variant": "base" if teacher else "snapflow1",
            "teacher_sha256": source.identity["model_sha256"]
            if teacher
            else manifest["source"]["model_sha256"],
            "backend": "python_opendm_fast_teacher_evaluation_only"
            if teacher
            else "python_snapflow_reference_evaluation_only",
        },
    )


def check_placement(payload):
    """The operator template selects resources; check the Warp resource contract."""
    for field in ("eval_h20_primary_queue_ids", "eval_4090_primary_queue_ids"):
        require(
            isinstance(payload.get(field), list) and bool(payload[field]),
            f"Current Warp create schema requires nonempty {field}, including single-job smoke",
        )
    require(
        isinstance(payload.get("service_primary_queue_ids"), list)
        and len(payload["service_primary_queue_ids"]) == 1,
        "Current Warp create schema requires exactly one service primary resource",
    )
    require(
        payload.get("dw05_placement_override_enabled") is False,
        "Disable idle placement override explicitly",
    )
    require(
        payload.get("eval_preemptible") is False,
        "Evaluation must use ordinary resources",
    )
    for field, values in payload.items():
        if "preemptible" in field:
            require(values is False, f"{field} must remain false")
        if not field.endswith("queue_ids"):
            continue
        require(isinstance(values, list), f"{field} must be a list")
        require(
            all(isinstance(value, str) and value.strip() for value in values),
            f"{field} contains an empty or invalid resource ID",
        )
    h20 = set(
        payload["eval_h20_primary_queue_ids"] + payload.get("eval_h20_fallback_queue_ids", [])
    )
    rtx4090 = set(
        payload["eval_4090_primary_queue_ids"] + payload.get("eval_4090_fallback_queue_ids", [])
    )
    require(h20.isdisjoint(rtx4090), "The H20 and 4090 evaluator lanes must be disjoint")
    combined = set(
        payload.get("eval_primary_queue_ids", []) + payload.get("eval_fallback_queue_ids", [])
    )
    require(combined <= h20 | rtx4090, "Evaluator resource outside the declared H20 and 4090 lanes")


def expected_episodes(payload):
    root = Path(payload["eval_code_path"]).resolve(strict=True)
    relative = Path(payload["seed_manifest_path"])
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        "Seed manifest must remain inside evaluator",
    )
    path = (root / relative).resolve(strict=True)
    path.relative_to(root)
    require(
        file_record(path)["sha256"] == payload["seed_manifest_sha256"],
        "Seed manifest SHA mismatch",
    )
    manifest = read_json(path)
    require(
        manifest["manifest_version"] == payload["seed_manifest_version"],
        "Seed manifest version mismatch",
    )
    index = {}
    for item in manifest["task_configs"]:
        key = item["task_name"], item["task_config"]
        require(key not in index, "Duplicate seed-manifest task/setting")
        seeds = item["seeds"]
        require(
            all(type(x) is int for x in seeds) and seeds == sorted(set(seeds)),
            "Malformed seed list",
        )
        index[key] = seeds
    tasks = payload.get("tasks", payload.get("suites"))
    require(
        isinstance(tasks, list) and bool(tasks) and len(tasks) == len(set(tasks)),
        "Invalid task list",
    )
    require(
        payload["task_configs"] == SETTINGS,
        "Both ordered clean/randomized settings are required",
    )
    count = payload["episodes_per_task"]
    require(type(count) is int and count > 0, "episodes_per_task must be positive")
    rows = []
    for task in tasks:
        for setting in SETTINGS:
            seeds = index.get((task, setting), [])
            require(len(seeds) >= count, f"Missing seeds for {task}/{setting}")
            rows.extend(
                {"task": task, "setting": setting, "trial_index": trial, "seed": seed}
                for trial, seed in enumerate(seeds[:count])
            )
    return rows


def prepare(
    student,
    template,
    *,
    mode,
    service_code,
    service_image,
    out,
    concurrency=100,
    replicas=8,
    teacher=False,
):
    source, manifest, contract = model_contract(student, teacher=teacher)
    entry, steps = contract["entry"], contract["steps"]
    payload = copy.deepcopy(read_json(template))
    require(len(payload["tasks"]) == 50, "Template must identify all 50 tasks")
    require(
        (Path(service_code) / entry).is_file(),
        "Reference entry is missing from service source",
    )
    require(
        re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", service_image) is not None,
        "Use a pinned service image digest",
    )
    step = manifest.get("distillation", {}).get("step", 0)
    payload.update(
        {
            "name": f"dexinf-robotwin2-{contract['variant']}-{step:08d}-{mode}-{source.identity['model_sha256'][:10]}",
            "checkpoint_path": str(source.path),
            "service_model_path": str(source.path),
            "checkpoint_step": str(step),
            "model_family": "dm05",
            "model_ref": f"dexinfer://dm05-robotwin2/{contract['variant']}/{source.identity['model_sha256']}",
            "service_code_path": str(Path(service_code).resolve()),
            "service_exp_path": entry,
            "service_image": service_image,
            "service_volc_image": service_image,
            "service_endpoint_path": "/process_frame",
            "service_port": 7891,
            "inference_backend": "default",
            "prefix_seq_len_buckets": [],
            "diffusion_steps": steps,
            "action_horizon": 50,
            "service_chunk_size": 50,
            "output_action_dim": 14,
            "action_mode": "absolute",
            "robot_type": "Aloha RoboTwin2",
            "cameras": CAMERAS,
            "public_rgb_encoding": True,
            "auto_submit": False,
            "dry_run": False,
            "auto_early_stop": False,
            "cleanup_services": True,
            "dw05_placement_override_enabled": False,
            "eval_preemptible": False,
            "gateway_batch_size": 4,
            "gateway_backend_concurrency": 1,
            "eval_high_concurrency": False,
            "work_queue_mode": "dynamic",
        }
    )
    check_placement(payload)
    if mode == "smoke":
        h20 = payload["eval_h20_primary_queue_ids"][0]
        rtx4090 = payload["eval_4090_primary_queue_ids"][0]
        payload.update(
            {
                "tasks": ["adjust_bottle", "blocks_ranking_rgb"],
                "episodes_per_task": 1,
                "suite_shards": 1,
                "total_concurrency": 4,
                "eval_job_shards": 1,
                "heterogeneous_eval_capacity_enabled": False,
                "eval_primary_queue_ids": [h20],
                "eval_fallback_queue_ids": [],
                "eval_h20_primary_queue_ids": [h20],
                "eval_h20_fallback_queue_ids": [],
                # The create schema requires both lanes, even in single-job
                # mode. Its combined primary list is H20 then 4090; shard 0
                # selects the first H20 resource. There is no second shard.
                "eval_4090_primary_queue_ids": [rtx4090],
                "eval_4090_fallback_queue_ids": [],
                "service_fallback_queue_ids": [],
                "desired_service_replicas": 1,
            }
        )
    else:
        require(
            mode == "full" and 1 <= concurrency <= 1000 and replicas >= 1,
            "Invalid full capacity request",
        )
        payload.update(
            {
                "episodes_per_task": 100,
                "suite_shards": 10,
                "total_concurrency": concurrency,
                "eval_job_shards": (concurrency + 9) // 10 + (concurrency + 3) // 4,
                "heterogeneous_eval_capacity_enabled": True,
                "desired_service_replicas": replicas,
            }
        )
    rows = expected_episodes(payload)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "create-payload.json", payload)
    write_json(out / "expected-episodes.json", rows)
    write_json(
        out / ("teacher-identity.json" if teacher else "student-identity.json"), source.identity
    )
    write_json(
        out / "preparation.json",
        {
            "prepared_at_utc8": utc8_now(),
            "status": "prepared_not_submitted",
            "mode": mode,
            "model_id": source.definition["model_id"],
            "model_sha256": source.identity["model_sha256"],
            "student_manifest": None if teacher else file_record(source.path / "manifest.json"),
            "source_teacher_model_sha256": contract["teacher_sha256"],
            "expected_episodes": len(rows),
            "expected_episode_keys_sha256": digest(rows),
            "effective_model_execution": "one PyTorch process/model; serial model batch1; "
            + ("original OpenDM fast 10-step Euler" if teacher else "SnapFlow t=1,target=0"),
            "service_runtime_profile": "dexbotic (derived by neutral entry filename)",
            "service_source_entry": file_record(Path(service_code) / entry),
            "not_yet_verified": [
                "image/launch exposes DEXINF_OPENDM_SOURCE pinned checkout",
                "public-size student reload and real request response",
                "normalized inactive platform run and actual generated RGB configuration",
                "provider-level ordinary placement and source snapshot identity",
            ],
        },
    )
    return out


def snapshot(api_base, run_id, out, token=None):
    """Capture only canonical audit fields; never serialize provider commands/secrets."""
    require(not Path(out).exists(), "Snapshot output already exists")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = Request(
        f"{api_base.rstrip('/')}/robotwin2-warp/runs/{quote(run_id, safe='')}",
        headers=headers,
    )
    with urlopen(request, timeout=60) as response:
        run = json.load(response)["run"]
    fields = (
        "id",
        "workload_type",
        "name",
        "status",
        "checkpoint_path",
        "checkpoint_step",
        "service_model_path",
        "service_code_path",
        "service_exp_path",
        "service_image",
        "gateway_url",
        "eval_code_path",
        "eval_image",
        "suites",
        "episodes_per_task",
        "suite_shards",
        "created_at",
    )
    value = {key: run.get(key) for key in fields}
    config = run.get("workload_config", {})
    if isinstance(config, str):
        config = json.loads(config)
    require(isinstance(config, dict), "Invalid Warp workload configuration")
    config_fields = (
        "task_configs",
        "cameras",
        "action_mode",
        "action_horizon",
        "service_chunk_size",
        "output_action_dim",
        "diffusion_steps",
        "public_rgb_encoding",
        "robot_type",
        "instruction_type",
        "skip_redundant_render_updates",
        "curobo_hopper_mode",
        "seed_manifest_path",
        "seed_manifest_version",
        "seed_manifest_sha256",
        "expert_cache_mode",
        "expert_cache_version",
        "expert_cache_dir",
    )
    value["workload_config"] = {key: config[key] for key in config_fields if key in config}
    aggregate = run.get("aggregate") or {}
    value["aggregate"] = {
        key: aggregate[key]
        for key in ("total_episodes", "successful_episodes", "counted_suites")
        if key in aggregate
    }
    item_fields = (
        "id",
        "status",
        "task_name",
        "task_config",
        "trial_start",
        "trial_end",
        "trial_count",
        "total_episodes",
        "successful_episodes",
        "episode_statuses",
        "result_file",
    )
    value["observed_at_utc8"] = utc8_now()
    value["work_items"] = [
        {key: item[key] for key in item_fields if key in item}
        for shard in run.get("eval_shards", [])
        for item in shard.get("tasks", [])
    ]
    write_json(out, value)
    return value


def validate_api(eval_repo, payload, out):
    """Execute the operator's current create function in an isolated database.

    All network/subprocess calls and service provisioning are blocked. Only
    unused PAI path existence and queue metadata are stubbed; this checks the
    actual create schema/seed/benchmark logic, not provider availability.
    """
    from contextlib import ExitStack
    from dataclasses import replace
    from importlib import import_module
    import tempfile
    from unittest import mock

    require(not Path(out).exists(), "Offline validation output already exists")
    eval_repo = Path(eval_repo).resolve(strict=True)
    sys.path.insert(0, str(eval_repo))
    app = import_module("backend.app")
    require(
        Path(app.__file__).resolve() == eval_repo / "backend/app.py",
        "A different Warp backend is already imported",
    )
    submitted = read_json(payload)
    check_placement(submitted)
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(
            mock.patch.object(
                app,
                "CONFIG",
                replace(app.CONFIG, db_path=temp / "eval.sqlite3", job_log_dir=temp / "logs"),
            )
        )
        stack.enter_context(mock.patch.object(app, "ROOT_DIR", temp))
        for name, kwargs in (
            ("ensure_dirs", {}),
            ("load_configured_queue_options", {"return_value": {}}),
            ("pai_remote_path_exists", {"return_value": True}),
            (
                "urlopen",
                {"side_effect": AssertionError("Network forbidden during offline validation")},
            ),
        ):
            stack.enter_context(mock.patch.object(app, name, **kwargs))
        for name in ("run", "Popen"):
            stack.enter_context(
                mock.patch.object(
                    app.subprocess,
                    name,
                    side_effect=AssertionError("Process/provider launch forbidden"),
                )
            )
        scale = stack.enter_context(
            mock.patch.object(app, "scale_libero_warp_v2_services", return_value={})
        )
        app.init_db()
        with app.get_db() as conn:
            conn.executemany(
                "INSERT INTO ssh_docker_queues (id,name,ssh_target,remote_root,capacity,gpu_count,created_at,updated_at) VALUES (?,?,?,?,8,8,?,?)",
                [
                    (q, q, q, str(temp), utc8_now(), utc8_now())
                    for q in sorted(
                        {
                            resource.split(":")[1]
                            for field, resources in submitted.items()
                            if field.endswith("queue_ids")
                            for resource in resources
                            if resource.startswith("ssh_docker:") and resource.count(":") == 2
                        }
                    )
                ],
            )
        run = app.create_libero_warp_v2_run(submitted, workload_type="robotwin2")
        fields = (
            "checkpoint_step",
            "status",
            "eval_primary_queue_ids",
            "eval_resource_id",
            "eval_job_shards",
            "total_concurrency",
            "desired_service_replicas",
            "service_queue_id",
            "auto_submit",
            "service_image",
            "service_code_path",
            "service_exp_path",
            "service_model_path",
        )
        evidence = {
            "offline_only": True,
            "checked_at_utc8": utc8_now(),
            "status": "passed",
            "actual_function": "create_libero_warp_v2_run",
            "backend": file_record(app.__file__),
            "payload": file_record(payload),
            "normalized": {k: run[k] for k in fields},
            "workload_config": run["workload_config"],
            "expected_episodes": len(run["suite_status"]) * run["episodes_per_task"],
            "eval_shard_gpu_types": [s["gpu_type"] for s in run["eval_shards"]],
            "service_provision_calls_intercepted": scale.call_count,
            "stubbed_external_dependencies": [
                "unused PAI code-path existence",
                "queue metadata",
                "service provisioning",
            ],
            "network_and_provider_commands_forbidden": True,
            "isolated_temporary_database": True,
        }
        write_json(out, evidence)
    return evidence


def export_record(
    run_snapshot,
    student,
    health,
    *,
    result_root,
    out,
    phase="selection",
    teacher=False,
    record_version=1,
    asset_alias_audit=None,
):
    require(
        type(record_version) is int and record_version in (1, 2),
        "Unsupported evaluation record version",
    )
    require(
        record_version == 2 or asset_alias_audit is None,
        "Asset alias proofs require explicit record version 2",
    )
    run = read_json(run_snapshot)
    require(phase in {"selection", "confirmation"}, "Invalid evaluation phase")
    require(not teacher or phase == "confirmation", "Teacher records are confirmation only")
    source, manifest, contract = model_contract(student, teacher=teacher)
    health_path = health
    health = read_json(health)
    require(
        health.get("backend") == contract["backend"],
        "Wrong served runtime",
    )
    require(
        health.get("ready") is True and health.get("public_rgb_encoding_required") is True,
        "Reference health contract is not ready/public RGB",
    )
    require(
        health.get("source_model_sha256") == contract["teacher_sha256"],
        "Served teacher provenance differs from the student",
    )
    require(
        health.get("reference_entry_sha256")
        == file_record(Path(run["service_code_path"]) / contract["entry"])["sha256"],
        "Served reference entry differs from the declared service source",
    )
    if teacher:
        require(
            health.get("shared_transport_sha256")
            == file_record(Path(run["service_code_path"]) / ENTRY)["sha256"],
            "Served teacher transport differs from the declared service source",
        )
    sampling_health = (
        {"sampling_method": "legacy_euler", "target_time_embedding": False}
        if teacher
        else {"current_time": 1, "target_time": 0}
    )
    for key, expected in {
        "model_sha256": source.identity["model_sha256"],
        "model_id": "dm05-robotwin2",
        "weights_sha256": source.identity["files"]["model.safetensors"]["sha256"],
        "diffusion_steps": contract["steps"],
        **sampling_health,
        "chunk_size": 50,
        "action_dim": 14,
        "state_dim": 14,
    }.items():
        require(health.get(key) == expected, f"Health identity mismatch: {key}")
    require(
        run["status"] == "succeeded" and run["workload_type"] == "robotwin2",
        "Run is not completed RoboTwin2",
    )
    require(
        Path(run["service_model_path"]).resolve() == source.path,
        "Run served a different model path",
    )
    cfg = run["workload_config"]
    require(
        cfg.get("public_rgb_encoding") is True and cfg.get("diffusion_steps") == contract["steps"],
        "Run does not identify the required step count/public RGB evaluation",
    )
    require(
        cfg.get("cameras") == CAMERAS
        and cfg.get("action_mode") == "absolute"
        and cfg.get("action_horizon") == cfg.get("service_chunk_size") == 50
        and cfg.get("output_action_dim") == 14,
        "Run policy contract mismatch",
    )
    expected = expected_episodes(
        {
            **cfg,
            "tasks": run["suites"],
            "eval_code_path": run["eval_code_path"],
            "episodes_per_task": run["episodes_per_task"],
        }
    )
    expected_by_key = {(x["task"], x["setting"], x["trial_index"]): x["seed"] for x in expected}
    root = Path(result_root).resolve(strict=True)
    require(root.name == run["id"], "Result root must be the exact run directory")
    rows, records, seen, ids = [], [], set(), set()
    for item in run["work_items"]:
        require(
            item["id"] not in ids and item["status"] == "succeeded",
            "Duplicate or incomplete selected work item",
        )
        ids.add(item["id"])
        file = Path(item["result_file"]).resolve(strict=True)
        relative = file.relative_to(root)
        result = read_json(file)
        count = item["trial_count"]
        require(
            type(count) is int
            and count > 0
            and item["trial_end"] == item["trial_start"] + count - 1,
            "Malformed selected trial interval",
        )
        for key, value in {
            "task": item["task_name"],
            "task_config": item["task_config"],
            "trial_start": item["trial_start"],
            "trial_end": item["trial_end"],
            "total_episodes": count,
            "successful_episodes": item["successful_episodes"],
        }.items():
            require(
                result.get(key) == value,
                f"Selected result does not match canonical {key}",
            )
        require(result.get("public_rgb_encoding") is True, "Wrong-color result excluded")
        labels, seeds = item["episode_statuses"], result["seeds"]
        require(
            item["total_episodes"] == count == len(labels) == len(seeds),
            "Partial labels/result",
        )
        require(
            set(labels) <= {"success", "failed"}
            and labels.count("success") == result["successful_episodes"],
            "Ordered outcome labels disagree with selected result aggregate",
        )
        for offset, (seed, label) in enumerate(zip(seeds, labels)):
            key = item["task_name"], item["task_config"], item["trial_start"] + offset
            require(
                key not in seen and expected_by_key.get(key) == seed and type(seed) is int,
                "Duplicate, unexpected or wrong-manifest episode",
            )
            seen.add(key)
            rows.append(
                {
                    "task": key[0],
                    "setting": key[1],
                    "trial_index": key[2],
                    "seed": seed,
                    "success": label == "success",
                }
            )
        records.append(
            {
                "work_item_id": item["id"],
                "result_file": str(relative),
                **file_record(file),
                "ordered_episode_statuses": labels,
                "seeds": seeds,
            }
        )
    require(seen == set(expected_by_key), "Incomplete exact task/setting/trial coverage")
    require(
        run["aggregate"].get("total_episodes") == len(rows)
        and run["aggregate"].get("successful_episodes") == sum(row["success"] for row in rows),
        "Run aggregate disagrees with audited accepted episodes",
    )
    rows.sort(key=lambda x: (x["task"], x["setting"], x["trial_index"]))
    groups = [
        {"task": task, "setting": setting, "episodes": run["episodes_per_task"]}
        for task in sorted(run["suites"])
        for setting in SETTINGS
    ]
    settings = {
        key: cfg.get(key)
        for key in (
            "task_configs",
            "cameras",
            "action_mode",
            "robot_type",
            "action_horizon",
            "instruction_type",
            "public_rgb_encoding",
            "skip_redundant_render_updates",
            "curobo_hopper_mode",
        )
    }
    settings["task_settings"] = groups
    full = len(run["suites"]) == 50 and run["episodes_per_task"] == 100 and len(rows) == 10000
    record = {
        "schema_version": 1,
        "kind": "snapflow_evaluation" if full else "snapflow_smoke_evaluation",
        "model_id": "dm05-robotwin2",
        "model_sha256": source.identity["model_sha256"],
        "phase": phase,
        "status": "completed",
        "run_id": run["id"],
        "exported_at_utc8": utc8_now(),
        "protocol": {
            "evaluator_sha256": file_record(
                Path(run["eval_code_path"]) / "ROBOTWIN2_WARP_SNAPSHOT.json"
            )["sha256"],
            "settings_sha256": digest(settings),
            "noise_protocol": health["noise_protocol"],
            "task_settings": groups,
        },
        "episodes": [
            {key: row[key] for key in ("task", "setting", "seed", "success")} for row in rows
        ],
        "evidence": {
            "seed_manifest_sha256": cfg["seed_manifest_sha256"],
            "expert_cache_version": cfg.get("expert_cache_version"),
            "evaluated_role": "teacher" if teacher else "student",
            "result_sources": records,
            "health": health,
            "run_snapshot": file_record(run_snapshot),
            "outcome_source": "Canonical API work-item ordered episode_statuses paired with selected result seeds",
            "validation_scope": "artifact identity and exact selected episode coverage; independent runtime audit and confirmation remain required",
            "release_quality": "not_certified",
        },
    }
    if record_version == 2:
        from dexinf.distill.evaluation_identity import (
            build_record_identity,
            validate_record_identity,
        )

        execution_sha, execution_proof = build_record_identity(
            run,
            root,
            record["episodes"],
            run_snapshot=run_snapshot,
            health_path=health_path,
            asset_alias_audit=asset_alias_audit,
        )
        record["schema_version"] = 2
        record["protocol"]["identity_version"] = 2
        record["protocol"]["evaluator_sha256"] = execution_sha
        record["evidence"]["execution_identity_v2"] = execution_proof
        validate_record_identity(record)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "evaluation.json", record)
    with (out / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        out / "summary.json",
        {
            "episodes": len(rows),
            "successes": sum(row["success"] for row in rows),
            "model_sha256": source.identity["model_sha256"],
            "run_id": run["id"],
            "full_selection_coverage": full,
            "release_quality": "not_certified",
        },
    )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--student", "--model", dest="student", required=True)
    p.add_argument(
        "--teacher", action="store_true", help="Prepare original 10-step teacher confirmation"
    )
    p.add_argument(
        "--template",
        required=True,
        help="Warp create template with approved H20, 4090 and service placement for this site",
    )
    for name in ("service-code", "service-image", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--concurrency", type=int, default=100)
    p.add_argument("--replicas", type=int, default=8)
    p = commands.add_parser("snapshot")
    p.add_argument("--api-base", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("validate-api")
    for name in ("eval-repo", "payload", "out"):
        p.add_argument(f"--{name}", required=True)
    p = commands.add_parser("export")
    p.add_argument("--student", "--model", dest="student", required=True)
    p.add_argument(
        "--teacher", action="store_true", help="Audit an original-model confirmation record"
    )
    for name in ("run-snapshot", "health", "result-root", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--phase", choices=["selection", "confirmation"], default="selection")
    p.add_argument("--record-version", type=int, choices=[1, 2], default=1)
    p.add_argument(
        "--asset-alias-audit", help="Explicit verified two-field resource path audit for v2"
    )
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "snapshot":
        import os

        snapshot(**args, token=os.environ.get("WARPV2_TOKEN"))
    elif command == "validate-api":
        print(json.dumps(validate_api(**args), indent=2))
    elif command == "prepare":
        print(prepare(**args))
    else:
        print(export_record(**args))


if __name__ == "__main__":
    main()
