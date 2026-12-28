"""Offline source/config/result identity fixtures; no simulator or GPU access."""

import copy
from pathlib import Path
import shutil

import pytest

from dexinf.artifacts import canonical_digest, file_record, read_json, write_json
from dexinf.distill.evaluation_identity import (
    FIXED,
    source_execution_proof,
    validate_record_identity,
)
from dexinf.distill.selection import select_checkpoint
from dexinf.models import resolve_model, get_definition
from test_warp_robotwin import case, warp  # shared loader-valid model fixture


def setup_source(case):
    teacher = case["tmp"] / "teacher"
    shutil.copytree(case["student"], teacher)
    manifest = read_json(teacher / "manifest.json")
    manifest.update(variant="base", definition=get_definition("dm05-robotwin2"))
    manifest["effective_config"]["dexinfer"]["sampling"] = manifest["definition"]["sampling"]
    manifest.pop("distillation")
    write_json(teacher / "manifest.json", manifest)
    teacher_model = resolve_model(teacher)
    student_manifest = read_json(case["student"] / "manifest.json")
    student_manifest["source"] = teacher_model.identity
    write_json(case["student"] / "manifest.json", student_manifest)
    case["teacher"] = teacher
    case["teacher_model"] = teacher_model
    case["health"].update(
        source_model_sha256=teacher_model.identity["model_sha256"],
        source_weights_sha256=teacher_model.identity["files"]["model.safetensors"]["sha256"],
        cameras=warp.CAMERAS,
        action_mode="absolute",
        precision_policy="bf16_mixed",
        opendm_exp_sha256="6" * 64,
        opendm_transforms_sha256="7" * 64,
    )
    write_json(case["tmp"] / "health.json", case["health"])
    (case["service"] / warp.TEACHER_ENTRY).write_text("# locked original teacher entry\n")
    code = case["evaluator"]
    for name in (
        "evaluation/policies/robotwin2_vla_agent.py",
        "evaluation/run_robotwin2_evaluation.py",
    ):
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# locked fixture evaluator\n")
    assets = case["tmp"] / "assets"
    folder = assets / "embodiments/aloha-agilex"
    folder.mkdir(parents=True)
    (folder / "model.urdf").write_text("fixture urdf")
    (folder / "collision.yml").write_text("fixture collision")
    template = (
        "robot_cfg:\n  kinematics:\n"
        "    urdf_path: ${ASSETS_PATH}/assets/embodiments/aloha-agilex/model.urdf\n"
        "    collision_spheres: ${ASSETS_PATH}/assets/embodiments/aloha-agilex/collision.yml\n"
        "    numerical_setting: 1\n"
    )
    (folder / "curobo_left_tmp.yml").write_text(template)
    (folder / "curobo_left.yml").write_text(template.replace("${ASSETS_PATH}", str(case["tmp"])))
    (code / "assets").symlink_to(assets, target_is_directory=True)
    extension = case["tmp"] / "extension.so"
    extension.write_bytes(b"fixture shared object")
    case["lock"] = {
        "files": {},
        "external_bindings": {
            "assets": {
                "path": str(assets),
                "critical_configs": {
                    "embodiments/aloha-agilex/" + name: file_record(folder / name)
                    for name in ("model.urdf", "collision.yml", "curobo_left.yml")
                },
                "object_directories": [],
                "background_subdirectories": [],
                "embodiments": [],
            },
            "curobo_hopper_extension": {"path": str(extension), **file_record(extension)},
        },
    }
    return case


def prepare_round(case, *, name="selection", seed=100, full=False):
    run = copy.deepcopy(case["run"])
    run["id"] = name
    root = case["tmp"] / name
    root.mkdir()
    code = case["tmp"] / (name + "-evaluator")
    shutil.copytree(case["evaluator"], code, symlinks=True)
    case["roundcode"] = code
    run["eval_code_path"] = str(code)
    tasks = case["template"]["tasks"] if full else case["template"]["tasks"][:2]
    count = 100 if full else 2
    run.update(
        suites=tasks,
        episodes_per_task=count,
        work_items=[],
        gateway_url=f"http://127.0.0.1:1234/runs/{name}/process_frame",
        eval_image="example.invalid/eval@sha256:" + "1" * 64,
        service_image="example.invalid/service@sha256:" + "2" * 64,
    )
    version = "fixture-" + name
    manifest_path = f".warpv2_seed_manifests/{version}/manifest.json"
    manifest = {
        "schema_version": 1,
        "manifest_version": version,
        "source": {"type": "robotwin2_expert_cache", "cache_version": version},
        "task_configs": [
            {"task_name": task, "task_config": setting, "seeds": list(range(seed, seed + count))}
            for task in tasks
            for setting in warp.SETTINGS
        ],
    }
    write_json(code / manifest_path, manifest)
    lock = copy.deepcopy(case["lock"])
    lock["files"] = {str(p.relative_to(code)): file_record(p) for p in code.rglob("*.py")}
    lock["files"][manifest_path] = file_record(code / manifest_path)
    write_json(code / "ROBOTWIN2_WARP_SNAPSHOT.json", lock)
    run["workload_config"].update(
        seed_manifest_path=manifest_path,
        seed_manifest_version=version,
        seed_manifest_sha256=file_record(code / manifest_path)["sha256"],
        expert_cache_mode="readwrite" if name == "selection" else "readonly",
        expert_cache_version=version,
        expert_cache_dir=str(case["tmp"] / (name + "-cache")),
        instruction_type="seen",
        robot_type="Aloha RoboTwin2",
    )
    attempt = root / "attempts/attempt1"
    (attempt / "scripts").mkdir(parents=True)
    (attempt / "scripts/robotwin2_shard.py").write_text("# fixed script reads argv[1]\n")
    for i, group in enumerate(manifest["task_configs"]):
        task, setting = group["task_name"], group["task_config"]
        result_path = attempt / f"results/group-{i}/results.json"
        result = {
            "task": task,
            "task_config": setting,
            "trial_start": 0,
            "trial_end": count - 1,
            "total_episodes": count,
            "successful_episodes": count,
            "seeds": group["seeds"],
            "public_rgb_encoding": True,
        }
        write_json(result_path, result)
        item = {
            "id": str(i),
            "status": "succeeded",
            "task_name": task,
            "task_config": setting,
            "trial_start": 0,
            "trial_end": count - 1,
            "trial_count": count,
            "total_episodes": count,
            "successful_episodes": count,
            "episode_statuses": ["success"] * count,
            "result_file": str(result_path),
        }
        run["work_items"].append(item)
        config = {key: run["workload_config"].get(key) for key in FIXED}
        config.update(
            inference_timeout_sec=300, inference_retry_sec=5, fixed_seed_setup_max_attempts=20
        )
        config.update(
            code_path=str(code),
            result_path=str(result_path),
            suite=task + "__config__" + setting,
            task=task,
            task_config=setting,
            ckpt_setting="robotwin2_warp_v2_" + name,
            endpoint=run["gateway_url"],
            shard_id=0,
            trial_start=0,
            trial_count=count,
            seeds=group["seeds"],
            seed_start=seed,
            eval_gpu_index=0,
            process_index=i,
        )
        for key in ("expert_cache_mode", "expert_cache_version", "expert_cache_dir"):
            config[key] = run["workload_config"][key]
        write_json(attempt / f"configs/{i}.json", config)
    total = len(run["work_items"]) * count
    run["aggregate"] = {"total_episodes": total, "successful_episodes": total}
    write_json(case["tmp"] / (name + ".json"), run)
    return run, root


def export(case, run, root, name=None, teacher=False):
    out = case["tmp"] / (name or (run["id"] + "-export"))
    write_json(case["tmp"] / (run["id"] + ".json"), run)
    health_path = case["tmp"] / "health.json"
    if teacher:
        model = case["teacher_model"]
        run["service_model_path"] = str(case["teacher"])
        run["workload_config"]["diffusion_steps"] = 10
        health = {
            **case["health"],
            "backend": "python_opendm_fast_teacher_evaluation_only",
            "model_sha256": model.identity["model_sha256"],
            "source_model_sha256": model.identity["model_sha256"],
            "diffusion_steps": 10,
            "sampling_method": "legacy_euler",
            "target_time_embedding": False,
            "reference_entry_sha256": file_record(case["service"] / warp.TEACHER_ENTRY)["sha256"],
        }
        health.pop("current_time")
        health.pop("target_time")
        health_path = case["tmp"] / "teacher-health.json"
        write_json(health_path, health)
    write_json(case["tmp"] / (run["id"] + ".json"), run)
    warp.export_record(
        case["tmp"] / (run["id"] + ".json"),
        case["teacher"] if teacher else case["student"],
        health_path,
        result_root=root,
        out=out,
        teacher=teacher,
        phase="selection" if run["id"] == "selection" else "confirmation",
        record_version=2,
    )
    return read_json(out / "evaluation.json")


def test_v2_disjoint_manifest_same_execution_and_complete_selection(case):
    setup_source(case)
    run1, root1 = prepare_round(case, full=True)
    selection = export(case, run1, root1)
    run2, root2 = prepare_round(case, name="confirmation", seed=1000, full=True)
    confirmation = export(case, run2, root2)
    assert selection["protocol"] == confirmation["protocol"]
    assert (
        selection["evidence"]["execution_identity_v2"]["source_provenance"]["raw_snapshot"]
        != confirmation["evidence"]["execution_identity_v2"]["source_provenance"]["raw_snapshot"]
    )
    training = case["tmp"] / "training"
    training.mkdir()
    shutil.copytree(case["student"], training / "checkpoint-1")
    model = resolve_model(training / "checkpoint-1")
    write_json(
        training / "run.json",
        {
            "kind": "snapflow_training_run",
            "status": "completed",
            "model_id": "dm05-robotwin2",
            "source": case["teacher_model"].identity,
            "checkpoints": [
                {
                    "path": "checkpoint-1",
                    "step": 1,
                    "model_sha256": model.identity["model_sha256"],
                    "manifest_sha256": file_record(training / "checkpoint-1/manifest.json")[
                        "sha256"
                    ],
                }
            ],
        },
    )
    run3, root3 = prepare_round(case, name="teacher-confirmation", seed=1000, full=True)
    teacher = export(case, run3, root3, teacher=True)
    assert teacher["protocol"] == confirmation["protocol"]
    selected = select_checkpoint(training, [selection], confirmation, teacher)
    assert read_json(selected)["release_quality_status"] == "not_certified"
    # Reusing the selection manifest for both confirmation roles still fails.
    overlap_run, overlap_root = prepare_round(case, name="overlap", full=True)
    overlapping = export(case, overlap_run, overlap_root)
    overlap_teacher_run, overlap_teacher_root = prepare_round(
        case, name="overlap-teacher", full=True
    )
    teacher_overlap = export(case, overlap_teacher_run, overlap_teacher_root, teacher=True)
    with pytest.raises(ValueError, match="independent"):
        select_checkpoint(
            training, [selection], overlapping, teacher_overlap, out=training / "bad.json"
        )
    for field in ("eval_image", "service_image"):
        changed = copy.deepcopy(confirmation)
        execution = changed["evidence"]["execution_identity_v2"]["execution"]
        execution[field] = "example.invalid/changed@sha256:" + "3" * 64
        changed["protocol"]["evaluator_sha256"] = canonical_digest(execution)
        with pytest.raises(ValueError, match="Retained image"):
            select_checkpoint(training, [selection], changed, teacher, out=training / "bad.json")
    changed = copy.deepcopy(confirmation)
    execution = changed["evidence"]["execution_identity_v2"]["execution"]
    execution["source"]["source_files"]["evaluation/run_robotwin2_evaluation.py"]["sha256"] = (
        "9" * 64
    )
    changed["protocol"]["evaluator_sha256"] = canonical_digest(execution)
    with pytest.raises(ValueError, match="Retained evaluator"):
        select_checkpoint(training, [selection], changed, teacher, out=training / "bad.json")
    legacy = copy.deepcopy(selection)
    legacy["schema_version"] = 1
    with pytest.raises(ValueError, match="Legacy records"):
        select_checkpoint(training, [legacy], confirmation, teacher, out=training / "bad.json")
    # Both rounds may be internally valid yet use different shared policy code.
    changed_run, changed_root = prepare_round(case, name="changed-frontend", seed=1000, full=True)
    service = case["tmp"] / "changed-service"
    shutil.copytree(case["service"], service)
    entry = service / warp.ENTRY
    entry.write_text("# a different shared frontend implementation\n")
    changed_run["service_code_path"] = str(service)
    snapshot = case["tmp"] / "changed-frontend.json"
    write_json(snapshot, changed_run)
    health = {**case["health"], "reference_entry_sha256": file_record(entry)["sha256"]}
    health_path = case["tmp"] / "changed-health.json"
    write_json(health_path, health)
    out = case["tmp"] / "changed-frontend-export"
    warp.export_record(
        snapshot,
        case["student"],
        health_path,
        result_root=changed_root,
        out=out,
        phase="confirmation",
        record_version=2,
    )
    changed_record = read_json(out / "evaluation.json")
    with pytest.raises(ValueError, match="preserve evaluator"):
        select_checkpoint(training, [selection], changed_record, teacher, out=training / "bad.json")


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_config",
        "unknown_config",
        "wrong_seed",
        "wrong_code",
        "different_script",
        "missing_result",
        "wrong_endpoint",
    ],
)
def test_selected_runtime_linkage_rejects_changes(case, mutation):
    setup_source(case)
    run, root = prepare_round(case)
    config_path = root / "attempts/attempt1/configs/0.json"
    if mutation == "missing_config":
        config_path.unlink()
    elif mutation == "missing_result":
        Path(run["work_items"][0]["result_file"]).unlink()
    elif mutation == "different_script":
        other = root / "attempts/attempt2"
        shutil.copytree(root / "attempts/attempt1", other)
        result = other / "results/group-0/results.json"
        run["work_items"][0]["result_file"] = str(result)
        config = read_json(config_path)
        config["result_path"] = str(result)
        write_json(other / "configs/0.json", config)
        (other / "scripts/robotwin2_shard.py").write_text("# changed policy\n")
    else:
        config = read_json(config_path)
        if mutation == "unknown_config":
            config["new_policy_behavior"] = True
        elif mutation == "wrong_seed":
            config["seeds"][0] += 1
        elif mutation == "wrong_endpoint":
            config["endpoint"] = "http://127.0.0.1:1234/other-model/process_frame"
        else:
            config["code_path"] = str(case["service"])
        write_json(config_path, config)
    with pytest.raises((ValueError, FileNotFoundError)):
        export(case, run, root)


def test_source_code_and_unlisted_import_changes_fail(case):
    setup_source(case)
    prepare_round(case)
    code = case["roundcode"]
    source_execution_proof(code)
    added = code / "evaluation/extra.py"
    added.write_text("# injection")
    with pytest.raises(ValueError, match="Uninventoried"):
        source_execution_proof(code)
    added.unlink()
    (code / "evaluation/run_robotwin2_evaluation.py").write_text("# changed")
    with pytest.raises(ValueError, match="Content changed"):
        source_execution_proof(code)


def test_v2_label_only_upgrade_and_missing_proof_rejected(case):
    setup_source(case)
    run, root = prepare_round(case)
    record = export(case, run, root)
    for mutation in ("missing_proof", "missing_selected", "outcome", "digest"):
        changed = copy.deepcopy(record)
        if mutation == "missing_proof":
            changed["evidence"].pop("execution_identity_v2")
        elif mutation == "missing_selected":
            changed["evidence"]["execution_identity_v2"]["selected_runtime"].pop()
        elif mutation == "outcome":
            changed["episodes"][0]["success"] = False
        else:
            changed["protocol"]["evaluator_sha256"] = "f" * 64
        with pytest.raises(ValueError):
            validate_record_identity(changed)


def test_student_cannot_be_relabelled_as_teacher(case):
    setup_source(case)
    run, root = prepare_round(case, name="confirmation")
    record = export(case, run, root)
    record["model_sha256"] = case["teacher_model"].identity["model_sha256"]
    record["evidence"]["evaluated_role"] = "teacher"
    record["evidence"]["health"].update(diffusion_steps=10, target_time_embedding=False)
    with pytest.raises(ValueError, match="Embedded health|actual model package"):
        validate_record_identity(record)


def test_editing_all_embedded_seeds_cannot_forge_independent_confirmation(case):
    setup_source(case)
    run, root = prepare_round(case)
    record = export(case, run, root)
    record["phase"] = "confirmation"
    proof = record["evidence"]["execution_identity_v2"]
    for row in record["episodes"]:
        row["seed"] += 900000000
    for row in record["evidence"]["result_sources"] + proof["selected_runtime"]:
        row["seeds"] = [seed + 900000000 for seed in row["seeds"]]
    for row in proof["round"]["seed_manifest"]["task_configs"]:
        row["seeds"] = [seed + 900000000 for seed in row["seeds"]]
    proof["round"]["seed_manifest_content_sha256"] = canonical_digest(
        proof["round"]["seed_manifest"]
    )
    with pytest.raises(ValueError, match="retained selected files|actual retained bytes"):
        validate_record_identity(record)


def test_v2_consumption_requires_retained_files(case):
    setup_source(case)
    run, root = prepare_round(case)
    record = export(case, run, root)
    Path(run["work_items"][0]["result_file"]).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_record_identity(record)


def test_aliases_require_exact_two_field_raw_and_target_proof(case):
    setup_source(case)
    prepare_round(case)
    code, assets = case["roundcode"], case["tmp"] / "assets"
    path = assets / "embodiments/aloha-agilex/curobo_left.yml"
    before = path.read_text()
    old = file_record(path)
    alias = case["tmp"] / "alias"
    alias.mkdir()
    (alias / "assets").symlink_to(assets)
    current = before.replace(str(case["tmp"]) + "/assets/", str(alias) + "/assets/")
    path.write_text(current)
    fields = []
    for field, suffix in (("urdf_path", "model.urdf"), ("collision_spheres", "collision.yml")):
        relative = "assets/embodiments/aloha-agilex/" + suffix
        fields.append(
            {
                "field": "robot_cfg.kinematics." + field,
                "parent_value": str(case["tmp"] / relative),
                "observed_value": str(alias / relative),
                "referenced_content": file_record(case["tmp"] / relative),
            }
        )
    proof = case["tmp"] / "aliases.json"
    write_json(
        proof,
        {
            "rows": [
                {
                    "path": str(path.relative_to(assets)),
                    "parent_expected_raw": old,
                    "observed_raw": file_record(path),
                    "fields": fields,
                    "template": file_record(path.with_name("curobo_left_tmp.yml")),
                    "only_two_path_field_values_differ": True,
                }
            ]
        },
    )
    with pytest.raises(ValueError, match="explicit alias audit"):
        source_execution_proof(code)
    source_execution_proof(code, asset_alias_audit=proof)
    path.write_text(current.replace("numerical_setting: 1", "numerical_setting: 2"))
    with pytest.raises(ValueError, match="Non-path"):
        source_execution_proof(code, asset_alias_audit=proof)
