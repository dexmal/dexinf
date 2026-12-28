"""Selection rejects incomplete quality evidence and selection-set reuse."""

import copy

import pytest

from dexinf.distill._io import (
    file_record,
    hash_file,
    model_digest,
    read_json,
    write_json,
)
from dexinf.distill.selection import export_selected, select_checkpoint
from dexinf.models import get_definition, resolve_model


def _evaluation(sha, phase, start_seed=0, failures=0, model_id="dm05-libero"):
    robotwin = model_id == "dm05-robotwin2"
    settings = (
        ["demo_clean", "demo_randomized"]
        if robotwin
        else ["libero_10", "libero_goal", "libero_object", "libero_spatial"]
    )
    per_group = 100 if robotwin else 50
    groups = [
        {"task": f"task-{i}", "setting": setting, "episodes": per_group}
        for setting in settings
        for i in range(50 if robotwin else 10)
    ]
    episodes = [
        {
            "task": group["task"],
            "setting": group["setting"],
            "seed": start_seed + i,
            "success": True,
        }
        for group in groups
        for i in range(per_group)
    ]
    for episode in episodes[:failures]:
        episode["success"] = False
    return {
        "schema_version": 1,
        "kind": "snapflow_evaluation",
        "status": "completed",
        "model_id": model_id,
        "model_sha256": sha,
        "phase": phase,
        "protocol": {
            "evaluator_sha256": "a" * 64,
            "settings_sha256": "b" * 64,
            "noise_protocol": "request-local independent noise, episode-key paired",
            "task_settings": groups,
        },
        "episodes": episodes,
    }


def _run(tmp_path, model_id="dm05-libero"):
    root = tmp_path / "run"
    root.mkdir()
    checkpoints = []
    for step in (1, 2):
        candidate = root / f"checkpoint-{step}"
        candidate.mkdir()
        (candidate / "model.safetensors").write_bytes(f"test artifact {step}".encode())
        for name in (
            "config.json",
            "norm_stats.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
        ):
            write_json(candidate / name, {})
        (candidate / "chat_template.jinja").write_text("fixture")
        write_json(candidate / "config.json", {"model_type": "dm05", "action_dim": 32})
        definition = get_definition(model_id)
        definition["sampling"] = {"method": "snapflow1", "steps": 1}
        effective = {
            "model_type": "dm05",
            "action_dim": 32,
            "chunk_size": definition["chunk_size"],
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
        manifest = {
            "schema_version": 1,
            "kind": "model_package",
            "model_id": model_id,
            "family": "dm05",
            "variant": "snapflow1",
            "definition": definition,
            "effective_config": effective,
            "source": {"model_sha256": "parent"},
            "files": {path.name: file_record(path) for path in candidate.iterdir()},
        }
        write_json(candidate / "manifest.json", manifest)
        checkpoints.append(
            {
                "path": candidate.name,
                "step": step,
                "manifest_sha256": hash_file(candidate / "manifest.json"),
                "model_sha256": model_digest(manifest),
            }
        )
    write_json(
        root / "run.json",
        {
            "kind": "snapflow_training_run",
            "status": "completed",
            "model_id": model_id,
            "source": {"model_sha256": "parent"},
            "checkpoints": checkpoints,
        },
    )
    records = [
        _evaluation(c["model_sha256"], "selection", failures=2 - c["step"], model_id=model_id)
        for c in checkpoints
    ]
    confirmation = _evaluation(
        checkpoints[1]["model_sha256"],
        "confirmation",
        start_seed=100,
        failures=5,
        model_id=model_id,
    )
    baseline = _evaluation("parent", "confirmation", start_seed=100, failures=5, model_id=model_id)
    return root, records, confirmation, baseline


def test_complete_confirmation_and_export(tmp_path):
    root, records, confirmation, baseline = _run(tmp_path)
    selected = select_checkpoint(root, records, confirmation, baseline)
    payload = read_json(selected)
    assert payload["selected"]["step"] == 2
    assert payload["native_quality_status"] == "not_evaluated"
    assert payload["status"] == "confirmed_from_supplied_records"
    assert payload["protocol_status"] == "expected_episode_manifest_not_verified"
    assert payload["release_quality_status"] == "not_certified"
    exported = export_selected(selected, tmp_path / "export")
    assert (exported / "model.safetensors").read_bytes() == b"test artifact 2"
    assert read_json(exported / "manifest.json")["selection"]["selected"]["step"] == 2
    assert resolve_model(exported).identity["model_sha256"] == payload["selected"]["model_sha256"]


def test_stricter_selection_policy_applies_minimum_delta(tmp_path):
    from dexinf.models import load_recipe

    root, records, confirmation, baseline = _run(tmp_path)
    policy = load_recipe("dm05-libero/selection-confirmation")
    policy["minimum_delta_successes"] = 1
    with pytest.raises(ValueError, match="minimum_delta_successes"):
        select_checkpoint(root, records, confirmation, baseline, protocol=policy)
    confirmation["episodes"][0]["success"] = True
    path = select_checkpoint(root, records, confirmation, baseline, protocol=policy)
    assert read_json(path)["confirmation"]["delta_successes"] == 1
    export_selected(path, tmp_path / "export")


@pytest.mark.parametrize(
    "change",
    [
        {"require_disjoint_selection_confirmation": False},
        {"episodes": 1999},
        {"suite": "smoke"},
        {"minimum_delta_successes": -1},
        {"minimum_delta_successes": True},
        {"unimplemented_stricter_rule": True},
    ],
)
def test_unsupported_or_weakened_policy_is_rejected(tmp_path, change):
    from dexinf.models import load_recipe

    root, records, confirmation, baseline = _run(tmp_path)
    policy = load_recipe("dm05-libero/selection-confirmation")
    policy.update(change)
    with pytest.raises(ValueError):
        select_checkpoint(root, records, confirmation, baseline, protocol=policy)


@pytest.mark.parametrize(
    "error",
    [
        "missing_candidate",
        "short",
        "reused",
        "drop",
        "wrong_model",
        "duplicate",
        "wrong_baseline",
    ],
)
def test_bad_quality_evidence_cannot_select(tmp_path, error):
    root, records, confirmation, baseline = _run(tmp_path)
    if error == "missing_candidate":
        records.pop()
    elif error == "short":
        records[0]["episodes"].pop()
    elif error == "reused":
        confirmation = _evaluation(confirmation["model_sha256"], "confirmation")
        baseline = _evaluation("parent", "confirmation")
    elif error == "drop":
        confirmation["episodes"][5]["success"] = False
    elif error == "wrong_model":
        confirmation["model_sha256"] = "wrong"
    elif error == "duplicate":
        records[0]["episodes"][1] = copy.deepcopy(records[0]["episodes"][0])
    elif error == "wrong_baseline":
        baseline["protocol"]["settings_sha256"] = "wrong"
    with pytest.raises(ValueError):
        select_checkpoint(root, records, confirmation, baseline)
    assert not (root / "selection.json").exists()


def test_modified_selection_or_weight_fails_export(tmp_path):
    root, records, confirmation, baseline = _run(tmp_path)
    path = select_checkpoint(root, records, confirmation, baseline)
    value = read_json(path)
    value["confirmation"]["candidate"]["successes"] += 1
    with pytest.raises(ValueError, match="altered"):
        export_selected(value, tmp_path / "bad")
    (root / value["selected"]["path"] / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        export_selected(path, tmp_path / "bad")


@pytest.mark.parametrize("unbound", ["model.safetensors", "extra.jinja"])
def test_selection_uses_actual_loader_asset_inventory(tmp_path, unbound):
    root, records, confirmation, baseline = _run(tmp_path)
    candidate = root / "checkpoint-1"
    if unbound == "model.safetensors":
        manifest = read_json(candidate / "manifest.json")
        (candidate / "unused.safetensors").write_bytes(b"unrelated")
        manifest["files"].pop("model.safetensors")
        manifest["files"]["unused.safetensors"] = file_record(candidate / "unused.safetensors")
        write_json(candidate / "manifest.json", manifest)
    else:
        (candidate / unbound).write_text("loader-visible unbound asset")
    with pytest.raises(ValueError, match="inventory|bound"):
        select_checkpoint(root, records, confirmation, baseline)


def test_confirm_earlier_candidate_and_export_while_training_advances(tmp_path):
    root, records, _, baseline = _run(tmp_path)
    run = read_json(root / "run.json")
    later = run["checkpoints"].pop()
    run.update(status="running", optimizer_steps=2, recipe={"steps": 30000})
    write_json(root / "run.json", run)
    confirm = _evaluation(records[0]["model_sha256"], "confirmation", start_seed=100, failures=5)
    with pytest.raises(ValueError, match="completed training run"):
        select_checkpoint(root, records[:1], confirm, baseline)
    path = select_checkpoint(root, records[:1], confirm, baseline, through_step=1)
    selected = read_json(path)
    assert selected["selected"]["step"] == 1
    assert len(selected["candidates"]) == 1
    assert selected["training_stop"] == "not_requested_by_selection"
    run["checkpoints"].append(later)
    run.update(
        status="completed",
        optimizer_steps=30000,
        sample_exposures=1920000,
        finished_at_utc8="2026-09-16T10:00:00+08:00",
    )
    write_json(root / "run.json", run)
    exported = export_selected(path, tmp_path / "export")
    assert (exported / "model.safetensors").read_bytes() == b"test artifact 1"
    run["recipe"]["steps"] = 40000
    write_json(root / "run.json", run)
    with pytest.raises(ValueError, match="scope changed"):
        export_selected(path, tmp_path / "changed")


@pytest.mark.parametrize("step", [0, -1, True, 3, 1.5])
def test_online_selection_requires_a_real_exported_boundary(tmp_path, step):
    root, records, confirmation, baseline = _run(tmp_path)
    with pytest.raises(ValueError, match="through_step"):
        select_checkpoint(root, records, confirmation, baseline, through_step=step)


def test_online_selection_keeps_all_earlier_evaluations_and_disjoint_confirmation(tmp_path):
    root, records, confirmation, baseline = _run(tmp_path)
    with pytest.raises(ValueError, match="Every exported candidate"):
        select_checkpoint(root, records[1:], confirmation, baseline, through_step=2)
    confirmation = _evaluation(records[0]["model_sha256"], "confirmation")
    baseline = _evaluation("parent", "confirmation")
    with pytest.raises(ValueError, match="independent"):
        select_checkpoint(root, records[:1], confirmation, baseline, through_step=1)


@pytest.mark.parametrize("model_id", ["dm05-libero", "dm05-robotwin2"])
def test_explicit_candidates_allow_latest_only_and_export_after_training_progress(
    tmp_path, model_id
):
    root, records, confirmation, baseline = _run(tmp_path, model_id)
    run = read_json(root / "run.json")
    run.update(status="running", optimizer_steps=2, recipe={"steps": 30000})
    write_json(root / "run.json", run)
    # No selection evaluation of step 1 is required for an explicit step-2 set.
    path = select_checkpoint(root, records[1:], confirmation, baseline, candidate_steps=[2])
    selected = read_json(path)
    assert selected["candidate_steps"] == [2]
    assert selected["candidate_coverage"] == {
        "mode": "explicit_steps",
        "evaluated_steps": [2],
        "through_step": 2,
        "skipped_checkpoints": [run["checkpoints"][0]],
    }
    assert selected["training_stop"] == "not_requested_by_selection"
    assert selected["release_quality_status"] == "not_certified"
    assert selected["native_quality_status"] == "not_evaluated"
    # A later export cannot change the frozen evaluated scope.
    run["checkpoints"].append({**run["checkpoints"][1], "step": 3, "path": "future-export"})
    run.update(
        status="completed", optimizer_steps=30000, finished_at_utc8="2026-09-16T17:00:00+08:00"
    )
    write_json(root / "run.json", run)
    exported = export_selected(path, tmp_path / "export")
    assert (exported / "model.safetensors").read_bytes() == b"test artifact 2"
    # Even the declared identity of a skipped export is frozen, not erased.
    run["checkpoints"][0]["manifest_sha256"] = "changed"
    write_json(root / "run.json", run)
    with pytest.raises(ValueError, match="scope changed"):
        export_selected(path, tmp_path / "changed")


def test_explicit_robotwin_candidates_rank_all_listed_records_and_preserve_protocol(tmp_path):
    root, records, confirmation, baseline = _run(tmp_path, "dm05-robotwin2")
    path = select_checkpoint(root, records, confirmation, baseline, candidate_steps=[1, 2])
    selected = read_json(path)
    assert selected["selected"]["step"] == 2
    assert [r["summary"]["episodes"] for r in selected["candidates"]] == [10000, 10000]
    assert selected["candidate_coverage"]["skipped_checkpoints"] == []
    records[0]["protocol"]["settings_sha256"] = "different"
    with pytest.raises(ValueError, match="share protocol"):
        select_checkpoint(
            root, records, confirmation, baseline, candidate_steps=[1, 2], out=tmp_path / "bad.json"
        )


@pytest.mark.parametrize("steps", [[], [True], [0], [-1], [1.5], [2, 1], [1, 1], [1, 3], "2"])
def test_explicit_candidates_reject_invalid_or_unexported_steps(tmp_path, steps):
    root, records, confirmation, baseline = _run(tmp_path)
    with pytest.raises(ValueError):
        select_checkpoint(root, records, confirmation, baseline, candidate_steps=steps)
    assert not (root / "selection.json").exists()


@pytest.mark.parametrize(
    "error", ["both_scopes", "missing", "extra", "short", "reuse", "drop", "failed_run"]
)
def test_explicit_candidates_preserve_quality_requirements(tmp_path, error):
    root, records, confirmation, baseline = _run(tmp_path)
    selected_records = records[1:]
    kwargs = {"candidate_steps": [2]}
    if error == "both_scopes":
        kwargs["through_step"] = 2
    elif error == "missing":
        selected_records = []
    elif error == "extra":
        selected_records = records
    elif error == "short":
        selected_records[0]["episodes"].pop()
    elif error == "reuse":
        confirmation = _evaluation(records[1]["model_sha256"], "confirmation")
        baseline = _evaluation("parent", "confirmation")
    elif error == "drop":
        confirmation["episodes"][5]["success"] = False
    elif error == "failed_run":
        run = read_json(root / "run.json")
        run["status"] = "failed"
        write_json(root / "run.json", run)
    with pytest.raises(ValueError):
        select_checkpoint(root, selected_records, confirmation, baseline, **kwargs)
    assert not (root / "selection.json").exists()


@pytest.mark.parametrize("change", ["coverage", "candidates", "rule", "steps"])
def test_explicit_selection_disclosures_cannot_be_altered_at_export(tmp_path, change):
    root, records, confirmation, baseline = _run(tmp_path)
    path = select_checkpoint(root, records[1:], confirmation, baseline, candidate_steps=[2])
    selected = read_json(path)
    if change == "coverage":
        selected["candidate_coverage"]["skipped_checkpoints"] = []
    elif change == "candidates":
        selected["candidates"][0]["summary"]["successes"] -= 1
    elif change == "rule":
        selected["rule"] = "best of all exported checkpoints"
    else:
        selected["candidate_steps"] = [1, 2]
    with pytest.raises(ValueError, match="altered|scope changed"):
        export_selected(selected, tmp_path / "bad")
