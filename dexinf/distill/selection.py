"""Choose students from complete, identity-bound evaluation records.

No evaluator is launched here. Missing selection/independent confirmation is
an error, never a success inferred from training loss or the latest step.
"""

from collections import Counter
import copy
from pathlib import Path
import shutil
import tempfile
import os

from ._io import (
    digest_json,
    hash_file,
    model_digest,
    now,
    read_json,
    safe_file,
    verify_package,
    write_json,
)


def _record(value):
    if isinstance(value, dict):
        return copy.deepcopy(value)
    return read_json(value)


def _selection_policy(value, model_id):
    """Apply the supported policy without claiming an audited episode manifest."""
    from dexinf.models import load_recipe

    expected = load_recipe(f"{model_id}/selection-confirmation")
    policy = _record(value) if value is not None else copy.deepcopy(expected)
    if set(policy) != set(expected):
        raise ValueError("Selection protocol has unsupported or missing fields")
    for key in (
        "schema_version",
        "model_id",
        "suite",
        "episodes",
        "require_disjoint_selection_confirmation",
    ):
        if type(policy[key]) is not type(expected[key]) or policy[key] != expected[key]:
            raise ValueError(f"Selection protocol must preserve registered {key}")
    delta = policy["minimum_delta_successes"]
    if type(delta) is not int or delta < expected["minimum_delta_successes"]:
        raise ValueError("minimum_delta_successes must be an integer >= the built-in minimum")
    return policy


def _validate_evaluation(value, *, model_id, model_sha256, phase):
    record = _record(value)
    version = record.get("schema_version")
    if (
        type(version) is not int
        or version not in (1, 2)
        or record.get("kind") != "snapflow_evaluation"
    ):
        raise ValueError("Expected snapflow_evaluation schema_version=1 or 2")
    if version == 2:
        if model_id != "dm05-robotwin2":
            raise ValueError("Evaluation identity version 2 is registered only for RoboTwin2")
        from .evaluation_identity import validate_record_identity

        validate_record_identity(record)
    elif "identity_version" in record.get("protocol", {}):
        raise ValueError("Legacy records cannot claim a versioned execution identity")
    for key, expected in (
        ("model_id", model_id),
        ("model_sha256", model_sha256),
        ("phase", phase),
    ):
        if record.get(key) != expected:
            raise ValueError(f"Evaluation {key} does not match the evaluated artifact")
    if record.get("status") != "completed":
        raise ValueError("Evaluation is not completed")
    protocol = record.get("protocol", {})
    for name in ("evaluator_sha256", "settings_sha256", "noise_protocol"):
        if not isinstance(protocol.get(name), str) or not protocol[name]:
            raise ValueError(f"Evaluation must identify protocol.{name}")
    groups = protocol.get("task_settings", [])
    if model_id == "dm05-libero":
        expected_total, expected_groups, per_group = 2000, 40, 50
        settings = {"libero_10", "libero_goal", "libero_object", "libero_spatial"}
        groups_per_setting = 10
    elif model_id == "dm05-robotwin2":
        expected_total, expected_groups, per_group = 10000, 100, 100
        settings = {"demo_clean", "demo_randomized"}
        groups_per_setting = 50
    else:
        raise ValueError("No full evaluation protocol registered for this model")
    if len(groups) != expected_groups:
        raise ValueError("Evaluation task-setting coverage is incomplete")
    expected = {}
    for group in groups:
        key = (group.get("task"), group.get("setting"))
        if (
            not isinstance(key[0], str)
            or not key[0]
            or key in expected
            or group.get("episodes") != per_group
        ):
            raise ValueError("Invalid or duplicate protocol task-setting")
        expected[key] = per_group
    if Counter(setting for _, setting in expected) != Counter(
        {setting: groups_per_setting for setting in settings}
    ):
        raise ValueError("Evaluation suite/setting coverage is incomplete")
    if model_id == "dm05-robotwin2":
        if {task for task, setting in expected if setting == "demo_clean"} != {
            task for task, setting in expected if setting == "demo_randomized"
        }:
            raise ValueError("RoboTwin clean/randomized must evaluate the same 50 tasks")
    episodes = record.get("episodes", [])
    if len(episodes) != expected_total:
        raise ValueError(f"Complete evaluation requires exactly {expected_total} episodes")
    keys, counts, successes = set(), Counter(), Counter()
    for episode in episodes:
        group = (episode.get("task"), episode.get("setting"))
        seed = episode.get("seed")
        if type(seed) is not int or type(episode.get("success")) is not bool:
            raise ValueError("Each accepted episode needs an integer seed and boolean success")
        key = (*group, seed)
        if key in keys or group not in expected:
            raise ValueError("Duplicate or unexpected accepted episode")
        keys.add(key)
        counts[group] += 1
        successes[group] += int(episode["success"])
    if dict(counts) != expected:
        raise ValueError("Accepted episodes do not cover every task-setting")
    # The raw episode records remain the source of truth; summaries supplied by
    # an evaluator never override the counts computed here.
    summary = {
        "episodes": len(keys),
        "successes": sum(successes.values()),
        "success_rate": sum(successes.values()) / len(keys),
        "task_settings": [
            {
                "task": task,
                "setting": setting,
                "episodes": counts[(task, setting)],
                "successes": successes[(task, setting)],
            }
            for task, setting in sorted(expected)
        ],
    }
    return record, keys, summary


def _selection_scope(run, through_step, candidate_steps=None):
    if run.get("kind") != "snapflow_training_run":
        raise ValueError("Selection requires a SnapFlow training run")
    if candidate_steps is not None:
        if through_step is not None:
            raise ValueError("candidate_steps and through_step are mutually exclusive")
        if (
            not isinstance(candidate_steps, (list, tuple))
            or not candidate_steps
            or any(type(step) is not int or step <= 0 for step in candidate_steps)
            or list(candidate_steps) != sorted(set(candidate_steps))
        ):
            raise ValueError("candidate_steps must be unique, increasing positive steps")
        scope = _selection_scope(run, candidate_steps[-1])
        available = {item["step"] for item in scope["checkpoints"]}
        if not set(candidate_steps) <= available:
            raise ValueError("candidate_steps must identify already exported candidates")
        # Bind the skipped export identities too, and disclose that the maximum
        # is only over the explicit evaluated set, never over all exports.
        scope["selection_coverage"] = {
            "mode": "explicit_steps",
            "evaluated_steps": list(candidate_steps),
            "through_step": candidate_steps[-1],
            "skipped_checkpoints": [
                item for item in scope["checkpoints"] if item["step"] not in candidate_steps
            ],
        }
        scope["checkpoints"] = [
            item for item in scope["checkpoints"] if item["step"] in candidate_steps
        ]
        return scope
    if through_step is None:
        if run.get("status") != "completed":
            raise ValueError("Selection requires a completed training run or explicit through_step")
        return run
    if type(through_step) is not int or through_step <= 0:
        raise ValueError("through_step must be a positive exported step")
    if run.get("status") not in ("running", "completed"):
        raise ValueError("Cannot select from a failed or unknown training run")
    candidates = run.get("checkpoints", [])
    steps = [item["step"] for item in candidates]
    if any(type(step) is not int or step <= 0 for step in steps) or steps != sorted(set(steps)):
        raise ValueError("Training exports must have unique, increasing positive steps")
    if through_step not in steps:
        raise ValueError("through_step must identify an already exported candidate")
    scope = copy.deepcopy(run)
    scope["checkpoints"] = [item for item in candidates if item["step"] <= through_step]
    # Future optimizer progress and exports do not alter this evaluated prefix.
    # Source, recipe, data, environment and every included candidate stay bound.
    for key in (
        "status",
        "finished_at_utc8",
        "optimizer_steps",
        "sample_exposures",
        "suffix_invocations_per_rank",
        "suffix_sample_equivalent",
    ):
        scope.pop(key, None)
    return scope


def select_checkpoint(
    run_dir,
    selection_records,
    confirmation_record,
    baseline_record,
    out=None,
    protocol=None,
    through_step=None,
    candidate_steps=None,
):
    run_dir = Path(run_dir).resolve()
    run = read_json(run_dir / "run.json")
    run = _selection_scope(run, through_step, candidate_steps)
    checkpoints = run.get("checkpoints", [])
    if not checkpoints:
        raise ValueError("Training run contains no exported candidates")
    if len(selection_records) != len(checkpoints):
        raise ValueError(
            "Every exported candidate in the selected scope needs a full selection evaluation record"
        )
    model_id = run["model_id"]
    policy = _selection_policy(protocol, model_id)
    records = {}
    for value in selection_records:
        item = _record(value)
        sha = item.get("model_sha256")
        if sha in records:
            raise ValueError("Duplicate candidate selection record")
        records[sha] = item
    evidence, used_keys = [], set()
    evaluation_protocol = None
    selection_keys = None
    for candidate in checkpoints:
        path = safe_file(run_dir, candidate["path"])
        manifest = verify_package(path)
        if (
            hash_file(path / "manifest.json") != candidate["manifest_sha256"]
            or model_digest(manifest) != candidate["model_sha256"]
        ):
            raise ValueError("Candidate identity changed after training")
        if (
            manifest.get("variant") != "snapflow1"
            or manifest["source"]["model_sha256"] != run["source"]["model_sha256"]
        ):
            raise ValueError("Candidate is not a student of the declared source")
        if candidate["model_sha256"] not in records:
            raise ValueError("Missing candidate evaluation")
        record, keys, summary = _validate_evaluation(
            records[candidate["model_sha256"]],
            model_id=model_id,
            model_sha256=candidate["model_sha256"],
            phase="selection",
        )
        if evaluation_protocol is None:
            evaluation_protocol, selection_keys = record["protocol"], keys
        elif record["protocol"] != evaluation_protocol or keys != selection_keys:
            raise ValueError("Candidate selection evaluations must share protocol and episode keys")
        used_keys |= keys
        evidence.append({**candidate, "summary": summary, "record_digest": digest_json(record)})
    # Deterministic tie break: earlier checkpoint, then immutable weights hash.
    selected = min(
        evidence,
        key=lambda item: (
            -item["summary"]["successes"],
            item["step"],
            item["model_sha256"],
        ),
    )
    confirmation, confirm_keys, confirm_summary = _validate_evaluation(
        confirmation_record,
        model_id=model_id,
        model_sha256=selected["model_sha256"],
        phase="confirmation",
    )
    baseline, baseline_keys, baseline_summary = _validate_evaluation(
        baseline_record,
        model_id=model_id,
        model_sha256=run["source"]["model_sha256"],
        phase="confirmation",
    )
    if (
        confirmation["protocol"] != evaluation_protocol
        or baseline["protocol"] != evaluation_protocol
    ):
        raise ValueError("Selection/confirmation must preserve evaluator and task settings")
    if confirm_keys != baseline_keys:
        raise ValueError("Confirmation candidate and base must use identical episode keys")
    if used_keys & confirm_keys:
        raise ValueError("Confirmation episode keys must be independent of all selection episodes")
    delta = confirm_summary["successes"] - baseline_summary["successes"]
    if delta < policy["minimum_delta_successes"]:
        raise ValueError(
            "Student confirmation does not meet minimum_delta_successes against the matched base"
        )
    result = {
        "schema_version": 1,
        "kind": "snapflow_selection",
        "status": "confirmed_from_supplied_records",
        "protocol_status": "expected_episode_manifest_not_verified",
        "release_quality_status": "not_certified",
        "at_utc8": now(),
        "model_id": model_id,
        "run_dir": str(run_dir),
        "run_manifest_sha256": hash_file(run_dir / "run.json"),
        "rule": "maximum selection successes; tie: earlier step then weights SHA",
        "candidates": evidence,
        "selected": selected,
        "selection_policy": policy,
        "selection_protocol": evaluation_protocol,
        "confirmation": {
            "candidate": confirm_summary,
            "baseline": baseline_summary,
            "candidate_record_digest": digest_json(confirmation),
            "baseline_record_digest": digest_json(baseline),
            "independent_episode_keys": True,
            "delta_successes": delta,
            "claim": "No observed aggregate drop on matched confirmation; not a statistical noninferiority proof",
        },
        "evidence": {
            "selection_records": list(records.values()),
            "confirmation_record": confirmation,
            "baseline_record": baseline,
        },
        "native_quality_status": "not_evaluated",
    }
    if through_step is not None or candidate_steps is not None:
        if candidate_steps is not None:
            result["candidate_steps"] = list(candidate_steps)
            result["candidate_coverage"] = run["selection_coverage"]
            result["rule"] = (
                "maximum successes among explicit evaluated steps; tie: earlier step then weights SHA"
            )
        else:
            result["through_step"] = through_step
        result["run_scope_sha256"] = digest_json(run)
        result["training_stop"] = "not_requested_by_selection"
    output = Path(out) if out is not None else run_dir / "selection.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite selection evidence: {output}")
    write_json(output, result)
    return output


def export_selected(selection, out):
    """Revalidate stored evidence and copy the confirmed complete model package."""
    selection = _record(selection)
    if (
        selection.get("kind") != "snapflow_selection"
        or selection.get("status") != "confirmed_from_supplied_records"
    ):
        raise ValueError("Export requires an independently confirmed selection")
    run_dir = Path(selection["run_dir"])
    through_step = selection.get("through_step")
    candidate_steps = selection.get("candidate_steps")
    if through_step is None and candidate_steps is None:
        if hash_file(run_dir / "run.json") != selection["run_manifest_sha256"]:
            raise ValueError("Training run changed after selection")
    elif digest_json(
        _selection_scope(read_json(run_dir / "run.json"), through_step, candidate_steps)
    ) != selection.get("run_scope_sha256"):
        raise ValueError("Evaluated training scope changed after selection")
    evidence = selection.get("evidence", {})
    with tempfile.TemporaryDirectory(prefix="dexinf-selection-check-") as temporary:
        replay = select_checkpoint(
            run_dir,
            evidence["selection_records"],
            evidence["confirmation_record"],
            evidence["baseline_record"],
            Path(temporary) / "selection.json",
            protocol=selection.get("selection_policy"),
            through_step=through_step,
            candidate_steps=candidate_steps,
        )
        checked = read_json(replay)
    if (
        checked["selected"] != selection["selected"]
        or checked["confirmation"] != selection["confirmation"]
        or checked["selection_policy"] != selection.get("selection_policy")
        or checked["protocol_status"] != selection.get("protocol_status")
        or checked["release_quality_status"] != selection.get("release_quality_status")
        or checked.get("candidate_coverage") != selection.get("candidate_coverage")
        or checked["candidates"] != selection.get("candidates")
        or checked["rule"] != selection.get("rule")
    ):
        raise ValueError("Selection was altered after evidence validation")
    source = safe_file(run_dir, selection["selected"]["path"])
    verify_package(source)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite model package: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        shutil.copytree(source, temporary, dirs_exist_ok=True)
        # Evidence is manifest metadata, not an unbound loader-visible JSON
        # asset. The model digest (files/definition/effective_config) and the
        # original quality flags stay unchanged; source candidate manifest
        # identity remains available in the selected evidence.
        manifest = read_json(temporary / "manifest.json")
        manifest["selection"] = selection
        write_json(temporary / "manifest.json", manifest)
        verify_package(temporary)
        os.rename(temporary, out)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return out
