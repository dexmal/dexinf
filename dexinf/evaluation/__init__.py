"""Bind complete external evaluations to an exact deployment bundle."""

from __future__ import annotations

import io
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from dexinf.artifacts import (
    ArtifactError,
    hash_file,
    load_bundle,
    parse_json,
    read_json,
    utc8_now,
    write_json,
)

_ROBOTWIN2_PROTOCOL = "robotwin2-dexinfer-confirmation-20260915-v1"
_ROBOTWIN2_PROTOCOL_SHA256 = "b132e1050242de6c4428399f33fc000e5a84aa6ec40782216d2b606802dbccd0"
# Receipts issued before evaluator paths were hashed bind the original manifest bytes.
_ROBOTWIN2_LEGACY_PROTOCOL_SHA256 = (
    "308fd0179353cdc4f24952112d58f2198e80c83035fbdd9e16d8f974c2aceef9"
)


def _robotwin2_protocol():
    path = Path(__file__).parent / "protocols" / f"{_ROBOTWIN2_PROTOCOL}.json"
    if hash_file(path) != _ROBOTWIN2_PROTOCOL_SHA256:
        raise ArtifactError("Pinned RoboTwin2 protocol manifest changed")
    return read_json(path)


def _eval_code_path_sha256(path):
    if not isinstance(path, str):
        return None
    return sha256(path.encode("utf-8", errors="surrogatepass")).hexdigest()


def _matches_eval_code_path(run, expected):
    if "eval_code_path" in run:
        return (
            _eval_code_path_sha256(run["eval_code_path"]) == expected
            and run.get("eval_code_path_sha256", expected) == expected
        )
    return run.get("eval_code_path_sha256") == expected


def _verify_run_contract(run, protocol, label, successes):
    """Check the same normalized run contract for exports and record imports."""
    expected_steps = 1 if label == "candidate" else 10
    if (
        not isinstance(run, dict)
        or not isinstance(run.get("id"), str)
        or not run["id"]
        or run.get("status") != "succeeded"
        or run.get("eval_shards_succeeded") != 48
        or run.get("successful_episodes") != successes
        or run.get("seed_manifest_sha256") != protocol["source_seed_manifest_sha256"]
        or run.get("selected_seeds_sha256") != protocol["selected_seeds_sha256"]
        or run.get("evaluator_image_digest") != protocol["evaluator_image_digest"]
        or run.get("bootstrap_sha256") != protocol["bootstrap_sha256"]
        or run.get("service_endpoint_path") != "/process_frame"
        or run.get("diffusion_steps") != expected_steps
        or run.get("action_horizon") != 50
        or run.get("service_chunk_size") != 50
        or run.get("output_action_dim") != 14
        or run.get("action_mode") != "absolute"
        or run.get("public_rgb_encoding") is not True
        or not _matches_eval_code_path(run, protocol["eval_code_path_sha256"])
    ):
        raise ArtifactError(f"{label} evaluator run is not bound to the frozen protocol")


def _verified_robotwin2_protocol(result, episodes, baseline_episodes):
    """Bind reported outcomes to the pinned task, setting and scene seeds."""
    attestation = result.get("protocol")
    if attestation is None:
        return None
    if not isinstance(attestation, dict) or attestation.get("name") != _ROBOTWIN2_PROTOCOL:
        raise ArtifactError("Unknown RoboTwin2 evaluation protocol")
    if attestation.get("manifest_sha256") not in (
        _ROBOTWIN2_PROTOCOL_SHA256,
        _ROBOTWIN2_LEGACY_PROTOCOL_SHA256,
    ):
        raise ArtifactError(
            "RoboTwin2 protocol manifest identity differs from the pinned release protocol"
        )
    protocol = _robotwin2_protocol()
    if (
        protocol.get("schema_version") != 1
        or protocol.get("kind") != "evaluation_protocol_manifest"
        or protocol.get("suite") != "robotwin2-full"
    ):
        raise ArtifactError("Invalid RoboTwin2 protocol manifest")
    groups = protocol.get("task_configs")
    if not isinstance(groups, list) or len(groups) != 100:
        raise ArtifactError("RoboTwin2 protocol must have 100 task/setting groups")
    expected = set()
    task_names = set()
    settings = set()
    for group in groups:
        task = group.get("task_name")
        setting = group.get("task_config")
        seeds = group.get("seeds")
        if (
            not isinstance(task, str)
            or not task
            or "/" in task
            or setting not in {"demo_clean", "demo_randomized"}
            or not isinstance(seeds, list)
            or len(seeds) != 100
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != 100
        ):
            raise ArtifactError("Invalid RoboTwin2 task/setting/seed group")
        task_names.add(task)
        settings.add(setting)
        expected.update(f"{task}/{setting}/{seed}" for seed in seeds)
    if len(task_names) != 50 or len(settings) != 2 or len(expected) != 10000:
        raise ArtifactError("RoboTwin2 protocol scene coverage is incomplete")
    for label, outcomes in (("candidate", episodes), ("baseline", baseline_episodes)):
        if {episode["key"] for episode in outcomes} != expected:
            raise ArtifactError(f"{label} outcomes differ from the pinned RoboTwin2 scene manifest")
        _verify_run_contract(
            attestation.get(f"{label}_run"),
            protocol,
            label,
            sum(episode["success"] for episode in outcomes),
        )
    if attestation["candidate_run"]["id"] == attestation["baseline_run"]["id"]:
        raise ArtifactError("Candidate and baseline evaluator runs must differ")
    if attestation["baseline_run"].get("model_ref") != protocol["baseline_model_ref"]:
        raise ArtifactError("Baseline evaluator used a different original model")
    if result.get("baseline_model_sha256") != protocol["baseline_model_ref"].rsplit("/", 1)[-1]:
        raise ArtifactError("Baseline model package differs from the pinned original model")
    candidate_ref = attestation["candidate_run"].get("model_ref")
    if (
        not isinstance(candidate_ref, str)
        or not candidate_ref.startswith("dexinfer://dm05-robotwin2/")
        or candidate_ref.split("/")[-1] != result["bundle_sha256"]
    ):
        raise ArtifactError("Candidate evaluator used a different bundle")
    return protocol


def build_robotwin2_quality_record(bundle, candidate_run, baseline_run, *, reference, baseline):
    """Convert complete Warp run exports into a scene-bound import record.

    The run JSON must come from the evaluator's completed-run API/export. This
    checks its episode ledger and identity fields; it is not a cryptographic
    signature of the external evaluator service.
    """
    bundle = Path(bundle).resolve()
    manifest = load_bundle(bundle, require_parity=True)
    if (
        manifest["model_id"] != reference.model_id
        or reference.model_id != baseline.model_id
        or reference.model_id != "dm05-robotwin2"
        or reference.identity["model_sha256"] != manifest["source"]["model_sha256"]
    ):
        raise ArtifactError("RoboTwin2 bundle and model identities differ")
    protocol = _robotwin2_protocol()
    groups = {
        (item["task_name"], item["task_config"]): item["seeds"] for item in protocol["task_configs"]
    }
    digest = hash_file(bundle / "manifest.json")

    def extract(source, label):
        run = source.get("run", source)
        config = run.get("workload_config")
        if isinstance(config, str):
            config = json.loads(config)
        if (
            not isinstance(config, dict)
            or run.get("status") != "succeeded"
            or config.get("seed_manifest_sha256") != protocol["source_seed_manifest_sha256"]
            or config.get("seed_manifest_selected_seeds_sha256")
            != protocol["selected_seeds_sha256"]
            or config.get("baidu_eval_bootstrap_sha256") != protocol["bootstrap_sha256"]
            or not str(run.get("eval_image", "")).endswith("@" + protocol["evaluator_image_digest"])
            or "eval_code_path" not in run
            or not _matches_eval_code_path(run, protocol["eval_code_path_sha256"])
            or run.get("service_endpoint_path") != "/process_frame"
            or config.get("action_horizon") != 50
            or config.get("service_chunk_size") != 50
            or config.get("output_action_dim") != 14
            or config.get("action_mode") != "absolute"
            or config.get("public_rgb_encoding") is not True
            or config.get("diffusion_steps") != (1 if label == "candidate" else 10)
        ):
            raise ArtifactError(f"{label} run differs from the pinned evaluator contract")
        shards = run.get("eval_shards", [])
        if len(shards) != 48 or any(shard.get("status") != "succeeded" for shard in shards):
            raise ArtifactError(f"{label} evaluator shards are incomplete")
        outcomes = {}
        for shard in shards:
            for task in shard.get("tasks", []):
                group = (task.get("task_name"), task.get("task_config"))
                seeds = groups.get(group)
                start = task.get("trial_start")
                count = task.get("trial_count")
                statuses = task.get("episode_statuses")
                if (
                    seeds is None
                    or type(start) is not int
                    or type(count) is not int
                    or start < 0
                    or count < 1
                    or start + count > 100
                    or not isinstance(statuses, list)
                    or len(statuses) != count
                    or any(value not in {"success", "failed"} for value in statuses)
                ):
                    raise ArtifactError(f"{label} evaluator task has invalid scene outcomes")
                for offset, value in enumerate(statuses):
                    key = f"{group[0]}/{group[1]}/{seeds[start + offset]}"
                    if key in outcomes:
                        raise ArtifactError(f"{label} evaluator duplicated a scene")
                    outcomes[key] = {
                        "key": key,
                        "status": "completed",
                        "success": value == "success",
                    }
        aggregate = run.get("aggregate", {})
        if (
            len(outcomes) != 10000
            or aggregate.get("total_episodes") != 10000
            or aggregate.get("counted_suites") != 100
            or aggregate.get("successful_episodes")
            != sum(item["success"] for item in outcomes.values())
        ):
            raise ArtifactError(
                f"{label} evaluator aggregate does not match 10,000 canonical outcomes"
            )
        metadata = {
            "id": run.get("id"),
            "status": "succeeded",
            "eval_shards_succeeded": 48,
            "successful_episodes": aggregate["successful_episodes"],
            "seed_manifest_sha256": protocol["source_seed_manifest_sha256"],
            "evaluator_image_digest": run["eval_image"].split("@")[-1],
            "bootstrap_sha256": protocol["bootstrap_sha256"],
            "selected_seeds_sha256": config["seed_manifest_selected_seeds_sha256"],
            "service_endpoint_path": run["service_endpoint_path"],
            "diffusion_steps": config["diffusion_steps"],
            "action_horizon": config["action_horizon"],
            "service_chunk_size": config["service_chunk_size"],
            "output_action_dim": config["output_action_dim"],
            "action_mode": config["action_mode"],
            "public_rgb_encoding": config["public_rgb_encoding"],
            "model_ref": run.get("model_ref"),
            "eval_code_path_sha256": protocol["eval_code_path_sha256"],
        }
        _verify_run_contract(metadata, protocol, label, aggregate["successful_episodes"])
        return [outcomes[key] for key in sorted(outcomes)], metadata

    episodes, candidate = extract(candidate_run, "candidate")
    baseline_episodes, baseline_metadata = extract(baseline_run, "baseline")
    if (
        candidate["id"] == baseline_metadata["id"]
        or not isinstance(candidate["id"], str)
        or not isinstance(baseline_metadata["id"], str)
    ):
        raise ArtifactError("Candidate and baseline run identities are invalid")
    if not str(candidate["model_ref"]).startswith("dexinfer://dm05-robotwin2/") or not candidate[
        "model_ref"
    ].endswith("/" + digest):
        raise ArtifactError("Candidate evaluator did not use this exact RoboTwin2 bundle")
    if baseline_metadata["model_ref"] != protocol["baseline_model_ref"]:
        raise ArtifactError("Baseline evaluator did not use the pinned original model")
    if (
        baseline.identity["files"]["model.safetensors"]["sha256"]
        != protocol["baseline_weights_sha256"]
        or baseline.identity["model_sha256"] != protocol["baseline_model_ref"].rsplit("/", 1)[-1]
    ):
        raise ArtifactError("Baseline model package differs from the pinned original model")
    return {
        "schema_version": 1,
        "kind": "quality_record",
        "suite": "robotwin2-full",
        "bundle_sha256": digest,
        "reference_model_sha256": reference.identity["model_sha256"],
        "baseline_model_sha256": baseline.identity["model_sha256"],
        "episodes": episodes,
        "baseline_episodes": baseline_episodes,
        "protocol": {
            "name": _ROBOTWIN2_PROTOCOL,
            "manifest_sha256": _ROBOTWIN2_PROTOCOL_SHA256,
            "candidate_run": candidate,
            "baseline_run": baseline_metadata,
        },
    }


def import_quality_record(bundle, record, *, reference, baseline, suite):
    if suite not in {"libero-full", "robotwin2-full"}:
        raise ArtifactError(f"Unsupported suite: {suite}")
    bundle = Path(bundle).resolve()
    manifest = load_bundle(bundle, require_parity=True)
    # Lock the stable directory inode: status.json and quality.json are both replaced.
    import fcntl

    validation = bundle / "validation"
    lock = os.open(validation, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=validation, prefix=".quality-") as stage:
            staged = Path(stage) / "quality.json"
            return _install_quality_record(
                bundle, manifest, record, staged, reference, baseline, suite
            )
    finally:
        os.close(lock)


def _install_quality_record(bundle, manifest, source, staged, reference, baseline, suite):
    raw = Path(source).read_bytes()
    # Match Path.read_text() decoding, and hash the exact bytes that were validated.
    with io.TextIOWrapper(io.BytesIO(raw)) as stream:
        result = parse_json(stream.read(), source)
    digest = hash_file(bundle / "manifest.json")
    expected_model = "dm05-libero" if suite == "libero-full" else "dm05-robotwin2"
    if manifest["model_id"] != expected_model or reference.model_id != expected_model:
        raise ArtifactError("Requested suite, reference and bundle must identify the same model")
    if result.get("schema_version") != 1 or result.get("kind") != "quality_record":
        raise ArtifactError("Expected quality_record schema version 1")
    if (
        result.get("bundle_sha256") != digest
        or result.get("reference_model_sha256") != reference.identity["model_sha256"]
    ):
        raise ArtifactError("Quality record does not match this bundle and reference")
    if result.get("suite") != suite:
        raise ArtifactError("Quality record used another suite")
    count = 2000 if suite == "libero-full" else 10000
    episodes = result.get("episodes", [])
    keys = [episode.get("key") for episode in episodes]
    if (
        len(keys) != count
        or len(set(keys)) != count
        or any(not isinstance(k, str) or not k for k in keys)
    ):
        raise ArtifactError(f"Expected {count} unique completed episode keys")
    if any(type(e.get("success")) is not bool or e.get("status") != "completed" for e in episodes):
        raise ArtifactError("Incomplete or invalid episode outcomes")
    baseline = baseline or reference
    if (
        baseline.model_id != expected_model
        or result.get("baseline_model_sha256") != baseline.identity["model_sha256"]
    ):
        raise ArtifactError("Quality record does not identify the requested original model")
    baseline_episodes = result.get("baseline_episodes", [])
    if len(baseline_episodes) != count or {e.get("key") for e in baseline_episodes} != set(keys):
        raise ArtifactError("Baseline and candidate must cover the same complete episode keys")
    if any(
        type(e.get("success")) is not bool or e.get("status") != "completed"
        for e in baseline_episodes
    ):
        raise ArtifactError("Baseline outcomes are incomplete")
    success = sum(e["success"] for e in episodes)
    baseline_success = sum(e["success"] for e in baseline_episodes)
    # A caller-supplied list of N keys is insufficient. Only a frozen, pinned
    # scene manifest can establish task/setting/seed coverage for RoboTwin2.
    protocol = (
        _verified_robotwin2_protocol(result, episodes, baseline_episodes)
        if suite == "robotwin2-full"
        else None
    )
    if protocol and (
        baseline.identity["files"]["model.safetensors"]["sha256"]
        != protocol["baseline_weights_sha256"]
        or baseline.identity["model_sha256"] != protocol["baseline_model_ref"].rsplit("/", 1)[-1]
        or reference.identity["model_sha256"] != manifest["source"]["model_sha256"]
    ):
        raise ArtifactError(
            "Protocol baseline or student weights differ from the bundle's pinned models"
        )
    decline_pp = (baseline_success - success) * 100 / count
    tolerance_pp = protocol["max_observed_decline_pp"] if protocol else 0.0
    state = (
        ("passed" if decline_pp <= tolerance_pp else "failed")
        if protocol
        else ("imported_pending_protocol" if success >= baseline_success else "failed")
    )
    source_record_sha256 = None
    if protocol:
        for label in ("candidate_run", "baseline_run"):
            run = result["protocol"][label]
            if "eval_code_path" in run:
                # Keep the original receipt identifiable without shipping its local path.
                if source_record_sha256 is None:
                    source_record_sha256 = sha256(raw).hexdigest()
                del run["eval_code_path"]
                run["eval_code_path_sha256"] = protocol["eval_code_path_sha256"]
    write_json(staged, result)
    record_sha256 = hash_file(staged)
    status_path = bundle / "validation/status.json"
    status = read_json(status_path)
    previous_quality = status.get("quality", {})
    if source_record_sha256 is None and previous_quality.get("record_sha256") == record_sha256:
        source_record_sha256 = previous_quality.get("source_record_sha256")

    # Revoke the previous certificate before replacing its evidence. An interrupted
    # import remains pending and retains the original receipt identity for a retry.
    pending = {"status": "pending", "record_sha256": record_sha256}
    if source_record_sha256 is not None:
        pending["source_record_sha256"] = source_record_sha256
    write_json(
        status_path,
        {**status, "status": "pending", "quality": pending, "closed_loop": {"status": "pending"}},
    )
    os.replace(staged, bundle / "validation/quality.json")
    status["quality"] = {
        "status": state,
        "suite": suite,
        "successes": success,
        "baseline_successes": baseline_success,
        "episodes": count,
        "observed_decline_pp": decline_pp,
        "max_observed_decline_pp": tolerance_pp,
        "statistical_noninferiority_proven": False,
        "protocol_status": "pinned_episode_manifest_verified"
        if protocol
        else "expected_episode_manifest_not_verified",
        "release_quality_status": "observed_within_declared_tolerance"
        if state == "passed"
        else "not_certified",
        "record": "validation/quality.json",
        "record_sha256": record_sha256,
        "imported_at_utc8": utc8_now(),
    }
    if source_record_sha256 is not None:
        status["quality"]["source_record_sha256"] = source_record_sha256
    if protocol:
        status["closed_loop"] = {
            "status": "passed" if state == "passed" else "failed",
            "candidate_run_id": result["protocol"]["candidate_run"]["id"],
            "baseline_run_id": result["protocol"]["baseline_run"]["id"],
            "episodes": count,
            "record": "validation/quality.json",
            "record_sha256": status["quality"]["record_sha256"],
            "interpretation": "observed-rate gate only; statistical noninferiority not proven",
        }
    else:
        # quality.json has been replaced; a previous pinned-run certificate is stale.
        status["closed_loop"] = {"status": "failed" if state == "failed" else "pending"}
    status["status"] = {
        "passed": "validated_observed_tolerance",
        "failed": "closed_loop_failed",
        "imported_pending_protocol": "pending",
    }[state]
    write_json(status_path, status)
    if state == "failed":
        raise ArtifactError(
            f"Observed success rate declined: {success}/{count} versus {baseline_success}/{count}"
        )
    return status["quality"]
