from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
from hashlib import sha256
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from dexinf import evaluation
from dexinf.artifacts import ArtifactError, hash_file, read_json, write_json
from dexinf.evaluation import import_quality_record
from dexinf.models import resolve_model
from test_artifacts_models import make_bundle, make_model


def test_episode_count_alone_never_certifies_a_public_suite(tmp_path):
    source = resolve_model(make_model(tmp_path / "model"))
    bundle = make_bundle(tmp_path / "bundle")
    episodes = [
        {"key": f"not-a-libero-task/{i}", "status": "completed", "success": True}
        for i in range(2000)
    ]
    record = {
        "schema_version": 1,
        "kind": "quality_record",
        "suite": "libero-full",
        "bundle_sha256": hash_file(bundle / "manifest.json"),
        "reference_model_sha256": source.identity["model_sha256"],
        "baseline_model_sha256": source.identity["model_sha256"],
        "episodes": episodes,
        "baseline_episodes": episodes,
    }
    path = tmp_path / "evaluation.json"
    write_json(path, record)
    result = import_quality_record(
        bundle, path, reference=source, baseline=source, suite="libero-full"
    )
    assert result["status"] == "imported_pending_protocol"
    assert result["release_quality_status"] == "not_certified"
    record["episodes"][0]["success"] = False
    record["baseline_episodes"] = [dict(e, success=True) for e in episodes]
    write_json(path, record)
    with pytest.raises(ArtifactError, match="declined"):
        import_quality_record(bundle, path, reference=source, baseline=source, suite="libero-full")
    assert read_json(bundle / "validation/status.json")["quality"]["status"] == "failed"


def test_unknown_suite_is_rejected_before_loading(tmp_path):
    with pytest.raises(ArtifactError, match="Unsupported suite"):
        import_quality_record(
            tmp_path, tmp_path / "r.json", reference=None, baseline=None, suite="invented"
        )


@pytest.mark.parametrize(
    "data", [b"\xff", b"\xef\xbb\xbf{}", b'{"n":1,"n":2}', b'{"n":NaN}', b"[]"]
)
def test_invalid_receipts_use_the_artifact_json_reader_errors(tmp_path, data):
    bundle = make_bundle(tmp_path / "bundle")
    path = tmp_path / "receipt.json"
    path.write_bytes(data)
    with pytest.raises(ValueError) as original:
        read_json(path)
    with pytest.raises(type(original.value)) as actual:
        import_quality_record(bundle, path, reference=None, baseline=None, suite="libero-full")
    assert str(actual.value) == str(original.value)


def warp_run_export(protocol, metadata, episodes, path_evidence):
    outcomes = {episode["key"]: episode["success"] for episode in episodes}
    shards = [{"status": "succeeded", "tasks": []} for _ in range(48)]
    for index, group in enumerate(protocol["task_configs"]):
        prefix = f"{group['task_name']}/{group['task_config']}"
        statuses = [
            "success" if outcomes[f"{prefix}/{seed}"] else "failed" for seed in group["seeds"]
        ]
        shards[index % len(shards)]["tasks"].append(
            {
                "task_name": group["task_name"],
                "task_config": group["task_config"],
                "trial_start": 0,
                "trial_count": len(statuses),
                "episode_statuses": statuses,
            }
        )
    return {
        "run": {
            **{
                key: metadata[key] for key in ("id", "status", "model_ref", "service_endpoint_path")
            },
            **path_evidence,
            "eval_image": "example.invalid/evaluator@" + protocol["evaluator_image_digest"],
            "eval_shards": shards,
            "workload_config": {
                **{
                    key: metadata[key]
                    for key in (
                        "diffusion_steps",
                        "action_horizon",
                        "service_chunk_size",
                        "output_action_dim",
                        "action_mode",
                        "public_rgb_encoding",
                        "seed_manifest_sha256",
                    )
                },
                "seed_manifest_selected_seeds_sha256": metadata["selected_seeds_sha256"],
                "baidu_eval_bootstrap_sha256": metadata["bootstrap_sha256"],
            },
            "aggregate": {
                "total_episodes": len(outcomes),
                "counted_suites": len(protocol["task_configs"]),
                "successful_episodes": sum(outcomes.values()),
            },
        }
    }


PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "dexinf/evaluation/protocols/robotwin2-dexinfer-confirmation-20260915-v1.json"
)


def make_pinned_receipt(tmp_path, monkeypatch, *, legacy_path=False):
    source = resolve_model(make_model(tmp_path / "model", model_id="dm05-robotwin2"))
    bundle = make_bundle(tmp_path / "bundle")
    manifest = read_json(bundle / "manifest.json")
    manifest["model_id"] = "dm05-robotwin2"
    manifest["source"]["model_sha256"] = source.identity["model_sha256"]
    write_json(bundle / "manifest.json", manifest)
    digest = hash_file(bundle / "manifest.json")
    parity = read_json(bundle / "validation/parity.json")
    parity["bundle_sha256"] = digest
    parity["source"]["model_sha256"] = source.identity["model_sha256"]
    write_json(bundle / "validation/parity.json", parity)
    write_json(
        bundle / "validation/status.json",
        {
            "bundle_sha256": digest,
            "fixed_input": {
                "status": "passed",
                "record": "validation/parity.json",
                "record_sha256": hash_file(bundle / "validation/parity.json"),
            },
        },
    )
    protocol = read_json(PROTOCOL_PATH)
    path_evidence = {"eval_code_path_sha256": protocol["eval_code_path_sha256"]}
    if legacy_path:
        fixture_path = "/fixtures/robotwin2/evaluator"
        monkeypatch.setattr(
            evaluation,
            "_robotwin2_protocol",
            lambda: {
                **protocol,
                "eval_code_path_sha256": sha256(fixture_path.encode()).hexdigest(),
            },
        )
        path_evidence = {"eval_code_path": fixture_path}
    baseline_identity = {
        **source.identity,
        "model_sha256": protocol["baseline_model_ref"].rsplit("/", 1)[-1],
        "files": {
            **source.identity["files"],
            "model.safetensors": {
                **source.identity["files"]["model.safetensors"],
                "sha256": protocol["baseline_weights_sha256"],
            },
        },
    }
    baseline = SimpleNamespace(model_id=source.model_id, identity=baseline_identity)
    keys = [
        f"{group['task_name']}/{group['task_config']}/{seed}"
        for group in protocol["task_configs"]
        for seed in group["seeds"]
    ]
    assert len(keys) == len(set(keys)) == 10000
    episodes = [
        {"key": key, "status": "completed", "success": i >= 155} for i, key in enumerate(keys)
    ]
    baseline_episodes = [dict(episode, success=True) for episode in episodes]
    run = {
        "status": "succeeded",
        "eval_shards_succeeded": 48,
        "seed_manifest_sha256": protocol["source_seed_manifest_sha256"],
        "selected_seeds_sha256": protocol["selected_seeds_sha256"],
        "evaluator_image_digest": protocol["evaluator_image_digest"],
        "bootstrap_sha256": protocol["bootstrap_sha256"],
        **path_evidence,
        "service_endpoint_path": "/process_frame",
        "action_horizon": 50,
        "service_chunk_size": 50,
        "output_action_dim": 14,
        "action_mode": "absolute",
        "public_rgb_encoding": True,
    }
    record = {
        "schema_version": 1,
        "kind": "quality_record",
        "suite": "robotwin2-full",
        "bundle_sha256": digest,
        "reference_model_sha256": source.identity["model_sha256"],
        "baseline_model_sha256": baseline.identity["model_sha256"],
        "episodes": episodes,
        "baseline_episodes": baseline_episodes,
        "protocol": {
            "name": protocol["name"],
            "manifest_sha256": (
                "308fd0179353cdc4f24952112d58f2198e80c83035fbdd9e16d8f974c2aceef9"
                if legacy_path
                else hash_file(PROTOCOL_PATH)
            ),
            "candidate_run": {
                **run,
                "id": "candidate",
                "successful_episodes": 9845,
                "diffusion_steps": 1,
                "model_ref": f"dexinfer://dm05-robotwin2/fixture/{digest}",
            },
            "baseline_run": {
                **run,
                "id": "baseline",
                "successful_episodes": 10000,
                "diffusion_steps": 10,
                "model_ref": protocol["baseline_model_ref"],
            },
        },
    }
    path = tmp_path / "evaluation.json"
    write_json(path, record)
    return bundle, path, source, baseline


@pytest.mark.parametrize("legacy_path", [False, True])
def test_pinned_robotwin2_scenes_are_required_for_protocol_verification(
    tmp_path, monkeypatch, legacy_path
):
    bundle, path, source, baseline = make_pinned_receipt(
        tmp_path, monkeypatch, legacy_path=legacy_path
    )
    record = read_json(path)
    protocol = evaluation._robotwin2_protocol()
    path_key = "eval_code_path" if legacy_path else "eval_code_path_sha256"
    path_evidence = {path_key: record["protocol"]["candidate_run"][path_key]}
    result = import_quality_record(
        bundle, path, reference=source, baseline=baseline, suite="robotwin2-full"
    )
    assert result["status"] == "passed"
    assert result["protocol_status"] == "pinned_episode_manifest_verified"
    assert result["observed_decline_pp"] == 1.55
    assert result["statistical_noninferiority_proven"] is False
    assert (
        read_json(bundle / "validation/status.json")["closed_loop"]["candidate_run_id"]
        == "candidate"
    )
    retained = read_json(bundle / "validation/quality.json")
    for label in ("candidate_run", "baseline_run"):
        assert "eval_code_path" not in retained["protocol"][label]
        assert (
            retained["protocol"][label]["eval_code_path_sha256"]
            == evaluation._robotwin2_protocol()["eval_code_path_sha256"]
        )
    if legacy_path:
        assert result["source_record_sha256"] == hash_file(path)
        assert retained["protocol"]["manifest_sha256"] == record["protocol"]["manifest_sha256"]

    candidate_export = warp_run_export(
        protocol, record["protocol"]["candidate_run"], record["episodes"], path_evidence
    )
    baseline_export = warp_run_export(
        protocol, record["protocol"]["baseline_run"], record["baseline_episodes"], path_evidence
    )
    if legacy_path:
        produced = evaluation.build_robotwin2_quality_record(
            bundle, candidate_export, baseline_export, reference=source, baseline=baseline
        )
        assert produced["protocol"]["manifest_sha256"] == hash_file(PROTOCOL_PATH)
        assert produced["protocol"]["candidate_run"] == retained["protocol"]["candidate_run"]
        assert produced["protocol"]["baseline_run"] == retained["protocol"]["baseline_run"]
        write_json(path, produced)
        assert (
            import_quality_record(
                bundle, path, reference=source, baseline=baseline, suite="robotwin2-full"
            )["status"]
            == "passed"
        )
        candidate_export["run"]["eval_code_path_sha256"] = "wrong"
    with pytest.raises(ArtifactError, match="pinned evaluator contract"):
        evaluation.build_robotwin2_quality_record(
            bundle, candidate_export, baseline_export, reference=source, baseline=baseline
        )

    for label, field, value in [
        ("candidate_run", "service_endpoint_path", "/v1/infer"),
        ("candidate_run", "diffusion_steps", 10),
        ("candidate_run", "action_horizon", 10),
        ("candidate_run", "service_chunk_size", 10),
        ("candidate_run", "output_action_dim", 7),
        ("candidate_run", "action_mode", "relative"),
        ("candidate_run", "public_rgb_encoding", False),
        ("candidate_run", "selected_seeds_sha256", "wrong"),
        ("candidate_run", "eval_code_path", "/wrong/eval"),
        ("candidate_run", "eval_code_path_sha256", "wrong"),
        ("baseline_run", "diffusion_steps", 1),
    ]:
        changed = copy.deepcopy(record)
        changed["protocol"][label][field] = value
        write_json(path, changed)
        with pytest.raises(ArtifactError, match="frozen protocol"):
            import_quality_record(
                bundle, path, reference=source, baseline=baseline, suite="robotwin2-full"
            )
    altered_identity = {**baseline.identity, "model_sha256": "other"}
    altered_baseline = SimpleNamespace(model_id=baseline.model_id, identity=altered_identity)
    write_json(path, record)
    with pytest.raises(ArtifactError, match="original model"):
        import_quality_record(
            bundle, path, reference=source, baseline=altered_baseline, suite="robotwin2-full"
        )
    record["episodes"][0]["key"] = "invented/demo_clean/999999"
    record["baseline_episodes"][0]["key"] = "invented/demo_clean/999999"
    write_json(path, record)
    with pytest.raises(ArtifactError, match="pinned RoboTwin2 scene manifest"):
        import_quality_record(
            bundle, path, reference=source, baseline=baseline, suite="robotwin2-full"
        )

    # A newer, unpinned receipt overwrites the quality record and cannot inherit its certificate.
    record.pop("protocol")
    record["episodes"] = record["baseline_episodes"]
    write_json(path, record)
    result = import_quality_record(
        bundle, path, reference=source, baseline=baseline, suite="robotwin2-full"
    )
    assert result["status"] == "imported_pending_protocol"
    status = read_json(bundle / "validation/status.json")
    assert status["closed_loop"] == {"status": "pending"}
    assert status["status"] == "pending"


def test_interrupted_quality_import_can_retry_from_the_installed_legacy_receipt(
    tmp_path, monkeypatch
):
    bundle, path, source, baseline = make_pinned_receipt(tmp_path, monkeypatch, legacy_path=True)
    installed = bundle / "validation/quality.json"
    status_path = bundle / "validation/status.json"
    installed.write_bytes(path.read_bytes())
    kwargs = dict(reference=source, baseline=baseline, suite="robotwin2-full")
    original_sha = hash_file(installed)

    def interrupt_final_status(target, value):
        if target == status_path and value["closed_loop"]["status"] == "passed":
            raise OSError("interrupted commit")
        write_json(target, value)

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "write_json", interrupt_final_status)
        with pytest.raises(OSError, match="interrupted commit"):
            import_quality_record(bundle, installed, **kwargs)
    status = read_json(status_path)
    assert status["closed_loop"] == {"status": "pending"}
    assert status["quality"]["record_sha256"] == hash_file(installed) != original_sha
    for _ in range(2):
        result = import_quality_record(bundle, installed, **kwargs)
        assert result["status"] == "passed"
        assert result["source_record_sha256"] == original_sha


def test_competing_imports_cannot_certify_the_other_receipt(tmp_path, monkeypatch):
    bundle, pinned, source, baseline = make_pinned_receipt(tmp_path, monkeypatch)
    unpinned = tmp_path / "unpinned.json"
    record = read_json(pinned)
    record.pop("protocol")
    record["episodes"] = record["baseline_episodes"]
    write_json(unpinned, record)
    kwargs = dict(reference=source, baseline=baseline, suite="robotwin2-full")
    first_publishing, second_waiting = Event(), Event()
    original_lock = fcntl.flock
    status_path = bundle / "validation/status.json"

    def observe_publish(target, value):
        if target == status_path and value["closed_loop"]["status"] == "passed":
            first_publishing.set()
            assert second_waiting.wait(10)
        write_json(target, value)

    def observe_lock(fd, operation):
        if first_publishing.is_set():
            try:
                with pytest.raises(BlockingIOError):
                    original_lock(fd, operation | fcntl.LOCK_NB)
            finally:
                second_waiting.set()
        original_lock(fd, operation)

    monkeypatch.setattr(evaluation, "write_json", observe_publish)
    monkeypatch.setattr(fcntl, "flock", observe_lock)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(import_quality_record, bundle, pinned, **kwargs)
        assert first_publishing.wait(10)
        second = workers.submit(import_quality_record, bundle, unpinned, **kwargs)
        assert first.result(timeout=15)["status"] == "passed"
        assert second.result(timeout=15)["status"] == "imported_pending_protocol"
    status = read_json(status_path)
    assert status["closed_loop"] == {"status": "pending"}
    assert status["quality"]["record_sha256"] == hash_file(unpinned)
    assert read_json(bundle / status["quality"]["record"]) == record


def test_validate_cli_converts_exports_and_protects_bundle_evidence(tmp_path, monkeypatch, capsys):
    from dexinf import cli

    bundle, receipt, source, baseline = make_pinned_receipt(tmp_path, monkeypatch, legacy_path=True)
    monkeypatch.setattr(cli, "resolve_model", {"student": source, "teacher": baseline}.__getitem__)
    record = read_json(receipt)
    args = [
        "validate",
        "--bundle",
        str(bundle),
        "--reference",
        "student",
        "--quality-baseline",
        "teacher",
        "--suite",
        "robotwin2-full",
    ]
    for role, episodes in (("candidate", "episodes"), ("baseline", "baseline_episodes")):
        metadata = record["protocol"][role + "_run"]
        run = warp_run_export(
            evaluation._robotwin2_protocol(),
            metadata,
            record[episodes],
            {"eval_code_path": metadata["eval_code_path"]},
        )
        path = tmp_path / (role + ".json")
        write_json(path, run)
        args.extend(["--" + role + "-run-json", str(path)])

    external = tmp_path / "converted.json"
    installed = bundle / "validation/quality.json"
    status = bundle / "validation/status.json"
    previous_export = tmp_path / "previous.json"
    write_json(previous_export, {"previous": True})
    external.symlink_to(previous_export)
    assert cli.main([*args, "--out", str(external)]) == 0
    assert not external.is_symlink()
    assert read_json(previous_export) == {"previous": True}
    assert hash_file(installed) == hash_file(external)
    assert read_json(status)["closed_loop"]["status"] == "passed"
    saved = hash_file(status), hash_file(installed)

    for protected in (status, bundle / "validation/parity.json", tmp_path / "candidate.json"):
        original_sha = hash_file(protected)
        assert cli.main([*args, "--out", str(protected)]) == 2
        assert "--out" in capsys.readouterr().err
        assert hash_file(protected) == original_sha

    candidate_path = tmp_path / "candidate.json"
    candidate = read_json(candidate_path)
    candidate["run"]["id"] = "second-candidate"
    write_json(candidate_path, candidate)

    def interrupt(*args, **kwargs):
        raise OSError("interrupted before import")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "import_quality_record", interrupt)
        assert cli.main([*args, "--out", str(installed)]) == 2
    assert (hash_file(status), hash_file(installed)) == saved
    assert cli.main([*args, "--out", str(installed)]) == 0
    assert read_json(status)["closed_loop"]["candidate_run_id"] == "second-candidate"

    def competing_writer(path, data):
        write_json(path, data)
        if path == external:
            write_json(path, {"kind": "another concurrent export"})

    monkeypatch.setattr(cli, "write_json", competing_writer)
    assert cli.main([*args, "--out", str(external)]) == 0
    assert read_json(external)["kind"] == "another concurrent export"
    assert read_json(installed)["protocol"]["candidate_run"]["id"] == "second-candidate"
