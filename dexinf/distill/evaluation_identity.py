"""Explicit RoboTwin record v2: execution identity versus episode provenance.

This is an offline evidence verifier, not a remote execution attestation. It
never upgrades old records or certifies simulator assets/GPU numerical parity.
"""

import hashlib
import json
from pathlib import Path
import re

from dexinf.artifacts import (
    canonical_digest as digest,
    contained_file,
    file_record,
    read_json,
)

COMMON_POLICY = (
    "opendm_exp_sha256",
    "opendm_transforms_sha256",
    "precision_policy",
    "noise_protocol",
    "cameras",
    "action_mode",
    "chunk_size",
    "state_dim",
    "action_dim",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(value):
    require(isinstance(value, dict), "Missing file identity")
    size = value.get("size_bytes", value.get("size"))
    sha = value.get("sha256")
    require(
        type(size) is int
        and size >= 0
        and isinstance(sha, str)
        and re.fullmatch(r"[0-9a-f]{64}", sha),
        "Malformed file identity",
    )
    return {"sha256": sha, "size_bytes": size}


def _verify(path, expected):
    actual = file_record(path)
    require(actual == _identity(expected), f"Content changed: {path}")
    return actual


def _bytes_record(value):
    return {"sha256": hashlib.sha256(value).hexdigest(), "size_bytes": len(value)}


def _seed_manifest(value):
    require(
        value.get("schema_version") == 1
        and isinstance(value.get("manifest_version"), str)
        and value.get("source", {}).get("type") == "robotwin2_expert_cache",
        "Only official typed expert seed manifests may be excluded from code",
    )
    rows = value.get("task_configs")
    require(isinstance(rows, list) and rows, "Empty seed manifest")
    groups = set()
    for row in rows:
        key = (row.get("task_name"), row.get("task_config"))
        seeds = row.get("seeds")
        require(
            all(isinstance(x, str) and x for x in key)
            and key not in groups
            and isinstance(seeds, list)
            and seeds
            and all(type(x) is int and x >= 0 for x in seeds)
            and len(set(seeds)) == len(seeds),
            "Malformed expert seed manifest",
        )
        groups.add(key)


def _rendered_asset(path, expected, assets, audit_row):
    """Permit exactly two unquoted YAML leaf values, preserving all other bytes.

    Both the locked historical rendering and current rendering must reproduce
    the same template bytes. The leaf paths must resolve to their inventoried
    URDF/collision assets. This deliberately is not a general YAML normalizer.
    """
    raw = path.read_bytes()
    template_path = path.with_name(path.stem + "_tmp.yml")
    template = template_path.read_bytes()
    fields = ("urdf_path", "collision_spheres")
    require(
        template.startswith(b"robot_cfg:\n  kinematics:\n")
        and template.count(b"${ASSETS_PATH}") == 2,
        "Unsupported rendered asset template",
    )
    canonical = raw
    targets, replacements = {}, {}
    for field in fields:
        pattern = rb"(?m)^    " + field.encode() + rb": ([^\r\n]+)$"
        before, after = list(re.finditer(pattern, raw)), list(re.finditer(pattern, template))
        require(len(before) == len(after) == 1, "Ambiguous resource path field")
        current, marker = before[0].group(1), after[0].group(1)
        require(
            marker.startswith(b"${ASSETS_PATH}/assets/")
            and current.startswith(b"/")
            and b'"' not in current
            and b"'" not in current,
            "Unsupported resource path value",
        )
        relative = marker[len(b"${ASSETS_PATH}/assets/") :].decode()
        target = contained_file(assets, relative)
        require(
            Path(current.decode()).resolve(strict=True) == target,
            "Resource alias resolves to a different asset",
        )
        targets[field] = {"path": relative, **file_record(target)}
        replacements[field] = (pattern, current, marker)
        canonical = re.sub(
            pattern, lambda m: m.group(0)[: m.start(1) - m.start()] + marker, canonical
        )
    require(canonical == template, "Non-path rendered configuration changed")
    observed = _bytes_record(raw)
    if observed != _identity(expected):
        require(audit_row is not None, "Changed rendered asset requires an explicit alias audit")
        require(
            audit_row.get("only_two_path_field_values_differ") is True,
            "Alias audit did not verify the two fields",
        )
        _verify(template_path, audit_row["template"])
        audit_fields = {row["field"]: row for row in audit_row["fields"]}
        require(
            set(audit_fields) == {"robot_cfg.kinematics." + f for f in fields},
            "Unexpected alias audit fields",
        )
        candidates = []
        for value_key, record_key in (
            ("parent_value", "parent_expected_raw"),
            ("observed_value", "observed_raw"),
        ):
            reconstructed = template
            for field in fields:
                row = audit_fields["robot_cfg.kinematics." + field]
                alias = Path(row[value_key])
                target = contained_file(assets, targets[field]["path"])
                require(
                    alias.resolve(strict=True) == target,
                    "Historical alias no longer resolves to the bound asset",
                )
                _verify(target, row["referenced_content"])
                pattern = replacements[field][0]
                reconstructed = re.sub(
                    pattern,
                    lambda m: m.group(0)[: m.start(1) - m.start()] + str(alias).encode(),
                    reconstructed,
                )
            identity = _bytes_record(reconstructed)
            require(
                identity == _identity(audit_row[record_key]),
                "Alias audit does not reconstruct the declared raw bytes",
            )
            candidates.append(identity)
        require(
            _identity(expected) in candidates,
            "Alias audit is not linked to this snapshot's locked bytes",
        )
    return {"template": _bytes_record(template), "references": targets}, {
        "observed_raw": observed,
        "locked_raw": _identity(expected),
        "normalization": "two_verified_yaml_resource_leaf_values_only",
    }


def source_execution_proof(code_path, *, asset_alias_audit=None):
    """Verify source bytes now; return semantic contract and raw provenance.

    No seed results are created here. This helper can compare a future sealed
    confirmation source with an already evaluated selection source offline.
    """
    code = Path(code_path).resolve(strict=True)
    lock_path = contained_file(code, "ROBOTWIN2_WARP_SNAPSHOT.json")
    lock = read_json(lock_path)
    files = lock.get("files")
    require(isinstance(files, dict) and files, "Source snapshot inventory is missing")
    source, seeds = {}, {}
    for name, expected in sorted(files.items()):
        path = contained_file(code, name)
        actual = _verify(path, expected)
        is_seed = re.fullmatch(r"\.warpv2_seed_manifests/[^/]+/manifest\.json", name)
        value = read_json(path) if is_seed else {}
        if is_seed and value.get("source", {}).get("type") == "robotwin2_expert_cache":
            _seed_manifest(value)
            seeds[name] = actual
        else:
            source[name] = actual
    for name in (
        "evaluation/policies/robotwin2_vla_agent.py",
        "evaluation/run_robotwin2_evaluation.py",
    ):
        require(name in source, f"Missing evaluator source entry: {name}")
    # Runtime may create caches/results, but may not inject another Python module.
    for top in ("evaluation", "RoboTwin"):
        for path in (code / top).rglob("*.py"):
            require(str(path.relative_to(code)) in source, "Uninventoried Python source")
    bindings = lock["external_bindings"]
    assets_binding = bindings["assets"]
    assets = Path(assets_binding["path"]).resolve(strict=True)
    require((code / "assets").resolve(strict=True) == assets, "Assets binding changed")
    audit_pointer = assets_binding.get("rendered_config_path_alias_audit")
    if asset_alias_audit is None and audit_pointer:
        asset_alias_audit = audit_pointer["path"]
    audit = read_json(asset_alias_audit) if asset_alias_audit else None
    if audit_pointer:
        require(
            asset_alias_audit is not None
            and file_record(asset_alias_audit)["sha256"] == audit_pointer["sha256"],
            "Snapshot alias audit identity mismatch",
        )
    audit_rows = {row["path"]: row for row in audit["rows"]} if audit else {}
    critical, observed = {}, {}
    require(
        isinstance(assets_binding.get("critical_configs"), dict)
        and assets_binding["critical_configs"],
        "Missing critical asset inventory",
    )
    for name, expected in sorted(assets_binding["critical_configs"].items()):
        path = contained_file(assets, name)
        if name in (
            "embodiments/aloha-agilex/curobo_left.yml",
            "embodiments/aloha-agilex/curobo_right.yml",
        ):
            critical[name], observed[name] = _rendered_asset(
                path, expected, assets, audit_rows.get(name)
            )
            for reference in critical[name]["references"].values():
                require(
                    reference["path"] in assets_binding["critical_configs"],
                    "Rendered resource references an uninventoried asset",
                )
                require(
                    _identity(reference)
                    == _identity(assets_binding["critical_configs"][reference["path"]]),
                    "Rendered resource content differs from snapshot",
                )
        else:
            critical[name] = _verify(path, expected)
    extension = bindings["curobo_hopper_extension"]
    ext_record = _verify(extension["path"], extension)
    semantic = {
        "schema_version": 2,
        "source_files": source,
        "critical_asset_configs": critical,
        "asset_binding": {
            "resolved_root": str(assets),
            "object_directories": assets_binding["object_directories"],
            "background_subdirectories": assets_binding["background_subdirectories"],
            "embodiments": assets_binding["embodiments"],
        },
        "curobo_hopper_extension": ext_record,
        "asset_scope": "critical_configs_and_referenced_files;large_asset_payloads_not_hashed",
    }
    evidence = {
        "raw_snapshot": file_record(lock_path),
        "seed_files": seeds,
        "rendered_assets": observed,
        "alias_audit": file_record(asset_alias_audit) if asset_alias_audit else None,
        "observation_scope": "bytes observed at export, not continuous historical filesystem attestation",
    }
    return semantic, evidence


# Every generated config field is assigned a role; new unclassified fields fail
# closed. Scheduling/paths cannot masquerade as code or silently change policy.
FIXED = (
    "instruction_type",
    "cameras",
    "action_horizon",
    "action_mode",
    "public_rgb_encoding",
    "robot_type",
    "inference_timeout_sec",
    "inference_retry_sec",
    "fixed_seed_setup_max_attempts",
)
PARAMETERS = {
    "code_path",
    "result_path",
    "suite",
    "task",
    "task_config",
    "ckpt_setting",
    "endpoint",
    "shard_id",
    "trial_start",
    "trial_count",
    "seeds",
    "seed_start",
    "eval_gpu_index",
    "process_index",
    "expert_cache_mode",
    "expert_cache_version",
    "expert_cache_dir",
}


def selected_execution_proof(run, result_root):
    """Bind actual selected result -> config -> code path and static script."""
    root = Path(result_root).resolve(strict=True)
    require(
        isinstance(run.get("gateway_url"), str) and run["gateway_url"],
        "Version 2 needs the actual run gateway URL in its retained snapshot",
    )
    attempts, fixed, scripts, observations = {}, None, set(), []
    for item in run["work_items"]:
        result = Path(item["result_file"]).resolve(strict=True)
        relative = result.relative_to(root)
        require(
            len(relative.parts) >= 4 and relative.parts[0] == "attempts",
            "Selected result lacks an attempt directory",
        )
        attempt = root / "attempts" / relative.parts[1]
        if attempt not in attempts:
            mapping = {}
            for path in (attempt / "configs").glob("*.json"):
                config = read_json(path)
                require(
                    set(config) == set(FIXED) | PARAMETERS,
                    "Unknown or missing selected runtime config field",
                )
                target = Path(config["result_path"]).resolve()
                require(target not in mapping, "Duplicate config result binding")
                mapping[target] = (path, config)
            script = contained_file(attempt, "scripts/robotwin2_shard.py")
            attempts[attempt] = (mapping, file_record(script))
        mapping, script = attempts[attempt]
        require(result in mapping, "Selected result lacks its actual shard config")
        path, config = mapping[result]
        require(
            config["endpoint"] == run["gateway_url"],
            "Selected config endpoint belongs to a different run gateway",
        )
        require(
            Path(config["code_path"]).resolve(strict=True)
            == Path(run["eval_code_path"]).resolve(strict=True),
            "Shard code binding mismatch",
        )
        result_data = read_json(result)
        expected = {
            "task": item["task_name"],
            "task_config": item["task_config"],
            "trial_start": item["trial_start"],
            "trial_count": item["trial_count"],
            "seeds": result_data["seeds"],
            "seed_start": result_data["seeds"][0],
            "suite": item["task_name"] + "__config__" + item["task_config"],
            "ckpt_setting": "robotwin2_warp_v2_" + run["id"],
        }
        for key, value in expected.items():
            require(config.get(key) == value, f"Selected config {key} mismatch")
        for key in (
            "cameras",
            "action_mode",
            "action_horizon",
            "robot_type",
            "instruction_type",
            "public_rgb_encoding",
            "expert_cache_mode",
            "expert_cache_version",
            "expert_cache_dir",
        ):
            require(
                config.get(key) == run["workload_config"].get(key),
                f"Selected config differs from run {key}",
            )
        current = {key: config[key] for key in FIXED}
        require(current["public_rgb_encoding"] is True, "Selected config is not public RGB")
        if fixed is None:
            fixed = current
        require(fixed == current, "Selected shards use different execution settings")
        scripts.add(script["sha256"])
        observations.append(
            {
                "work_item_id": item["id"],
                "task": item["task_name"],
                "setting": item["task_config"],
                "trial_start": item["trial_start"],
                "seeds": result_data["seeds"],
                "config": {"path": str(path.relative_to(root)), **file_record(path)},
                "script": script,
                "result": file_record(result),
            }
        )
    require(len(scripts) == 1 and observations, "Missing or inconsistent actual shard scripts")
    return {"script_sha256": scripts.pop(), "settings": fixed}, observations


def build_record_identity(
    run, result_root, episodes, *, run_snapshot, health_path, asset_alias_audit=None
):
    source, provenance = source_execution_proof(
        run["eval_code_path"], asset_alias_audit=asset_alias_audit
    )
    runtime, selected = selected_execution_proof(run, result_root)
    for key in ("eval_image", "service_image"):
        require(
            isinstance(run.get(key), str)
            and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", run[key]),
            f"Version 2 requires an immutable {key}",
        )
    health = read_json(health_path)
    require(all(key in health for key in COMMON_POLICY), "Missing shared policy health contract")
    execution = {
        "version": 2,
        "source": source,
        "runtime": runtime,
        "shared_policy": {key: health[key] for key in COMMON_POLICY},
        "shared_frontend": file_record(
            contained_file(
                run["service_code_path"], "tools/scripts/eval/serve_snapflow_reference.py"
            )
        ),
        "eval_image": run["eval_image"],
        "service_image": run["service_image"],
    }
    cfg = run["workload_config"]
    seed_path = contained_file(run["eval_code_path"], cfg["seed_manifest_path"])
    seed = read_json(seed_path)
    _seed_manifest(seed)
    require(
        seed["source"].get("cache_version") == cfg["expert_cache_version"]
        and cfg["expert_cache_mode"] in ("readonly", "readwrite"),
        "Expert cache namespace/mode is not bound to the seed manifest",
    )
    require(
        file_record(seed_path)["sha256"] == cfg["seed_manifest_sha256"],
        "Round manifest identity changed",
    )
    evidence = {
        "execution": execution,
        "source_provenance": provenance,
        "verifier": file_record(__file__),
        "artifacts": {
            "run_snapshot": {
                "path": str(Path(run_snapshot).resolve()),
                **file_record(run_snapshot),
            },
            "health": {"path": str(Path(health_path).resolve()), **file_record(health_path)},
            "result_root": str(Path(result_root).resolve()),
            "asset_alias_audit": str(Path(asset_alias_audit).resolve())
            if asset_alias_audit
            else None,
        },
        "selected_runtime": selected,
        "round": {
            "seed_manifest": seed,
            "seed_manifest_file": file_record(seed_path),
            "seed_manifest_content_sha256": digest(seed),
            "expert_cache_version": cfg["expert_cache_version"],
            "expert_cache_mode": cfg["expert_cache_mode"],
            "expert_cache_dir": cfg["expert_cache_dir"],
        },
        "gpu_scope": "No cross-GPU numerical equivalence certification; provider/GPU evidence is separate",
        "evidence_scope": "complete selected results, on-disk config/script linkage and source bytes observed at export",
    }
    return digest(execution), evidence


def _verify_model_service(record, run, health):
    """Re-resolve the actual model and role-specific entry before accepting it."""
    from dexinf.models import resolve_model

    model = resolve_model(run["service_model_path"])
    manifest_path = model.path / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    role = record["evidence"].get("evaluated_role")
    require(role in ("teacher", "student"), "Unknown evaluated model role")
    teacher = role == "teacher"
    require(not teacher or record["phase"] == "confirmation", "Teacher is confirmation only")
    require(
        manifest.get("variant", "base") == ("base" if teacher else "snapflow1"),
        "Evaluated role differs from actual model package",
    )
    sampling = (
        {"method": "legacy_euler", "steps": 10} if teacher else {"method": "snapflow1", "steps": 1}
    )
    require(model.definition["sampling"] == sampling, "Actual model sampling contract mismatch")
    original = model.identity if teacher else manifest["source"]
    require(
        record["model_sha256"] == model.identity["model_sha256"]
        and record["model_id"] == model.model_id == "dm05-robotwin2",
        "Record model identity differs from the actual evaluated package",
    )
    expected = {
        "model_id": model.model_id,
        "model_sha256": model.identity["model_sha256"],
        "weights_sha256": model.identity["files"]["model.safetensors"]["sha256"],
        "source_model_sha256": original["model_sha256"],
        "source_weights_sha256": original["files"]["model.safetensors"]["sha256"],
        "backend": "python_opendm_fast_teacher_evaluation_only"
        if teacher
        else "python_snapflow_reference_evaluation_only",
        "diffusion_steps": sampling["steps"],
        "ready": True,
        "public_rgb_encoding_required": True,
        "chunk_size": 50,
        "action_dim": 14,
        "state_dim": 14,
        "action_mode": "absolute",
        "cameras": model.definition["cameras"],
    }
    expected.update(
        {"sampling_method": "legacy_euler", "target_time_embedding": False}
        if teacher
        else {"current_time": 1, "target_time": 0}
    )
    for key, value in expected.items():
        require(
            type(health.get(key)) is type(value) and health[key] == value,
            f"Actual model/health identity mismatch: {key}",
        )
    entry_name = "serve_teacher_reference.py" if teacher else "serve_snapflow_reference.py"
    entry = contained_file(run["service_code_path"], "tools/scripts/eval/" + entry_name)
    require(
        file_record(entry)["sha256"] == health["reference_entry_sha256"],
        "Actual served entry identity mismatch",
    )
    if teacher:
        shared = contained_file(
            run["service_code_path"], "tools/scripts/eval/serve_snapflow_reference.py"
        )
        require(
            file_record(shared)["sha256"] == health.get("shared_transport_sha256"),
            "Actual teacher transport identity mismatch",
        )
    require(
        run["workload_config"]["diffusion_steps"] == sampling["steps"],
        "Run sampling differs from actual model role",
    )


def _verify_local_evidence(record, proof):
    """V2 requires accessible retained artifacts; embedded fields are not authority."""
    artifacts = proof.get("artifacts", {})
    for key in ("run_snapshot", "health"):
        binding = artifacts.get(key, {})
        require(isinstance(binding.get("path"), str), "Version 2 requires retained local evidence")
        _verify(binding["path"], binding)
    run = read_json(artifacts["run_snapshot"]["path"])
    health = read_json(artifacts["health"]["path"])
    require(
        run.get("id") == record.get("run_id")
        and run.get("status") == "succeeded"
        and run.get("workload_type") == "robotwin2",
        "Retained run is not this completed evaluation",
    )
    require(
        health == record["evidence"].get("health"), "Embedded health differs from retained health"
    )
    source, provenance = source_execution_proof(
        run["eval_code_path"], asset_alias_audit=artifacts.get("asset_alias_audit")
    )
    require(
        source == proof["execution"]["source"]
        and provenance["raw_snapshot"] == proof["source_provenance"]["raw_snapshot"],
        "Retained evaluator source differs from execution proof",
    )
    root = Path(artifacts["result_root"]).resolve(strict=True)
    require(root.name == run["id"], "Retained result root differs from run")
    runtime, selected = selected_execution_proof(run, root)
    require(
        runtime == proof["execution"]["runtime"] and selected == proof["selected_runtime"],
        "Embedded runtime proof differs from retained selected files",
    )
    for key in ("eval_image", "service_image"):
        require(run[key] == proof["execution"][key], "Retained image identity mismatch")
    require(
        {key: health[key] for key in COMMON_POLICY} == proof["execution"].get("shared_policy"),
        "Retained common policy contract mismatch",
    )
    require(
        file_record(
            contained_file(
                run["service_code_path"], "tools/scripts/eval/serve_snapflow_reference.py"
            )
        )
        == proof["execution"].get("shared_frontend"),
        "Retained shared frontend identity mismatch",
    )
    cfg = run["workload_config"]
    groups = [
        {"task": task, "setting": setting, "episodes": run["episodes_per_task"]}
        for task in sorted(run["suites"])
        for setting in ("demo_clean", "demo_randomized")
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
    settings_sha = hashlib.sha256(
        json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require(
        record["protocol"].get("task_settings") == groups
        and record["protocol"].get("settings_sha256") == settings_sha
        and record["protocol"].get("noise_protocol") == health["noise_protocol"],
        "Record protocol differs from retained settings/noise contract",
    )
    path = contained_file(run["eval_code_path"], cfg["seed_manifest_path"])
    require(
        file_record(path) == proof["round"]["seed_manifest_file"]
        and file_record(path)["sha256"] == cfg["seed_manifest_sha256"]
        and read_json(path) == proof["round"]["seed_manifest"],
        "Embedded seed manifest differs from actual retained bytes",
    )
    for key in ("expert_cache_version", "expert_cache_mode", "expert_cache_dir"):
        require(cfg[key] == proof["round"][key], "Retained cache binding mismatch")
    sources = {row["work_item_id"]: row for row in record["evidence"]["result_sources"]}
    require(len(sources) == len(run["work_items"]), "Retained selected result coverage mismatch")
    for item in run["work_items"]:
        require(
            item["status"] == "succeeded" and item["id"] in sources,
            "Retained work item incomplete or missing",
        )
        row = sources[item["id"]]
        path = contained_file(root, row["result_file"])
        require(
            path == Path(item["result_file"]).resolve(strict=True), "Retained result path mismatch"
        )
        _verify(path, row)
        result = read_json(path)
        require(
            row["seeds"] == result["seeds"]
            and row["ordered_episode_statuses"] == item["episode_statuses"],
            "Embedded outcomes differ from retained selected result/run",
        )
    _verify_model_service(record, run, health)


def validate_record_identity(record):
    """Check embedded proof linkage; never infer proof from a version label."""
    proof = record.get("evidence", {}).get("execution_identity_v2")
    require(isinstance(proof, dict), "Version 2 execution proof is missing")
    execution = proof.get("execution")
    require(
        isinstance(execution, dict) and execution.get("version") == 2,
        "Version 2 execution contract is missing",
    )
    require(
        record["protocol"].get("identity_version") == 2
        and record["protocol"]["evaluator_sha256"] == digest(execution),
        "Version 2 execution digest mismatch",
    )
    require(
        execution.get("source", {}).get("source_files")
        and execution.get("runtime", {}).get("script_sha256"),
        "Incomplete execution proof",
    )
    for name, identity in execution["source"]["source_files"].items():
        require(
            isinstance(name, str)
            and not name.startswith("/")
            and all(part not in ("", ".", "..") for part in name.split("/")),
            "Invalid execution source path",
        )
        _identity(identity)
    _identity(proof.get("source_provenance", {}).get("raw_snapshot"))
    for key in ("eval_image", "service_image"):
        require(
            re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", str(execution.get(key, ""))),
            "Execution proof needs immutable images",
        )
    round_info = proof.get("round", {})
    manifest = round_info.get("seed_manifest", {})
    _seed_manifest(manifest)
    require(
        manifest["source"].get("cache_version") == round_info.get("expert_cache_version")
        and round_info.get("expert_cache_mode") in ("readonly", "readwrite"),
        "Round expert cache does not match its seed manifest",
    )
    require(
        digest(manifest) == round_info.get("seed_manifest_content_sha256"),
        "Embedded round seed manifest changed",
    )
    _identity(round_info.get("seed_manifest_file"))
    expected = {
        (row["task_name"], row["task_config"]): row["seeds"] for row in manifest["task_configs"]
    }
    actual = {}
    for row in record["episodes"]:
        actual.setdefault((row["task"], row["setting"]), []).append(row["seed"])
    require(
        all(
            group in expected and seeds == expected[group][: len(seeds)]
            for group, seeds in actual.items()
        ),
        "Episodes differ from bound round manifest",
    )
    selected = proof.get("selected_runtime")
    require(isinstance(selected, list) and selected, "Selected runtime linkage is missing")
    require(
        len({row["work_item_id"] for row in selected}) == len(selected),
        "Duplicate selected runtime proof",
    )
    sources = record.get("evidence", {}).get("result_sources", [])
    require(
        len(sources) == len(selected)
        and len({row["work_item_id"] for row in sources}) == len(sources),
        "Selected result evidence coverage mismatch",
    )
    sources = {row["work_item_id"]: row for row in sources}
    derived = []
    for row in selected:
        _identity(row["config"])
        _identity(row["result"])
        _identity(row["script"])
        require(
            row["script"]["sha256"] == execution["runtime"]["script_sha256"],
            "Selected script does not match execution contract",
        )
        result = sources.get(row["work_item_id"], {})
        require(
            _identity(result) == _identity(row["result"]) and result.get("seeds") == row["seeds"],
            "Selected result identity or seed linkage mismatch",
        )
        labels = result.get("ordered_episode_statuses", [])
        require(
            len(labels) == len(row["seeds"]) and set(labels) <= {"success", "failed"},
            "Missing selected outcome labels",
        )
        for offset, (seed, label) in enumerate(zip(row["seeds"], labels)):
            trial = row["trial_start"] + offset
            group = row["task"], row["setting"]
            require(
                group in expected
                and 0 <= trial < len(expected[group])
                and seed == expected[group][trial],
                "Selected trial differs from manifest",
            )
            derived.append(
                {
                    "task": row["task"],
                    "setting": row["setting"],
                    "seed": seed,
                    "success": label == "success",
                }
            )
    order = lambda row: (row["task"], row["setting"], row["seed"])
    require(
        sorted(derived, key=order) == sorted(record["episodes"], key=order),
        "Episode outcomes differ from selected result evidence",
    )
    _verify_local_evidence(record, proof)
