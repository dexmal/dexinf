"""Offline DM1 reference identities and fixed-input evidence for a single bundle."""

import hashlib
import re

from dexinf.artifacts import ArtifactError, contained_file, hash_file, read_json

from .checkpoint import REFERENCE as _REFERENCE

EPISODES = ("joint", "eef")
INSTRUCTION = "pick up the blue block"
FRAMES = range(80, 150, 5)
ORIGINAL_ENGINE = "native_vs_original_engine"
ROUTING_KEYS = _REFERENCE["routing_keys"]
ROUTES = _REFERENCE["routes"]


def reference_package(root):
    """Hash the complete reference checkout, excluding only Git metadata."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Reference engine requires an unmodified source tree")
    digest = hashlib.sha256()
    modules = {}
    paths = (
        p
        for directory in root.iterdir()
        if directory.name != ".git"
        for p in (directory, *directory.rglob("*"))
    )
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError("Reference engine must not contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Reference engine must contain regular files")
        name = path.relative_to(root).as_posix()
        sha = hash_file(path)
        digest.update(name.encode() + b"\0" + bytes.fromhex(sha))
        if path.suffix == ".py":
            modules.setdefault(path.parent.relative_to(root), {})[path.stem] = sha
    packages = [
        package
        for package, files in modules.items()
        if {"multigpu_engine", "custom_allreduce"} <= files.keys()
    ]
    if len(packages) != 1:
        raise ValueError("Reference engine tree differs from its pinned revision")
    package = packages[0]
    components = modules[package]
    if any(
        digest.hexdigest() != engine["engine_revision"]
        or components.get("multigpu_engine") != engine["engine_sha"]
        for engine in _REFERENCE["engines"].values()
    ):
        raise ValueError("Reference engine tree differs from its pinned revision")
    return ".".join(package.parts), components


def reference_sources(root):
    return reference_package(root)[1]


def direct_engine(target, tp, mode):
    route = ROUTES[target][str(tp)][mode]
    return {
        **route,
        **_REFERENCE["engines"][route["variant"]],
        "source_revision": _REFERENCE["source_revision"],
    }


def direct_identity(target, tp, mode):
    spec = direct_engine(target, tp, mode)
    return {key: spec[key] for key in ("engine_revision", "transport", "profile_sha256")}


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def require_hardware(http, direct, tp):
    """The two engines may use different transports on the same physical GPUs."""
    for hardware in (http, direct):
        if (
            not isinstance(hardware, dict)
            or set(hardware) != {"host_sha256", "gpu_uuid_sha256", "routing_sha256"}
            or not _sha(hardware["host_sha256"])
            or not _sha(hardware["routing_sha256"])
            or not isinstance(hardware["gpu_uuid_sha256"], list)
            or len(hardware["gpu_uuid_sha256"]) != tp
            or not all(_sha(gpu) for gpu in hardware["gpu_uuid_sha256"])
            or len(set(hardware["gpu_uuid_sha256"])) != tp
        ):
            raise ArtifactError(
                "Missing or invalid DM1 hardware evidence. Re-run both engines on the same host and ordered GPUs"
            )
    if any(http[k] != direct[k] for k in ("host_sha256", "gpu_uuid_sha256")):
        raise ArtifactError("DM1 reference and HTTP replay require the same host and ordered GPUs")


def _sidecar(path, directory, name, digest):
    relative = f"{directory}/{name}.json"
    file = contained_file(path, relative)
    if hash_file(file) != digest:
        raise ArtifactError(f"DM1 parity SHA256 mismatch: {relative}")
    return read_json(file)


def validate_parity(path, manifest, record, *, directory="validation"):
    coverage = record["coverage"]
    if coverage["cases"] != 28:
        raise ArtifactError("DM1 parity coverage requires exactly 28 cases")
    stages = coverage["stages"]
    if not all(isinstance(stage, str) for stage in stages) or not {
        "normalized_actions",
        "cot_tokens",
        "actions",
    }.issubset(stages):
        raise ArtifactError(
            "DM1 parity coverage requires normalized_actions, cot_tokens and actions"
        )

    target = manifest["target"]["name"]
    cot = manifest["contract"]["enable_cot"]
    mode = "cot" if cot else "nocot"
    tp = manifest["runtime_config"]["tp_size"]
    library = manifest["files"][manifest["runtime"]["library"]]["sha256"]
    evidence = record.get("evidence")
    if (
        record.get("quality_claim") is not False
        or not isinstance(evidence, dict)
        or evidence.get("comparison") != ORIGINAL_ENGINE
        or evidence.get("backend") != "native"
        or evidence.get("target") != target
        or evidence.get("engine_sha") != library
        or evidence.get("engine_profile") != {"mode": mode, "tp": tp}
        or type(evidence["engine_profile"]["tp"]) is not int
        or evidence.get("direct_engine_sha") != direct_engine(target, tp, mode)["engine_sha"]
        or evidence.get("direct_profile") != direct_identity(target, tp, mode)
        or type(evidence.get("trial")) is not int
        or evidence["trial"] < 1
        or not _sha(evidence.get("direct_sha256"))
        or not _sha(evidence.get("http_sha256"))
        or evidence["direct_sha256"] == evidence["http_sha256"]
    ):
        raise ArtifactError("Expected independent DM1 parity evidence for this library and route")

    require_hardware(evidence.get("hardware"), evidence.get("direct_hardware"), tp)
    inputs = _sidecar(path, directory, "requests", coverage["request_sha256"])
    noise = _sidecar(path, directory, "noise", coverage["noise_sha256"]).get("noise")
    requests = inputs.get("requests")
    if (
        inputs.get("instruction") != INSTRUCTION
        or inputs.get("enable_cot") is not cot
        or inputs.get("cameras") != manifest["contract"]["cameras"]
        or inputs.get("state") != [0.0] * 14
        or not all(type(v) in (int, float) for v in inputs["state"])
        or not all(isinstance(v, list) and len(v) == 28 for v in (requests, noise))
    ):
        raise ArtifactError("Invalid DM1 parity inputs")
    expected = [(name + "-slow", i) for name in EPISODES for i in FRAMES]
    videos, seeds = {}, {}
    for row, sample, (case, frame) in zip(requests, noise, expected, strict=True):
        if not all(
            isinstance(r, dict)
            and r.get("case") == case
            and type(r.get("frame")) is int
            and r["frame"] == frame
            for r in (row, sample)
        ):
            raise ArtifactError("Expected ordered DM1 parity cases")
        if (
            type(sample.get("seed")) is not int
            or sample["seed"] != 42 + frame
            or not _sha(sample.get("sha256"))
            or seeds.setdefault(frame, sample["sha256"]) != sample["sha256"]
            or type(row.get("control_step")) is not int
            or row["control_step"] != 6 * frame
            or row.get("history_frames") != list(range(frame - 80, frame, 5))
            or not all(type(i) is int for i in row["history_frames"])
            or type(row.get("prompt_tokens")) is not int
            or row["prompt_tokens"] < 1
            or type(row.get("tokens")) is not int
            or row["tokens"] < 0
            or bool(row["tokens"]) != cot
            or (row.get("token_sha256") == hashlib.sha256(b"").hexdigest()) == cot
            or not all(
                _sha(row.get(k))
                for k in ("video_sha", "normalized_sha256", "actions_sha256", "token_sha256")
            )
            or videos.setdefault(case, row["video_sha"]) != row["video_sha"]
        ):
            raise ArtifactError(f"Invalid DM1 parity evidence at {case}/{frame}")
