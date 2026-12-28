"""Replay pinned reference engine sources with a verified DM1 release and record the route."""

import argparse
import importlib
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from dexinf.artifacts import canonical_digest, contained_file, hash_file
from dexinf.models.dm1 import checkpoint as releases
from dexinf.models.dm1 import parity
from tools import benchmark_dm1 as bench
from tools.diagnostics.dm1_hardware import collect_hardware


def _loaded_sources(root):
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] not in ("dexbotic", "playground"):
            continue
        path = getattr(module, "__file__", None)
        if path and not Path(path).resolve().is_relative_to(root):
            raise ValueError(f"Reference module imported from outside the pinned checkout: {name}")


def _capture(worker, components):
    route = worker.route
    target = {"4090": "nvidia/rtx4090", "PRO6K": "nvidia/pro6000", "H100": "nvidia/h100"}[
        route.family
    ]
    expected = bench.direct_profile(target, route.tp, "cot" if worker.cot else "nocot")
    settings = {key: os.environ.get(key) for key in route.settings()}
    profile = canonical_digest({"route": asdict(route), "settings": settings})
    engine = worker.engine
    kernel_keys = (
        "DM05_COT_W8_ROWS",
        "DM05_COT_REDUCE",
        "DM05_COT_SPEC_K",
        "DM05_COT_DRAFTER",
        "DM05_COT_MIN_DRAFT_TOKENS",
    )
    if (
        profile != expected["profile_sha256"]
        or route.extension != "none"
        or settings["COT_WIDTHS"] != expected["widths"]
        or settings["DM05_TRANSPORT"] != expected["transport"]
        or route.vision != expected["vision"]
        or route.name != expected["route"]
        or route.policy != expected["policy"]
        or engine.tp_size != route.tp
        or engine.spec_policy != route.policy
        or engine.gpu_ids != list(range(route.tp))
        or not engine.cot_decode_w8a16
        or engine.cot_drafter != "enhanced"
        or engine.cot_spec_k != int(settings["DM05_COT_SPEC_K"])
        or engine.vlm_comm_mode != "2stage_int8"
        or engine.ae_comm_mode != "1shot_int8"
        or engine.hybrid_prefix_cache
        or engine.cot_kernel_options != {k: settings[k] for k in kernel_keys}
    ):
        raise ValueError("Reference engine is not running the pinned reference engine profile")
    return {
        "target": target,
        "route": route.name,
        "policy": engine.spec_policy,
        "widths": settings["COT_WIDTHS"],
        "vision": route.vision,
        "variant": route.transport,
        "transport": settings["DM05_TRANSPORT"],
        "engine_sha": components["multigpu_engine"],
        "engine_revision": expected["engine_revision"],
        "source_revision": expected["source_revision"],
        "profile_sha256": profile,
        "hardware": collect_hardware(engine.gpu_ids),
        "component_sha": components,
        "plan": "sd",
    }


def _legacy_view(checkpoint, directory, release):
    """Expose verified public metadata under the names used by the pinned Python engine."""
    directory.mkdir()
    for name, digest in (release["dm1_flash_metadata"] | release["reference_metadata"]).items():
        src = contained_file(checkpoint, name)
        dst = directory / name
        if name == "config.json":
            raw = src.read_bytes().replace(b'"dm1_flash"', b'"dexbotic_dm05_qwen35"')
            dst.write_bytes(raw.replace(b'"DM1FlashForCausalLM"', b'"DM05Qwen35ForCausalLM"'))
            digest = release["hf_metadata"][name]
        elif name == "processor_config.json":
            if hash_file(src) != release["public_processors"]["dm1_flash_metadata"]:
                raise ValueError("Unexpected DM1-Flash processor configuration")
            raw = src.read_bytes().replace(b'"dm1_flash"', b'"dm05_qwen35"')
            dst.write_bytes(raw.replace(b'"dm1_', b'"dm05_'))
            digest = release["public_processors"]["hf_metadata"]
        else:
            dst.write_bytes(src.read_bytes())
        if hash_file(dst) != digest:
            raise ValueError(f"Unexpected legacy reference metadata: {name}")
    (directory / "model.safetensors").symlink_to(contained_file(checkpoint, "model.safetensors"))
    return directory


def replay(reference_engine, checkpoint, inputs, mode, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(reference_engine.resolve()):
        raise ValueError("Keep replay data outside the reference engine tree")
    if os.environ.get("FLA_CACHE_MODE", "disabled") != "disabled":
        raise ValueError("Custom FLA kernel selections are diagnostic only")
    if not __debug__ or os.environ.get("DM05_04_EXTENSION", "none") != "none":
        raise ValueError("Expected default reference engine with Python assertions enabled")
    package, components = parity.reference_package(reference_engine)
    root = reference_engine.resolve()
    if any(name.split(".")[0] in ("dexbotic", "playground") for name in sys.modules):
        raise ValueError("Run reference capture in a fresh Python process")
    sys.path.insert(0, str(root))
    sys.dont_write_bytecode = True
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    script = importlib.import_module("playground.dm05.inference.replay04")
    piperx = importlib.import_module(f"{package}.piperx")
    _loaded_sources(root)
    checkpoint = checkpoint.resolve(strict=True)
    matched, metadata_key = releases.match_metadata(
        {
            name: {"sha256": hash_file(contained_file(checkpoint, name))}
            for name in releases.METADATA_FILES
        },
    )
    release = releases.CHECKPOINTS[matched]
    weight_sha = release["weights_sha256"]
    engine_path = checkpoint
    verifier = piperx.verify_checkpoint
    if "reference_metadata" in release:
        # The pinned reference engine source only knows the original 120k release.
        # Bind this trial to the 6k assets without changing its inference code.
        expected = release[metadata_key] | release["reference_metadata"]
        if metadata_key != "metadata":
            expected["processor_config.json"] = release["public_processors"][metadata_key]

        def verifier(path):
            if path != engine_path:
                raise ValueError("Unexpected reference engine checkpoint directory")
            for name, digest in expected.items():
                if hash_file(contained_file(checkpoint, name)) != digest:
                    raise ValueError(f"DM1 reference checkpoint metadata differs: {name}")
            if hash_file(contained_file(checkpoint, "model.safetensors")) != weight_sha:
                raise ValueError("DM1 reference checkpoint weights differ")

    original = piperx.PiperXInference
    observed = {}

    @contextmanager
    def observe(*args, **kwargs):
        # Use the original engine object for every call and collect outside the timed loop.
        with original(*args, **kwargs) as worker:
            observed.update(_capture(worker, components))
            yield worker
            if observed != _capture(worker, components):
                raise ValueError("DM1 hardware or profile changed during replay")

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        if metadata_key == "dm1_flash_metadata":
            engine_path = _legacy_view(checkpoint, Path(tmp).resolve() / "legacy", release)
        raw = Path(tmp) / "trial.jsonl"
        argv = [
            script.__file__,
            "--checkpoint",
            str(engine_path),
            "--inputs",
            str(inputs),
            "--mode",
            mode,
            "--out",
            str(raw),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(piperx, "PiperXInference", observe),
            patch.object(piperx, "verify_checkpoint", verifier),
            patch.object(piperx, "WEIGHT_SHA256", weight_sha),
        ):
            script.main()
        _loaded_sources(root)
        if not observed or components != parity.reference_sources(root):
            raise ValueError("DM1 reference sources changed during replay")
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        order = [(name + "-slow", frame) for name in parity.EPISODES for frame in parity.FRAMES]
        if [(row["case"], row["frame"]) for row in rows] != order:
            raise ValueError("Expected one complete reference engine trial")
        tp = len(observed["hardware"]["gpu_uuid_sha256"])
        expected = bench.direct_profile(observed["target"], tp, "cot" if mode == "cot" else "nocot")
        for row in rows:
            if (
                any(row[k] != observed[k] for k in row.keys() & observed.keys())
                or row["route"] != observed["route"]
                or row["extension"] != "none"
                or row["cot"] is not (mode == "cot")
                or type(row["tp"]) is not int
                or row["tp"] != tp
                or row["weight_sha"] != weight_sha
            ):
                raise ValueError("DM1 trial differs from the observed route")
            row.update({k: v for k, v in observed.items() if k not in row})
            bench.check_direct(row, expected)
        with out.open("x") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference-engine", "checkpoint", "inputs", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["cot", "no_cot"])
    replay(**vars(parser.parse_args()))
