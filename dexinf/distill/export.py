"""Atomic full student exports with source, training and runtime contracts."""

import copy
import importlib.metadata
import os
from pathlib import Path
import shutil
import tempfile

from ._io import file_record, hash_file, now, read_json, write_json


def export_student(adapter, out, *, source, step, data_digest, state_dict=None, postprocess=None):
    from dexinf.models.dm05.snapflow import TARGET_KEYS

    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite a student export: {out}")
    if type(step) is not int or step <= 0:
        raise ValueError("Student export requires at least one optimizer step")
    state = adapter.model.state_dict() if state_dict is None else state_dict
    if not TARGET_KEYS.issubset(state):
        raise ValueError("Export is missing target-time parameters")
    import torch

    if not all(torch.isfinite(state[name]).all() for name in TARGET_KEYS):
        raise ValueError("Target-time export contains nonfinite tensors")
    if not any(
        torch.count_nonzero(state[f"model.target_time_mlp.out_proj.{name}"]).item()
        for name in ("weight", "bias")
    ):
        raise ValueError("Trained export still has a zero target-time output projection")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        # OpenDM handles tied VLM embedding/lm_head tensors during safe export.
        adapter.model.save_pretrained(
            temporary, state_dict=state, safe_serialization=True, max_shard_size="100GB"
        )
        for name in (
            "norm_stats.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "chat_template.jinja",
        ):
            path = Path(source.path) / name
            if not path.is_file():
                raise ValueError(f"Source package is missing required inference asset {name}")
            shutil.copy2(path, temporary / name)
        definition = copy.deepcopy(source.definition)
        definition["sampling"] = {"method": "snapflow1", "steps": 1}
        effective = read_json(temporary / "config.json")
        effective["chunk_size"] = definition["chunk_size"]
        effective["dexinfer"] = {
            key: copy.deepcopy(definition[key])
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
        }
        import opendm.model.dm05.dm05_arch as architecture
        import opendm.model.dm05.dm05_utils as model_utils
        import dexinf.models.dm05.snapflow as adapter_module
        from . import method, config, runner, data, optimizer, ema

        manifest = {
            "schema_version": 1,
            "kind": "model_package",
            "model_id": definition["model_id"],
            "family": "dm05",
            "variant": "snapflow1",
            "display_name": definition["model_id"].replace("dm05-", "DM05Flash-"),
            "parent_model_id": source.definition["model_id"],
            "definition": definition,
            "effective_config": effective,
            "source": copy.deepcopy(source.identity),
            "created_at_utc8": now(),
            "distillation": {
                "method": "snapflow",
                "teacher_policy": "online_self",
                "step": step,
                "recipe": adapter.recipe.to_dict(),
                "data_manifest_digest": data_digest,
                "initial_student_identity": copy.deepcopy(
                    getattr(adapter, "initial_student_identity", None)
                ),
                "target_time_keys": sorted(TARGET_KEYS),
                "weights_only": True,
                "optimizer_resume_supported": False,
                "quality_status": "unvalidated",
                "trainable": adapter.trainable_summary(),
                "implementation": {
                    "opendm_arch_sha256": hash_file(architecture.__file__),
                    "opendm_utils_sha256": hash_file(model_utils.__file__),
                    "dexinfer_sources": {
                        module.__name__: hash_file(module.__file__)
                        for module in (adapter_module, method, config, runner, data, optimizer, ema)
                    },
                    "torch": importlib.metadata.version("torch"),
                    "transformers": importlib.metadata.version("transformers"),
                },
            },
            "files": {
                path.name: file_record(path)
                for path in sorted(temporary.iterdir())
                if path.is_file()
            },
        }
        if postprocess is not None:
            if not isinstance(postprocess, dict) or not postprocess:
                raise ValueError("Student postprocess provenance must be a nonempty mapping")
            manifest["distillation"]["postprocess"] = copy.deepcopy(postprocess)
            manifest["distillation"]["quality_status"] = "unvalidated_postprocess"
        write_json(temporary / "manifest.json", manifest)
        os.rename(temporary, out)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return out
