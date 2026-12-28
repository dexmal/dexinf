"""Actual DM05 training/one-step adapter over installed OpenDM model APIs.

No copy of OpenDM is vendored. The adapter adds exactly four target-time
parameters after loading the original weights and preserves its runtime RoPE.
"""

from contextlib import nullcontext
import copy
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from dexinf.distill._io import hash_file, model_digest, verify_package
from dexinf.distill.config import SnapFlowRecipe


class TargetTimeMLP(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.in_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)


TARGET_KEYS = frozenset(
    f"model.target_time_mlp.{projection}.{name}"
    for projection in ("in_proj", "out_proj")
    for name in ("weight", "bias")
)
ACTION_GROUPS = (
    "action_expert",
    "action_in_proj",
    "action_out_proj",
    "time_mlp_in",
    "time_mlp_out",
    "target_time_mlp",
)


def resolve_source(source):
    if all(
        hasattr(source, field) for field in ("path", "definition", "identity", "effective_config")
    ):
        return source
    from dexinf.models import resolve_model

    return resolve_model(source)


class DM05DistillationAdapter(nn.Module):
    def __init__(self, model, definition, recipe):
        super().__init__()
        self.model = model
        self.definition = copy.deepcopy(definition)
        self.recipe = recipe
        hidden = model.model.action_in_proj.out_features
        if hasattr(model.model, "target_time_mlp"):
            raise ValueError("Target-time attachment requires an unextended OpenDM model")
        # fork_rng ensures adding target-time weights does not perturb the
        # caller's diffusion RNG. Zero after all base-checkpoint loading/init.
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(recipe.target_time_init_seed)
            with torch.device("cpu"):
                target = TargetTimeMLP(hidden)
            nn.init.normal_(
                target.in_proj.weight,
                std=float(model.config.action_config.initializer_range),
                generator=generator,
            )
            nn.init.zeros_(target.in_proj.bias)
            nn.init.zeros_(target.out_proj.weight)
            nn.init.zeros_(target.out_proj.bias)
        reference = model.model.action_in_proj.weight
        model.model.target_time_mlp = target.to(device=reference.device, dtype=reference.dtype)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for name in ACTION_GROUPS:
            for parameter in getattr(model.model, name).parameters():
                parameter.requires_grad_(True)
        model.model.vlm.eval()
        model.enable_gradient_checkpointing(
            vlm_gradient_checkpointing=False,
            ae_gradient_checkpointing=recipe.ae_gradient_checkpointing,
        )
        model.config.chunk_size = definition["chunk_size"]
        model.model.config.chunk_size = definition["chunk_size"]
        for name, value in {
            "snapflow_schema_version": 2,
            "snapflow_target_time_embedding": True,
            "snapflow_target_time_init_seed": recipe.target_time_init_seed,
            "sampling_mode": "snapflow1",
            "snapflow_velocity_clip": recipe.velocity_clip,
        }.items():
            setattr(model.config, name, value)
            setattr(model.model.config, name, value)
        self._trainable_provenance = self.trainable_summary()

    @classmethod
    def from_source(cls, source, recipe, device="cuda", init_from=None):
        source = resolve_source(source)
        if source.definition["model_id"] not in {"dm05-libero", "dm05-robotwin2"}:
            raise ValueError("SnapFlow training currently supports the two public base DM05 models")
        if Path(source.path, "adapter_config.json").exists():
            raise ValueError("Merge and register LoRA weights before SnapFlow bootstrap")
        if init_from is not None:
            initial = verify_package(init_from)
            if initial.get("source", {}).get("model_sha256") != source.identity["model_sha256"]:
                raise ValueError(
                    "Warm-start student must bind the same original model and prepared-data contract"
                )
        adapter = cls._load(
            source.path if init_from is None else init_from,
            source.definition,
            recipe,
            device,
            student=init_from is not None,
        )
        adapter.initial_student_identity = (
            {
                "model_sha256": model_digest(initial),
                "manifest_sha256": hash_file(Path(init_from) / "manifest.json"),
                "step": initial["distillation"]["step"],
            }
            if init_from is not None
            else None
        )
        return adapter

    @classmethod
    def load_student(cls, package, device="cuda", precision_policy=None):
        manifest = verify_package(package)
        if manifest.get("variant") != "snapflow1":
            raise ValueError("Expected a SnapFlow student model package")
        recipe = SnapFlowRecipe(**manifest["distillation"]["recipe"])
        if precision_policy is not None and precision_policy != recipe.precision_policy:
            raise ValueError("Student precision changes require a separate validation plan")
        return cls._load(package, manifest["definition"], recipe, device, student=True)

    @classmethod
    def _load(cls, path, definition, recipe, device, *, student):
        from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration

        manifest = verify_package(path) if student else None
        if student:
            if manifest.get("variant") != "snapflow1" or manifest.get("parent_model_id") not in {
                definition["model_id"],
                definition.get("parent_model_id"),
            }:
                raise ValueError("Warm-start student belongs to a different base model")
            declared = manifest.get("distillation", {})
            if declared.get("target_time_keys") != sorted(TARGET_KEYS):
                raise ValueError("Student target-time parameter contract is incomplete")
            if declared.get("recipe", {}).get("precision_policy") != recipe.precision_policy:
                raise ValueError("Warm start must preserve the exported precision policy")
        config = DM05Config.from_pretrained(str(path), local_files_only=True)
        config.chunk_size = definition["chunk_size"]
        if student and (
            getattr(config, "snapflow_schema_version", None) != 2
            or getattr(config, "sampling_mode", None) != "snapflow1"
            or getattr(config, "snapflow_target_time_embedding", None) is not True
            or getattr(config, "snapflow_velocity_clip", None)
            != declared["recipe"]["velocity_clip"]
            or getattr(config, "snapflow_target_time_init_seed", None)
            != declared["recipe"]["target_time_init_seed"]
        ):
            raise ValueError("Student config contradicts its schema-v2 SnapFlow1 recipe")
        dtype = torch.bfloat16 if recipe.precision_policy == "bf16_mixed" else torch.float32
        model, loading = DM05ForConditionalGeneration.from_pretrained(
            str(path),
            config=config,
            dtype=dtype,
            local_files_only=True,
            output_loading_info=True,
        )
        unexpected = set(loading.get("unexpected_keys", []))
        permitted = TARGET_KEYS if student else set()
        if (
            unexpected != permitted
            or loading.get("missing_keys")
            or loading.get("mismatched_keys")
            or loading.get("error_msgs")
        ):
            raise ValueError(f"OpenDM checkpoint did not load strictly: {loading}")
        model.set_precision_policy(recipe.precision_policy)
        model.set_attention_implementation(
            llm_attn_implementation="sdpa",
            vision_attn_implementation="sdpa",
            action_attn_implementation="sdpa",
            bf16=dtype == torch.bfloat16,
        )
        adapter = cls(model, definition, recipe)
        if student:
            from safetensors import safe_open

            weights = Path(path) / "model.safetensors"
            with safe_open(str(weights), framework="pt", device="cpu") as stream:
                if not TARGET_KEYS.issubset(stream.keys()):
                    raise ValueError("Student is missing target-time weights")
                state = {
                    key.removeprefix("model.target_time_mlp."): stream.get_tensor(key)
                    for key in TARGET_KEYS
                }
            adapter.model.model.target_time_mlp.load_state_dict(state, strict=True)
            adapter.assert_target_time(trained=True)
        else:
            adapter.assert_target_time(trained=False)
        return adapter.to(device)

    def assert_target_time(self, *, trained):
        module = self.model.model.target_time_mlp
        values = (module.out_proj.weight, module.out_proj.bias)
        if not all(torch.isfinite(p).all() for p in module.parameters()):
            raise ValueError("Target-time parameters must be finite")
        nonzero = any(torch.count_nonzero(value).item() != 0 for value in values)
        if nonzero != trained:
            raise ValueError(
                "Trained target-time output must be nonzero; bootstrap output must be exactly zero"
            )

    def train(self, mode=True):
        super().train(mode)
        self.model.model.vlm.eval()
        return self

    def trainable_summary(self):
        if hasattr(self, "_trainable_provenance"):
            return copy.deepcopy(self._trainable_provenance)
        allowed = tuple(f"model.{name}." for name in ACTION_GROUPS)
        names = {name: p.numel() for name, p in self.model.named_parameters() if p.requires_grad}
        if any(not name.startswith(allowed) for name in names):
            raise ValueError("Trainable parameters escaped the DM05 action path")
        groups = {
            group: sum(count for name, count in names.items() if name.startswith(f"model.{group}."))
            for group in ACTION_GROUPS
        }
        if not all(groups.values()):
            raise ValueError("An action-path trainable group is missing")
        return {"groups": groups, "total": sum(names.values()), "names": sorted(names)}

    def autocast_context(self):
        parameter = self.model.model.action_in_proj.weight
        if self.recipe.precision_policy == "fp32_mixed":
            from opendm.model.dm05.dm05_utils import dm05_autocast

            return dm05_autocast(parameter.device)
        return nullcontext()

    def prepare_condition(self, batch):
        from opendm.model.dm05.dm05_utils import (
            HISTORY_PAD_TOKEN_ID,
            make_suffix_attn_mask,
        )

        with torch.no_grad():
            kv_cache, prefix_hidden = self.model._compute_prefix_cache(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                token_type_ids=batch["token_type_ids"],
            )
            prefix_len = prefix_hidden.shape[1]
            keys, values = self.model._extract_prefix_cache_tensors(kv_cache)
        input_ids = batch["input_ids"]
        suffix_len = self.definition["chunk_size"]
        padding = self.model.model.vlm.model.language_model.padding_idx
        return {
            "keys": tuple(key.detach() for key in keys),
            "values": tuple(value.detach() for value in values),
            "mask": make_suffix_attn_mask(
                input_ids=input_ids,
                prefix_len=prefix_len,
                suffix_len=suffix_len,
                batch_size=input_ids.shape[0],
                device=input_ids.device,
                dtype=self.model.model.action_in_proj.weight.dtype,
                pad_token_id=padding,
                invisible_prefix_token_ids=(HISTORY_PAD_TOKEN_ID,),
            ),
            "positions": self.model._build_suffix_position_ids(
                prefix_len,
                suffix_len,
                input_ids.device,
                input_ids=input_ids,
                pad_token_id=padding,
                invisible_prefix_token_ids=(HISTORY_PAD_TOKEN_ID,),
            ),
        }

    def select_condition(self, condition, indices):
        return {
            key: tuple(t.index_select(0, indices) for t in value)
            if isinstance(value, tuple)
            else value.index_select(0, indices)
            for key, value in condition.items()
        }

    def velocity(self, x, current_time, target_time, condition, mask):
        from opendm.model.dm05.dm05_utils import linear_fp32, posemb_sincos

        embeds = self.model._action_input_proj(x * mask)
        current = self.model._build_adarms_cond(current_time, embeds.dtype)
        module = self.model.model.target_time_mlp
        target_emb = posemb_sincos(target_time, embeds.shape[-1], max_period=4.0)
        if self.recipe.precision_policy == "fp32_mixed":
            target = linear_fp32(
                F.silu(linear_fp32(target_emb.float(), module.in_proj)), module.out_proj
            )
        else:
            target = module.out_proj(F.silu(module.in_proj(target_emb.to(embeds.dtype))))
        suffix = self.model.model.action_expert(
            suffix_embeds=embeds,
            attention_mask=condition["mask"],
            position_ids=condition["positions"],
            prefix_cache_keys=condition["keys"],
            prefix_cache_values=condition["values"],
            adarms_cond=current + target,
        )
        return self.model._action_output_proj(suffix)

    @torch.no_grad()
    def inference_action(self, *, initial_noise, action_mask, **inputs):
        from dexinf.distill.method import SnapFlowMethod

        self.eval()
        expected = (inputs["input_ids"].shape[0], self.definition["chunk_size"], 32)
        if tuple(initial_noise.shape) != expected:
            raise ValueError(f"initial_noise must have shape {expected}")
        with self.autocast_context():
            return SnapFlowMethod(self.recipe).sample(
                self, self.prepare_condition(inputs), initial_noise, action_mask
            )

    def export(self, out, *, source, step, data_digest, state_dict=None, postprocess=None):
        """Write a complete portable student package, not optimizer state."""
        from dexinf.distill.export import export_student

        return export_student(
            self,
            out,
            source=source,
            step=step,
            data_digest=data_digest,
            state_dict=state_dict,
            postprocess=postprocess,
        )
