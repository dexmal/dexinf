"""SnapFlow adapter for the official OpenPI PI0.5 PyTorch model.

The adapter keeps the PaliGemma prefix frozen, trains the complete action
expert path, and adds target-time conditioning only after a full original
checkpoint has loaded.  The action contract deliberately covers all 32 model
dimensions; LIBERO's seven-dimensional crop is an inference postprocess.
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import dataclasses
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from dexinf.distill.config import SnapFlowRecipe


class TargetTimeMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.in_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.silu(self.in_proj(value)))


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


def _make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    cumulative = torch.cumsum(att_masks, dim=1)
    attention = cumulative[:, None, :] <= cumulative[:, :, None]
    return attention & (pad_masks[:, None, :] * pad_masks[:, :, None])


def _detach_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_tree(item) for item in value)
    if isinstance(value, list):
        return [_detach_tree(item) for item in value]
    # Transformers Cache objects own tensor lists. They were created under
    # no_grad, so preserving the object avoids converting away cache metadata.
    return value


def _select_cache(cache, indices: torch.Tensor):
    if hasattr(cache, "batch_select_indices"):
        selected = copy.deepcopy(cache)
        result = selected.batch_select_indices(indices)
        return selected if result is None else result
    if isinstance(cache, tuple):
        return tuple(_select_cache(item, indices) for item in cache)
    if isinstance(cache, list):
        return [_select_cache(item, indices) for item in cache]
    if isinstance(cache, torch.Tensor):
        return cache.index_select(0, indices)
    raise TypeError(f"Unsupported PI0.5 prefix cache type: {type(cache)!r}")


class PI05DistillationAdapter(nn.Module):
    """Architecture adapter consumed by :class:`SnapFlowMethod`.

    ``model`` must be an unextended, fully loaded ``PI0Pytorch`` instance.
    Its original mixed working dtypes are retained exactly. A PI0.5-specific
    optimizer may maintain FP32 masters for BF16 trainables; this adapter never
    blanket-casts the model or runs the upstream forward under blanket AMP.
    """

    def __init__(self, model: nn.Module, definition: dict, recipe: SnapFlowRecipe):
        super().__init__()
        self.model = model
        self.definition = copy.deepcopy(definition)
        self.recipe = recipe
        self._validate_contract()
        if hasattr(model, "target_time_mlp"):
            raise ValueError("Target-time conditioning requires an unextended PI0.5 model")

        hidden = model.action_in_proj.out_features
        initializer_range = float(
            getattr(model.paligemma_with_expert.gemma_expert.config, "initializer_range", 0.02)
        )
        # Constructing the branch cannot perturb diffusion/data RNG. Its output
        # is zeroed after all source parameters have loaded.
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(recipe.target_time_init_seed)
            with torch.device("cpu"):
                target = TargetTimeMLP(hidden)
            nn.init.normal_(target.in_proj.weight, std=initializer_range, generator=generator)
            nn.init.zeros_(target.in_proj.bias)
            nn.init.zeros_(target.out_proj.weight)
            nn.init.zeros_(target.out_proj.bias)

        reference = model.action_in_proj.weight
        model.target_time_mlp = target.to(device=reference.device, dtype=torch.float32)

        for parameter in model.parameters():
            parameter.requires_grad_(False)
        trainable_modules = {
            "action_expert": model.paligemma_with_expert.gemma_expert.model,
            "action_in_proj": model.action_in_proj,
            "action_out_proj": model.action_out_proj,
            "time_mlp_in": model.time_mlp_in,
            "time_mlp_out": model.time_mlp_out,
            "target_time_mlp": model.target_time_mlp,
        }
        for module in trainable_modules.values():
            for parameter in module.parameters():
                parameter.requires_grad_(True)

        # gemma_expert.lm_head is not called by embed_suffix/denoise_step and is
        # intentionally frozen. Training it would allocate a large unused
        # optimizer state while changing no velocity.
        model.paligemma_with_expert.gemma_expert.lm_head.requires_grad_(False)
        self._prefix.eval()
        model.gradient_checkpointing_enabled = False
        for module in (
            self._prefix.language_model,
            self._prefix.vision_tower,
        ):
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = False
        expert = model.paligemma_with_expert.gemma_expert.model
        if hasattr(expert, "gradient_checkpointing"):
            expert.gradient_checkpointing = recipe.ae_gradient_checkpointing
        self._working_precision = self._validate_precision_boundaries()
        self._trainable_provenance = self.trainable_summary()
        self.assert_target_time(trained=False)

    @property
    def _prefix(self):
        # A property avoids registering the same large module twice in this
        # adapter's state_dict.
        return self.model.paligemma_with_expert.paligemma

    def _validate_contract(self) -> None:
        expected = {
            "model_id": "pi05-libero",
            "family": "pi05",
            "internal_action_dim": 32,
            "chunk_size": 10,
            "discrete_state_input": False,
        }
        if any(self.definition.get(key) != value for key, value in expected.items()):
            raise ValueError("PI0.5 SnapFlow requires the registered pi05-libero 10x32 contract")
        config = self.model.config
        if (
            not getattr(config, "pi05", False)
            or getattr(config, "action_dim", None) != 32
            or getattr(config, "action_horizon", None) != 10
            or getattr(config, "discrete_state_input", None) is not False
        ):
            raise ValueError("Loaded OpenPI config differs from pi05-libero")

    def _validate_precision_boundaries(self) -> dict:
        model = self.model
        expert = model.paligemma_with_expert.gemma_expert.model
        boundaries = {
            "action_in_proj": str(model.action_in_proj.weight.dtype),
            "action_out_proj": str(model.action_out_proj.weight.dtype),
            "time_mlp_in": str(model.time_mlp_in.weight.dtype),
            "time_mlp_out": str(model.time_mlp_out.weight.dtype),
            "target_time_mlp": str(model.target_time_mlp.in_proj.weight.dtype),
            "expert_q_proj": str(expert.layers[0].self_attn.q_proj.weight.dtype),
        }
        precision = getattr(model.config, "dtype", None)
        if precision == "bfloat16":
            boundaries.update(
                {
                    "expert_input_adarms": str(expert.layers[0].input_layernorm.dense.weight.dtype),
                    "expert_post_adarms": str(
                        expert.layers[0].post_attention_layernorm.dense.weight.dtype
                    ),
                    "expert_final_adarms": str(expert.norm.dense.weight.dtype),
                }
            )
            expected = {
                "action_in_proj": "torch.float32",
                "action_out_proj": "torch.float32",
                "time_mlp_in": "torch.float32",
                "time_mlp_out": "torch.float32",
                "target_time_mlp": "torch.float32",
                "expert_q_proj": "torch.bfloat16",
                "expert_input_adarms": "torch.float32",
                "expert_post_adarms": "torch.float32",
                "expert_final_adarms": "torch.float32",
            }
            if boundaries != expected:
                raise ValueError(f"Loaded PI0.5 mixed-dtype boundaries differ: {boundaries}")
            embeddings = self._prefix.vision_tower.vision_model.embeddings
            prefix_fp32 = {
                "vision_patch": str(embeddings.patch_embedding.weight.dtype),
                "vision_position": str(embeddings.position_embedding.weight.dtype),
            }
            if set(prefix_fp32.values()) != {"torch.float32"}:
                raise ValueError(f"Loaded PI0.5 prefix FP32 boundaries differ: {prefix_fp32}")
            boundaries.update(prefix_fp32)
        elif precision != "float32":
            raise ValueError(f"Unsupported PI0.5 working precision: {precision!r}")
        return boundaries

    @staticmethod
    def _config(config, checkpoint: Path):
        from openpi.models.pi0_config import Pi0Config

        if config is None:
            config = checkpoint / "config.json"
        if isinstance(config, (str, Path)):
            values = json.loads(Path(config).read_text())
            config = {
                key: values[key]
                for key in (
                    "action_dim",
                    "action_horizon",
                    "max_token_len",
                    "paligemma_variant",
                    "action_expert_variant",
                )
                if key in values
            }
            config.update(
                {
                    "pi05": True,
                    "dtype": values.get("precision", values.get("dtype", "bfloat16")),
                    "discrete_state_input": values.get("discrete_state_input", False),
                }
            )
        if isinstance(config, dict):
            allowed = {
                "pi05",
                "action_dim",
                "action_horizon",
                "dtype",
                "discrete_state_input",
                "max_token_len",
                "paligemma_variant",
                "action_expert_variant",
            }
            unknown = set(config) - allowed
            if unknown:
                raise ValueError(f"Unsupported PI0.5 config fields: {sorted(unknown)}")
            config = Pi0Config(**config)
        if not isinstance(config, Pi0Config):
            raise TypeError("config must be a Pi0Config, mapping, or JSON path")
        # Checkpoint loading and target attachment must not trigger torch.compile.
        if dataclasses.is_dataclass(config):
            return dataclasses.replace(config, pytorch_compile_mode=None)
        config = copy.copy(config)
        config.pytorch_compile_mode = None
        return config

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint,
        definition,
        recipe,
        *,
        config=None,
        device="cuda",
    ):
        """Load a complete official OpenPI PyTorch conversion strictly.

        The checkpoint may be a directory containing ``model.safetensors`` or
        the safetensors file itself. Native-runtime extracted weights are not
        accepted because strict loading requires the full model state.
        """
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from safetensors.torch import load_model

        checkpoint = Path(checkpoint).expanduser().resolve()
        weights = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
        if not weights.is_file():
            raise FileNotFoundError(f"PI0.5 checkpoint is missing: {weights}")
        root = checkpoint if checkpoint.is_dir() else checkpoint.parent
        model_config = cls._config(config, root)
        model = PI0Pytorch(model_config)
        missing, unexpected = load_model(model, str(weights), strict=True, device="cpu")
        if missing or unexpected:
            raise ValueError(
                f"Official PI0.5 conversion did not load strictly: missing={missing}, "
                f"unexpected={unexpected}"
            )
        return cls(model, definition, recipe).to(device)

    def assert_target_time(self, *, trained: bool) -> None:
        module = self.model.target_time_mlp
        if not all(torch.isfinite(parameter).all() for parameter in module.parameters()):
            raise ValueError("Target-time parameters must be finite")
        nonzero = any(
            torch.count_nonzero(value).item() != 0
            for value in (module.out_proj.weight, module.out_proj.bias)
        )
        if nonzero != trained:
            raise ValueError(
                "Trained target-time output must be nonzero; bootstrap output must be exactly zero"
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self._prefix.eval()
        return self

    def trainable_summary(self) -> dict:
        if hasattr(self, "_trainable_provenance"):
            return copy.deepcopy(self._trainable_provenance)
        prefixes = {
            "action_expert": "paligemma_with_expert.gemma_expert.model.",
            "action_in_proj": "action_in_proj.",
            "action_out_proj": "action_out_proj.",
            "time_mlp_in": "time_mlp_in.",
            "time_mlp_out": "time_mlp_out.",
            "target_time_mlp": "target_time_mlp.",
        }
        names = {
            name: parameter.numel()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        if any(not any(name.startswith(prefix) for prefix in prefixes.values()) for name in names):
            raise ValueError("Trainable parameters escaped the PI0.5 action path")
        groups = {
            group: sum(count for name, count in names.items() if name.startswith(prefix))
            for group, prefix in prefixes.items()
        }
        if not all(groups.values()):
            raise ValueError("A PI0.5 action-path trainable group is missing")
        return {
            "groups": groups,
            "total": sum(names.values()),
            "names": sorted(names),
            "excluded": ["paligemma_with_expert.gemma_expert.lm_head.*"],
            "working_dtypes": copy.deepcopy(self._working_precision),
        }

    def autocast_context(self):
        # OpenPI performs its own explicit BF16 hidden-state casts based on
        # q_proj dtype and preserves FP32 AdaRMS/projection boundaries. An
        # explicitly disabled context also blocks an inherited outer AMP scope.
        parameter = self.model.action_in_proj.weight
        if parameter.device.type in {"cpu", "cuda"}:
            return torch.autocast(device_type=parameter.device.type, enabled=False)
        return nullcontext()

    def _batch_inputs(self, batch):
        if "observation" in batch:
            augment = batch.get("augment_images", self.training)
            if type(augment) is not bool:
                raise ValueError("augment_images must be an explicit boolean when provided")
            # This is the sole stochastic image-preprocessing call for the
            # batch. All FM/online/student suffix passes share its prefix.
            return self.model._preprocess_observation(batch["observation"], train=augment)
        required = ("images", "image_masks", "lang_tokens", "lang_masks", "state")
        if any(name not in batch for name in required):
            raise ValueError(f"PI0.5 batch requires {required} or observation")
        if batch.get("images_preprocessed") is not True:
            raise ValueError("Prepared PI0.5 boundary tensors require images_preprocessed=true")
        images = (
            list(batch["images"].values())
            if isinstance(batch["images"], dict)
            else list(batch["images"])
        )
        image_masks = (
            list(batch["image_masks"].values())
            if isinstance(batch["image_masks"], dict)
            else list(batch["image_masks"])
        )
        if len(images) != 3 or len(image_masks) != 3:
            raise ValueError("PI0.5 requires exactly three ordered image slots")
        return images, image_masks, batch["lang_tokens"], batch["lang_masks"], batch["state"]

    def prepare_condition(self, batch):
        images, image_masks, lang_tokens, lang_masks, state = self._batch_inputs(batch)
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
                images, image_masks, lang_tokens, lang_masks
            )
            q_weight = self._prefix.language_model.layers[0].self_attn.q_proj.weight
            if q_weight.dtype == torch.bfloat16:
                prefix_embs = prefix_embs.to(torch.bfloat16)
            prefix_masks = _make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            masks_4d = self.model._prepare_attention_masks_4d(prefix_masks)
            self._prefix.language_model.config._attn_implementation = "eager"  # noqa: SLF001
            _, cache = self.model.paligemma_with_expert.forward(
                attention_mask=masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
        return {
            "past_key_values": _detach_tree(cache),
            "prefix_pad_masks": prefix_pad_masks.detach(),
            "state": state.detach(),
            "batch_size": int(prefix_pad_masks.shape[0]),
        }

    def select_condition(self, condition, indices):
        indices = indices.to(device=condition["prefix_pad_masks"].device, dtype=torch.long)
        return {
            "past_key_values": _select_cache(condition["past_key_values"], indices),
            "prefix_pad_masks": condition["prefix_pad_masks"].index_select(0, indices),
            "state": condition["state"].index_select(0, indices),
            "batch_size": int(indices.numel()),
        }

    @staticmethod
    def _require_full_action_mask(x, mask) -> None:
        if tuple(x.shape[-2:]) != (10, 32) or mask.shape != x.shape:
            raise ValueError("PI0.5 SnapFlow action and mask must have shape [batch,10,32]")
        if mask.dtype != torch.bool:
            mask = mask.to(torch.bool)
        if not torch.all(mask):
            raise ValueError("PI0.5 trains all 32 action dimensions; action_mask must be all ones")

    def velocity(self, x, current_time, target_time, condition, mask):
        self._require_full_action_mask(x, mask)
        if current_time.shape != target_time.shape or current_time.shape != (x.shape[0],):
            raise ValueError("PI0.5 current and target time must have shape [batch]")
        suffix_embs, suffix_pad_masks, suffix_att_masks, current = self.model.embed_suffix(
            condition["state"], x, current_time
        )
        from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding

        target_emb = create_sinusoidal_pos_embedding(
            target_time,
            self.model.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=target_time.device,
        ).to(dtype=target_time.dtype)
        target = self.model.target_time_mlp(target_emb)

        prefix_pad_masks = condition["prefix_pad_masks"]
        suffix_len = suffix_pad_masks.shape[1]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_mask = prefix_pad_masks[:, None, :].expand(x.shape[0], suffix_len, prefix_len)
        suffix_mask = _make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_mask = torch.cat([prefix_mask, suffix_mask], dim=2)
        offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        positions = offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        masks_4d = self.model._prepare_attention_masks_4d(full_mask)
        expert = self.model.paligemma_with_expert.gemma_expert
        expert.model.config._attn_implementation = "eager"  # noqa: SLF001
        outputs, _ = self.model.paligemma_with_expert.forward(
            attention_mask=masks_4d,
            position_ids=positions,
            past_key_values=condition["past_key_values"],
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, current + target],
        )
        suffix = outputs[1][:, -self.definition["chunk_size"] :].to(torch.float32)
        return self.model.action_out_proj(suffix)

    @torch.no_grad()
    def inference_action(self, *, initial_noise, action_mask, **inputs):
        from dexinf.distill.method import SnapFlowMethod

        self.eval()
        self._require_full_action_mask(initial_noise, action_mask)
        if inputs.get("augment_images") is True:
            raise ValueError("PI0.5 inference forbids training image augmentation")
        if "observation" in inputs:
            inputs = {**inputs, "augment_images": False}
        with self.autocast_context():
            return SnapFlowMethod(self.recipe).sample(
                self, self.prepare_condition(inputs), initial_noise, action_mask
            )
