"""Capture PI0.5 JAX/PyTorch inference stages with the same fixed-noise fixture.

Run each backend in its own process on the same GPU. This is a numerical
diagnostic, not a latency benchmark or task-quality evaluation.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


def fixture_observation(path: Path) -> tuple[dict, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        observation = {
            "observation/image": data["base_image"],
            "observation/wrist_image": data["wrist_image"],
            "observation/state": data["state"],
            "prompt": str(data["prompt"]),
        }
        noise = data["noise"]
    if noise.shape != (10, 32) or noise.dtype != np.float32:
        raise ValueError("PI0.5 trace requires the saved (10,32) float32 noise")
    return observation, noise


def jax_trace(checkpoint: Path, observation: dict, noise: np.ndarray) -> tuple[dict, dict]:
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_types
    from openpi.models import pi0
    from openpi.policies import policy_config
    from openpi.training import config as training_config

    config = training_config.get_config("pi05_libero")
    policy = policy_config.create_trained_policy(
        config, checkpoint, sample_kwargs={"num_steps": 10}
    )
    transformed = policy._input_transform(observation.copy())
    batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], transformed)
    model_input = model_types.Observation.from_dict(batched)
    processed = model_types.preprocess_observation(None, model_input, train=False)
    model = policy._model
    _, vision = model.PaliGemma.img(processed.images["base_0_rgb"], train=False)
    prefix, prefix_mask, prefix_ar_mask = model.embed_prefix(processed)
    attention = pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix, None], mask=attention, positions=positions)
    x_t = jnp.asarray(noise)[None, ...]
    suffix, suffix_mask, suffix_ar_mask, condition = model.embed_suffix(
        processed, x_t, jnp.ones((1,), dtype=jnp.float32)
    )
    suffix_attention = pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
    suffix_to_prefix = einops.repeat(prefix_mask, "b p -> b s p", s=suffix.shape[1])
    full_attention = jnp.concatenate([suffix_to_prefix, suffix_attention], axis=-1)
    suffix_positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (_, suffix_out), _ = model.PaliGemma.llm(
        [None, suffix],
        mask=full_attention,
        positions=suffix_positions,
        kv_cache=kv_cache,
        adarms_cond=[None, condition],
    )
    velocity = model.action_out_proj(suffix_out[:, -10:])
    arrays = {
        "prefix_embeddings": np.asarray(prefix),
        "prefix_mask": np.asarray(prefix_mask),
        "prefix_positions": np.asarray(positions),
        "suffix_embeddings": np.asarray(suffix),
        "timestep_condition": np.asarray(condition),
        "first_velocity": np.asarray(velocity),
    }
    arrays.update(
        {f"input_image/{key}": np.asarray(value) for key, value in model_input.images.items()}
    )
    arrays.update(
        {f"processed_image/{key}": np.asarray(value) for key, value in processed.images.items()}
    )
    arrays.update(
        {
            "vision/stem": np.asarray(vision["stem"]),
            "vision/with_posemb": np.asarray(vision["with_posemb"]),
            "vision/encoder_input": np.asarray(vision["with_posemb"].astype(jnp.bfloat16)),
            "vision/encoded": np.asarray(vision["encoded"]),
            "vision/projected": np.asarray(vision["logits"]),
            "vision/block00_attn": np.asarray(vision["encoder"]["block00"]["sa"]),
            "vision/block00_after_attn": np.asarray(vision["encoder"]["block00"]["+sa"]),
            "vision/block00_mlp": np.asarray(vision["encoder"]["block00"]["mlp"]),
        }
    )
    arrays.update(
        {
            f"vision/block{layer:02d}": np.asarray(vision["encoder"][f"block{layer:02d}"]["+mlp"])
            for layer in (0, 1, 13, 26)
        }
    )
    return arrays, {"backend": "jax", "jax_version": jax.__version__}


def torch_trace(
    checkpoint: Path,
    observation: dict,
    noise: np.ndarray,
    device: str,
    precision_mode: str = "upstream",
) -> tuple[dict, dict]:
    import jax
    import torch
    from openpi.models import model as model_types
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from openpi.policies import policy_config
    from openpi.training import config as training_config

    def as_numpy(value):
        detached = value.detach().cpu()
        return detached.float().numpy() if detached.dtype == torch.bfloat16 else detached.numpy()

    config = training_config.get_config("pi05_libero")
    config = dataclasses.replace(
        config, model=dataclasses.replace(config.model, pytorch_compile_mode=None)
    )
    policy = policy_config.create_trained_policy(
        config, checkpoint, sample_kwargs={"num_steps": 10}, pytorch_device=device
    )
    if precision_mode == "strict":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    elif precision_mode != "upstream":
        raise ValueError(f"Unknown PI0.5 precision mode: {precision_mode}")
    transformed = policy._input_transform(observation.copy())
    batched = jax.tree.map(
        lambda x: torch.from_numpy(np.asarray(x).copy()).to(device)[None, ...], transformed
    )
    model_input = model_types.Observation.from_dict(batched)
    model = policy._model
    with torch.inference_mode():
        images, masks, lang, lang_masks, state = model._preprocess_observation(
            model_input, train=False
        )
        prefix, prefix_mask, prefix_ar_mask = model.embed_prefix(images, masks, lang, lang_masks)
        attention = make_att_2d_masks(prefix_mask, prefix_ar_mask)
        positions = torch.cumsum(prefix_mask, dim=1) - 1
        model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, kv_cache = model.paligemma_with_expert.forward(
            attention_mask=model._prepare_attention_masks_4d(attention),
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        x_t = torch.from_numpy(noise.copy()).to(device)[None, ...]
        timestep = torch.ones((1,), dtype=torch.float32, device=device)
        suffix, _, _, condition = model.embed_suffix(state, x_t, timestep)
        velocity = model.denoise_step(state, prefix_mask, kv_cache, x_t, timestep)
        vision = model.paligemma_with_expert.paligemma.vision_tower.vision_model
        stem = vision.embeddings.patch_embedding(
            images[0].to(dtype=vision.embeddings.patch_embedding.weight.dtype)
        )
        with_posemb = vision.embeddings(images[0])
        encoder_input = with_posemb
        if vision.encoder.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            encoder_input = encoder_input.to(torch.bfloat16)
        captured = {}
        layer0 = vision.encoder.layers[0]

        def record_attn(_module, _args, output):
            captured["attn"] = output[0]

        def record_mlp(_module, _args, output):
            captured["mlp"] = output

        attn_hook = layer0.self_attn.register_forward_hook(record_attn)
        mlp_hook = layer0.mlp.register_forward_hook(record_mlp)
        try:
            vision_layers = vision.encoder(encoder_input, output_hidden_states=True)
        finally:
            attn_hook.remove()
            mlp_hook.remove()
        encoded = vision.post_layernorm(vision_layers.last_hidden_state)
        projected = model.paligemma_with_expert.paligemma.multi_modal_projector(encoded)
    values = {
        "prefix_embeddings": prefix,
        "prefix_mask": prefix_mask,
        "prefix_positions": positions,
        "suffix_embeddings": suffix,
        "timestep_condition": condition,
        "first_velocity": velocity,
    }
    values.update({f"input_image/{key}": value for key, value in model_input.images.items()})
    values.update(
        {
            f"processed_image/{key}": value
            for key, value in zip(model_input.images, images, strict=True)
        }
    )
    values.update(
        {
            "vision/stem": stem.permute(0, 2, 3, 1),
            "vision/with_posemb": with_posemb,
            "vision/encoder_input": encoder_input,
            "vision/encoded": encoded,
            "vision/projected": projected,
            "vision/block00_attn": captured["attn"],
            "vision/block00_after_attn": encoder_input + captured["attn"],
            "vision/block00_mlp": captured["mlp"],
        }
    )
    values.update(
        {
            f"vision/block{layer:02d}": vision_layers.hidden_states[layer + 1]
            for layer in (0, 1, 13, 26)
        }
    )
    arrays = {key: as_numpy(value) for key, value in values.items()}
    return arrays, {
        "backend": "pytorch",
        "torch_version": torch.__version__,
        "device": device,
        "precision_mode": precision_mode,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "original_dtypes": {key: str(value.dtype) for key, value in values.items()},
    }


def save_trace(arrays: dict, metadata: dict, fixture: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    metadata.update(
        {
            "timestamp_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "fixture": str(fixture),
            "trace": str(out),
            "arrays": {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for key, value in arrays.items()
            },
        }
    )
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("jax", "pytorch"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision-mode", choices=("upstream", "strict"), default="upstream")
    args = parser.parse_args()
    obs, fixed_noise = fixture_observation(args.fixture)
    if args.backend == "jax":
        values, meta = jax_trace(args.checkpoint, obs, fixed_noise)
    else:
        values, meta = torch_trace(
            args.checkpoint, obs, fixed_noise, args.device, args.precision_mode
        )
    save_trace(values, meta, args.fixture, args.out)
    print(args.out)
