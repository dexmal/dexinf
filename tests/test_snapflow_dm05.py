"""Exercise real OpenDM DM05 layers, bootstrap, gradients and student reload."""

# ruff: noqa: E402
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("opendm")

from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig
from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
from dexinf.models import get_definition, resolve_model
from dexinf.models.dm05.snapflow import DM05DistillationAdapter, TARGET_KEYS
from dexinf.distill._io import file_record, model_digest, read_json, write_json
from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.method import DistillationModule


def _tiny_model(chunk_size=10):
    text = Gemma3TextConfig(
        hidden_size=16,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        vocab_size=32,
        layer_types=["full_attention"],
        sliding_window=16,
        rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 10000.0}},
    )
    vision = SiglipVisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=448,
        patch_size=224,
    )
    vlm = Gemma3Config(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        mm_tokens_per_image=4,
        image_token_id=3,
        boi_token_id=4,
        eoi_token_id=5,
    )
    config = DM05Config(
        vlm_config=vlm,
        action_config=Gemma3TextConfig(**text.to_dict()),
        action_dim=32,
        chunk_size=chunk_size,
    )
    model = DM05ForConditionalGeneration(config)
    model.set_precision_policy("fp32_mixed")
    model.set_attention_implementation(
        llm_attn_implementation="sdpa",
        vision_attn_implementation="sdpa",
        action_attn_implementation="sdpa",
        bf16=False,
    )
    return model


def _batch(model_id="dm05-libero"):
    definition = get_definition(model_id)
    nviews = len(definition["cameras"])
    chunk, action_dim = definition["chunk_size"], definition["action_dim"]
    batch_size = 2
    ids = torch.tensor([[2] + [3] * (4 * nviews) + [1]]).expand(batch_size, -1).clone()
    action = torch.zeros(batch_size, chunk, 32)
    action[..., :action_dim] = torch.rand(batch_size, chunk, action_dim) * 2 - 1
    mask = torch.zeros_like(action, dtype=torch.bool)
    mask[..., :action_dim] = True
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "token_type_ids": torch.tensor([[0] + [1] * (4 * nviews) + [0]]).expand_as(ids).clone(),
        "pixel_values": torch.zeros(batch_size * nviews, 3, 448, 448),
        "action": action,
        "action_mask": mask,
    }


def _adapter(model_id="dm05-libero"):
    recipe = SnapFlowRecipe(
        batch_size=2,
        steps=1,
        export_every=1,
        precision_policy="fp32_mixed",
        ae_gradient_checkpointing=False,
    )
    definition = get_definition(model_id)
    return DM05DistillationAdapter(_tiny_model(definition["chunk_size"]), definition, recipe)


def _source(adapter, path):
    path.mkdir()
    for name in (
        "norm_stats.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    ):
        write_json(path / name, {"fixture": name})
    (path / "chat_template.jinja").write_text("test template")
    definition = adapter.definition
    return SimpleNamespace(
        path=path,
        definition=definition,
        identity={
            "model_sha256": "f" * 64,
            "revision": "test",
            "source_uri": str(path),
            "files": {p.name: file_record(p) for p in path.iterdir()},
        },
        effective_config=adapter.model.config.to_dict(),
    )


def test_target_bootstrap_preserves_rng_and_original_velocity():
    model = _tiny_model()
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    recipe = SnapFlowRecipe(
        batch_size=2, precision_policy="fp32_mixed", ae_gradient_checkpointing=False
    )
    adapter = DM05DistillationAdapter(model, get_definition("dm05-libero"), recipe)
    assert torch.equal(cpu_before, torch.get_rng_state())
    for before, after in zip(
        cuda_before, torch.cuda.get_rng_state_all() if cuda_before else [], strict=True
    ):
        assert torch.equal(before, after)
    batch = _batch()
    adapter.eval()
    with torch.no_grad(), adapter.autocast_context():
        condition = adapter.prepare_condition(batch)
        x = batch["action"]
        times = torch.full((2,), 0.4)
        embeds = model._action_input_proj(x * batch["action_mask"])
        original_cond = model._build_adarms_cond(times, embeds.dtype)
        suffix = model.model.action_expert(
            suffix_embeds=embeds,
            attention_mask=condition["mask"],
            position_ids=condition["positions"],
            prefix_cache_keys=condition["keys"],
            prefix_cache_values=condition["values"],
            adarms_cond=original_cond,
        )
        baseline = model._action_output_proj(suffix)
        actual = adapter.velocity(
            x, times, torch.zeros_like(times), condition, batch["action_mask"]
        )
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    adapter.assert_target_time(trained=False)


@pytest.mark.parametrize("model_id", ["dm05-libero", "dm05-robotwin2"])
def test_real_dm05_gradients_export_and_reload(tmp_path, model_id):
    adapter = _adapter(model_id)
    batch = _batch(model_id)
    adapter.train()
    module = DistillationModule(adapter, adapter.recipe)
    optimizer = torch.optim.AdamW((p for p in module.parameters() if p.requires_grad), lr=1e-3)
    with adapter.autocast_context():
        result = module(
            batch,
            noise=torch.ones_like(batch["action"]),
            time_u=torch.tensor([0.2, 0.7]),
        )
    result.loss.backward()
    for name, p in adapter.model.model.vlm.named_parameters():
        assert p.grad is None, name
    for group in (
        "action_expert",
        "action_in_proj",
        "action_out_proj",
        "time_mlp_in",
        "time_mlp_out",
        "target_time_mlp",
    ):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in getattr(adapter.model.model, group).parameters()
        ), group
    optimizer.step()
    adapter.assert_target_time(trained=True)
    source = _source(adapter, tmp_path / "source")
    exported = adapter.export(
        tmp_path / "student", source=source, step=1, data_digest="prepared-fixture"
    )
    manifest = read_json(exported / "manifest.json")
    assert manifest["distillation"]["target_time_keys"] == sorted(TARGET_KEYS)
    # The public resolver must agree on the portable student's effective spec.
    resolved = resolve_model(exported)
    assert resolved.identity["model_sha256"] == model_digest(manifest)
    restored = DM05DistillationAdapter.load_student(exported, device="cpu")
    adapter.eval()
    noise = torch.ones_like(batch["action"])
    inputs = {key: value for key, value in batch.items() if key != "action"}
    expected = adapter.inference_action(initial_noise=noise, **inputs)
    actual = restored.inference_action(initial_noise=noise, **inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (2, adapter.definition["chunk_size"], 32)
    assert torch.count_nonzero(actual[..., adapter.definition["action_dim"] :]) == 0
