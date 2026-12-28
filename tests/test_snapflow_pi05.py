"""Focused CPU contracts for the OpenPI PI0.5 SnapFlow adapter."""

from types import ModuleType, SimpleNamespace
import sys

import pytest

torch = pytest.importorskip("torch")
from torch import nn
import torch.nn.functional as F

from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.method import DistillationModule
from dexinf.models.pi05.snapflow import PI05DistillationAdapter


DEFINITION = {
    "model_id": "pi05-libero",
    "family": "pi05",
    "internal_action_dim": 32,
    "chunk_size": 10,
    "discrete_state_input": False,
}


class FakeConfig:
    def __init__(
        self,
        *,
        pi05=True,
        action_dim=32,
        action_horizon=10,
        discrete_state_input=False,
        dtype="float32",
        pytorch_compile_mode=None,
        **_,
    ):
        self.pi05 = pi05
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.discrete_state_input = discrete_state_input
        self.dtype = dtype
        self.pytorch_compile_mode = pytorch_compile_mode


class _Attention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)


class _Layer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = _Attention(hidden)


class _Language(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(hidden)])
        self.config = SimpleNamespace(_attn_implementation=None)
        self.gradient_checkpointing = False


class _Prefix(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.language_model = _Language(hidden)
        self.vision_tower = nn.Linear(hidden, hidden)
        self.vision_tower.gradient_checkpointing = False


class _ExpertBody(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.layers = nn.ModuleList([_Layer(hidden)])
        self.config = SimpleNamespace(_attn_implementation=None)
        self.gradient_checkpointing = False

    def forward(self, value):
        return self.proj(value)


class _Expert(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.model = _ExpertBody(hidden)
        self.lm_head = nn.Linear(hidden, 37, bias=False)
        self.config = SimpleNamespace(initializer_range=0.02)


class _Combined(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.paligemma = _Prefix(hidden)
        self.gemma_expert = _Expert(hidden)

    def forward(self, *, inputs_embeds, adarms_cond=None, **_):
        if inputs_embeds[1] is None:
            prefix = inputs_embeds[0]
            # A legacy-cache-shaped fixture whose batch dimension is explicit.
            cache = ((prefix[:, :1].detach(), prefix[:, 1:2].detach()),)
            return (prefix, None), cache
        suffix = self.gemma_expert.model(inputs_embeds[1])
        suffix = suffix + adarms_cond[1][:, None, :]
        return (None, suffix), None


class FakePI05(nn.Module):
    def __init__(self, config=None, hidden=8):
        super().__init__()
        self.config = config or FakeConfig()
        self.paligemma_with_expert = _Combined(hidden)
        self.action_in_proj = nn.Linear(32, hidden)
        self.action_out_proj = nn.Linear(hidden, 32)
        self.time_mlp_in = nn.Linear(hidden, hidden)
        self.time_mlp_out = nn.Linear(hidden, hidden)
        self.gradient_checkpointing_enabled = False
        self.prefix_calls = 0
        self.preprocess_modes = []

    def _prepare_attention_masks_4d(self, mask):
        return mask[:, None]

    def embed_prefix(self, images, image_masks, lang_tokens, lang_masks):
        self.prefix_calls += 1
        batch = lang_tokens.shape[0]
        # Include a per-example marker so subset cache selection is observable.
        markers = torch.arange(batch, dtype=torch.float32)[:, None, None]
        embeddings = markers.expand(batch, 4, self.action_in_proj.out_features).clone()
        pad = torch.ones(batch, 4, dtype=torch.bool)
        att = torch.zeros(batch, 4, dtype=torch.bool)
        return embeddings, pad, att

    def _preprocess_observation(self, observation, *, train):
        self.preprocess_modes.append(train)
        return observation

    def embed_suffix(self, state, actions, timestep):
        del state
        embeddings = self.action_in_proj(actions)
        time = timestep[:, None].expand(-1, embeddings.shape[-1])
        condition = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time))))
        pad = torch.ones(actions.shape[:2], dtype=torch.bool)
        att = torch.zeros_like(pad)
        att[:, 0] = True
        return embeddings, pad, att, condition


def _install_fake_openpi(monkeypatch):
    root = ModuleType("openpi")
    models = ModuleType("openpi.models")
    config_module = ModuleType("openpi.models.pi0_config")
    config_module.Pi0Config = FakeConfig
    model_pkg = ModuleType("openpi.models_pytorch")
    pi_module = ModuleType("openpi.models_pytorch.pi0_pytorch")
    pi_module.PI0Pytorch = FakePI05

    def sinusoid(time, dimension, *, min_period, max_period, device):
        del min_period, max_period, device
        return time[:, None].expand(-1, dimension)

    pi_module.create_sinusoidal_pos_embedding = sinusoid
    monkeypatch.setitem(sys.modules, "openpi", root)
    monkeypatch.setitem(sys.modules, "openpi.models", models)
    monkeypatch.setitem(sys.modules, "openpi.models.pi0_config", config_module)
    monkeypatch.setitem(sys.modules, "openpi.models_pytorch", model_pkg)
    monkeypatch.setitem(sys.modules, "openpi.models_pytorch.pi0_pytorch", pi_module)


def _recipe():
    return SnapFlowRecipe(
        batch_size=2,
        steps=1,
        export_every=1,
        precision_policy="fp32_mixed",
        ae_gradient_checkpointing=False,
    )


def _batch(batch=2):
    action = torch.zeros(batch, 10, 32)
    action[..., :7] = torch.randn(batch, 10, 7)
    return {
        "images": [torch.zeros(batch, 3, 2, 2) for _ in range(3)],
        "image_masks": [torch.ones(batch, dtype=torch.bool) for _ in range(3)],
        "lang_tokens": torch.ones(batch, 3, dtype=torch.long),
        "lang_masks": torch.ones(batch, 3, dtype=torch.bool),
        "state": torch.zeros(batch, 32),
        "images_preprocessed": True,
        # LIBERO clean actions are padded, but all 32 dimensions remain valid
        # once full-shape noise is introduced.
        "action": action,
        "action_mask": torch.ones(batch, 10, 32, dtype=torch.bool),
    }


def test_zero_target_preserves_rng_diagonal_and_freezes_prefix(monkeypatch):
    _install_fake_openpi(monkeypatch)
    model = FakePI05()
    before = torch.get_rng_state().clone()
    adapter = PI05DistillationAdapter(model, DEFINITION, _recipe())
    assert torch.equal(before, torch.get_rng_state())
    assert all(not parameter.requires_grad for parameter in adapter._prefix.parameters())
    assert not any(name.startswith("_prefix.") for name in adapter.state_dict())
    assert all(
        not parameter.requires_grad
        for parameter in model.paligemma_with_expert.gemma_expert.lm_head.parameters()
    )
    assert all(
        parameter.dtype == torch.float32
        for parameter in adapter.parameters()
        if parameter.requires_grad
    )
    adapter.train()
    assert not adapter._prefix.training

    batch = _batch()
    condition = adapter.prepare_condition(batch)
    time = torch.tensor([0.3, 0.7])
    suffix, _, _, current = model.embed_suffix(batch["state"], batch["action"], time)
    baseline, _ = model.paligemma_with_expert.forward(
        inputs_embeds=[None, suffix], adarms_cond=[None, current]
    )
    baseline = model.action_out_proj(baseline[1].float())
    actual = adapter.velocity(
        batch["action"], time, torch.zeros_like(time), condition, batch["action_mask"]
    )
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    adapter.assert_target_time(trained=False)


def test_prefix_once_subset_cache_and_full_action_training(monkeypatch):
    _install_fake_openpi(monkeypatch)
    adapter = PI05DistillationAdapter(FakePI05(), DEFINITION, _recipe())
    batch = _batch()
    module = DistillationModule(adapter, adapter.recipe)
    result = module(
        batch,
        noise=torch.randn_like(batch["action"]),
        time_u=torch.tensor([0.2, 0.8]),
    )
    assert adapter.model.prefix_calls == 1
    assert result.suffix_invocations == 3
    result.loss.backward()
    assert all(parameter.grad is None for parameter in adapter._prefix.parameters())
    for group in (
        adapter.model.action_in_proj,
        adapter.model.action_out_proj,
        adapter.model.time_mlp_in,
        adapter.model.time_mlp_out,
        adapter.model.target_time_mlp,
        adapter.model.paligemma_with_expert.gemma_expert.model,
    ):
        assert any(parameter.grad is not None for parameter in group.parameters())
    assert torch.count_nonzero(adapter.model.target_time_mlp.in_proj.weight.grad) == 0
    assert torch.count_nonzero(adapter.model.target_time_mlp.out_proj.bias.grad) > 0

    condition = adapter.prepare_condition(batch)
    selected = adapter.select_condition(condition, torch.tensor([1]))
    assert selected["batch_size"] == 1
    assert selected["past_key_values"][0][0].shape[0] == 1
    assert torch.equal(selected["past_key_values"][0][0], condition["past_key_values"][0][0][1:2])


def test_rejects_first_seven_only_mask(monkeypatch):
    _install_fake_openpi(monkeypatch)
    adapter = PI05DistillationAdapter(FakePI05(), DEFINITION, _recipe())
    batch = _batch()
    batch["action_mask"][..., 7:] = False
    with pytest.raises(ValueError, match="all 32 action dimensions"):
        DistillationModule(adapter, adapter.recipe)(
            batch,
            noise=torch.randn_like(batch["action"]),
            time_u=torch.tensor([0.2, 0.8]),
        )


def test_observation_preprocesses_once_with_explicit_augmentation_mode(monkeypatch):
    _install_fake_openpi(monkeypatch)
    adapter = PI05DistillationAdapter(FakePI05(), DEFINITION, _recipe())
    direct = _batch()
    observation = (
        direct["images"],
        direct["image_masks"],
        direct["lang_tokens"],
        direct["lang_masks"],
        direct["state"],
    )
    adapter.train()
    adapter.prepare_condition({"observation": observation})
    adapter.prepare_condition({"observation": observation, "augment_images": False})
    adapter.eval()
    adapter.prepare_condition({"observation": observation})
    assert adapter.model.preprocess_modes == [True, False, False]
    assert adapter.model.prefix_calls == 3
    with pytest.raises(ValueError, match="explicit boolean"):
        adapter.prepare_condition({"observation": observation, "augment_images": 0})
    with pytest.raises(ValueError, match="forbids training image augmentation"):
        adapter.inference_action(
            initial_noise=torch.zeros(2, 10, 32),
            action_mask=torch.ones(2, 10, 32, dtype=torch.bool),
            observation=observation,
            augment_images=True,
        )


def test_full_checkpoint_load_is_strict_and_target_attaches_after_load(tmp_path, monkeypatch):
    _install_fake_openpi(monkeypatch)
    checkpoint = tmp_path / "converted"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    (checkpoint / "config.json").write_text(
        '{"action_dim":32,"action_horizon":10,"precision":"float32","discrete_state_input":false}'
    )
    observed = {}

    def load_model(model, path, *, strict, device):
        observed.update(
            path=path,
            strict=strict,
            device=device,
            target_present=hasattr(model, "target_time_mlp"),
        )
        return [], []

    safetensors = ModuleType("safetensors")
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.load_model = load_model
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    adapter = PI05DistillationAdapter.from_checkpoint(
        checkpoint, DEFINITION, _recipe(), device="cpu"
    )
    assert observed == {
        "path": str(checkpoint / "model.safetensors"),
        "strict": True,
        "device": "cpu",
        "target_present": False,
    }
    assert hasattr(adapter.model, "target_time_mlp")
