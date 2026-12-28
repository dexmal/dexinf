"""Weight EMA math and recipe validation."""

# ruff: noqa: E402

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.ema import WeightEMA


def test_weight_ema_delayed_start_update_and_export_overlay():
    model = nn.Linear(2, 1, bias=True).to(torch.bfloat16)
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.fill_(2)
    ema = WeightEMA(model, decay=0.5, start_step=2)
    assert ema.update(1) is False
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(4)
    assert ema.update(2) is True
    with torch.no_grad():
        model.weight.fill_(5)
        model.bias.fill_(8)
    assert ema.update(3) is True
    state = ema.overlay(model.state_dict())
    torch.testing.assert_close(state["weight"], torch.full_like(state["weight"], 4))
    torch.testing.assert_close(state["bias"], torch.full_like(state["bias"], 6))
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 5))
    assert ema.record()["updates"] == 1
    with pytest.raises(ValueError, match="consecutive"):
        ema.update(5)


def test_weight_ema_recipe_contract():
    recipe = SnapFlowRecipe(
        batch_size=2, steps=3000, weight_ema_decay=0.99, weight_ema_start_step=2000
    )
    assert recipe.weight_ema_decay == 0.99
    with pytest.raises(ValueError, match="requires"):
        SnapFlowRecipe(batch_size=2, weight_ema_start_step=1)
    with pytest.raises(ValueError, match="strictly"):
        SnapFlowRecipe(batch_size=2, weight_ema_decay=1.0)
    with pytest.raises(ValueError, match="smaller"):
        SnapFlowRecipe(batch_size=2, steps=10, weight_ema_decay=0.9, weight_ema_start_step=10)
