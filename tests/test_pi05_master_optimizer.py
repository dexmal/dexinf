import torch

from dexinf.distill.config import SnapFlowRecipe
from dexinf.distill.pi05_optimizer import PI05MasterAdamW


def test_mixed_master_preserves_working_dtype_and_accumulates_small_updates():
    model = torch.nn.Module()
    model.register_parameter("bf16", torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)))
    model.register_parameter("fp32", torch.nn.Parameter(torch.ones(2)))
    model.register_parameter("frozen", torch.nn.Parameter(torch.ones(2), requires_grad=False))
    recipe = SnapFlowRecipe(learning_rate=1e-4, weight_decay=0)
    optim = PI05MasterAdamW(model, recipe)
    # Individual 1e-4 updates disappear if each step starts from the rounded
    # BF16 value. Persistent masters must accumulate them across updates.
    for _ in range(30):
        optim.zero_grad()
        model.bf16.grad = torch.ones_like(model.bf16)
        model.fp32.grad = torch.ones_like(model.fp32)
        optim.step(10)
    assert model.bf16.dtype == torch.bfloat16 and model.fp32.dtype == torch.float32
    torch.testing.assert_close(model.bf16.float(), model.fp32, atol=0.002, rtol=0)
    assert torch.all(model.bf16 < 1) and torch.all(model.fp32 < 1)
    assert torch.equal(model.frozen, torch.ones(2))
    assert all(state["exp_avg"].dtype == torch.float32 for state in optim.inner.state.values())
    assert optim.summary()["fp32_direct_numel"] == optim.summary()["bf16_master_numel"] == 2


def test_absent_gradient_is_not_reused_from_prior_step():
    model = torch.nn.Linear(2, 1, bias=False).to(torch.bfloat16)
    optim = PI05MasterAdamW(model, SnapFlowRecipe(weight_decay=0))
    model.weight.grad = torch.ones_like(model.weight)
    optim.step(1)
    master = optim.entries[0][2]
    saved = master.detach().clone()
    optim.zero_grad()
    optim.step(1)
    torch.testing.assert_close(master, saved, rtol=0, atol=0)
