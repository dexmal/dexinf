"""CPU mathematical and autograd coverage of the extracted SnapFlow method."""

# ruff: noqa: E402

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from dexinf.distill.config import (
    SnapFlowRecipe,
    branches_for_window,
    shortcut_weight_for_step,
)
from dexinf.distill.method import DistillationModule, SnapFlowMethod, sample_time


class AffineAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.25))
        self.target = nn.Parameter(torch.tensor(0.1))
        self.calls = []

    def prepare_condition(self, batch):
        return torch.arange(len(batch["action"]), device=batch["action"].device)

    def select_condition(self, condition, indices):
        return condition.index_select(0, indices)

    def velocity(self, x, current, target, condition, mask):
        self.calls.append(
            (
                x.detach().clone(),
                current.clone(),
                target.clone(),
                torch.is_grad_enabled(),
                condition.clone(),
            )
        )
        return self.scale * x + current[:, None, None] + self.target * target[:, None, None]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mixed_two_half_steps_and_sample_weighted_loss(dtype):
    adapter = AffineAdapter()
    action = torch.tensor([[[1.0, 2.0, 100.0]], [[3.0, 4.0, -100.0]]], dtype=dtype)
    noise = torch.tensor([[[0.5, -0.5, 40.0]], [[1.0, -1.0, -40.0]]], dtype=dtype)
    mask = torch.tensor([[[1, 1, 0]], [[1, 1, 0]]], dtype=torch.bool)
    quantile = torch.tensor([0.25, 0.75], dtype=torch.float32)
    recipe = SnapFlowRecipe(batch_size=2)
    result = DistillationModule(adapter, recipe)(
        {"action": action, "action_mask": mask}, noise=noise, time_u=quantile
    )
    assert [call[3] for call in adapter.calls] == [False, False, True]
    for x, _, _, _, _ in adapter.calls:
        assert torch.equal(x[..., 2], torch.zeros_like(x[..., 2]))
    first, half, student = adapter.calls
    torch.testing.assert_close(first[1], torch.ones_like(first[1]))
    torch.testing.assert_close(first[2], first[1])
    torch.testing.assert_close(half[1], torch.full_like(half[1], 0.5))
    torch.testing.assert_close(half[2], half[1])
    assert student[2][1] == 0
    expected_time = sample_time(quantile.to(dtype))
    assert student[1][0] == expected_time[0]
    fm_target = (noise[0] - action[0]) * mask[0]
    v1 = (0.25 * first[0] + 1.0 + 0.1).clamp(-20, 20) * mask[1:]
    expected_half = (first[0] - 0.5 * v1) * mask[1:]
    torch.testing.assert_close(half[0], expected_half)
    vhalf = (0.25 * half[0] + 0.5 + 0.1 * 0.5).clamp(-20, 20) * mask[1:]
    shortcut_target = (0.5 * (v1 + vhalf))[0].to(dtype)
    prediction = (
        0.25 * student[0] + student[1][:, None, None] + 0.1 * student[2][:, None, None]
    ).clamp(-20, 20)
    fm = ((prediction[0, :, :2].float() - fm_target[:, :2].float()) ** 2).mean()
    sc = ((prediction[1, :, :2].float() - shortcut_target[:, :2].float()) ** 2).mean()
    torch.testing.assert_close(result.loss, (fm + 0.1 * sc) / 2)
    assert (
        result.fm_samples,
        result.shortcut_samples,
        result.suffix_invocations,
        result.suffix_sample_equivalent,
    ) == (1, 1, 3, 4)
    result.loss.backward()
    assert adapter.scale.grad is not None and torch.isfinite(adapter.scale.grad)
    assert adapter.target.grad is not None and torch.isfinite(adapter.target.grad)


def test_shortcut_teacher_is_stop_gradient():
    adapter = AffineAdapter()
    action = torch.zeros(1, 2, 2)
    noise = torch.ones_like(action)
    output = SnapFlowMethod(SnapFlowRecipe(batch_size=1, fm_fraction=0.0)).compute_loss(
        adapter,
        {"action": action, "action_mask": torch.ones_like(action, dtype=torch.bool)},
        noise=noise,
        time_u=torch.zeros(1),
    )
    output.loss.backward()
    # Student target_time=0; the target-time parameter only influenced the
    # no-grad teacher, and must have exactly zero gradient here.
    assert adapter.target.grad.item() == 0.0
    assert adapter.scale.grad.abs().item() > 0


def test_mask_clip_and_one_step_update():
    adapter = AffineAdapter()
    with torch.no_grad():
        adapter.scale.fill_(100)
    method = SnapFlowMethod(SnapFlowRecipe(batch_size=1, fm_fraction=1.0, velocity_clip=2.0))
    noise = torch.tensor([[[1.0, 50.0]]])
    mask = torch.tensor([[[True, False]]])
    result = method.sample(adapter, torch.tensor([0]), noise, mask)
    torch.testing.assert_close(result, torch.tensor([[[-1.0, 0.0]]]))
    with pytest.raises(ValueError, match="valid action"):
        method.sample(adapter, torch.tensor([0]), noise, torch.zeros_like(mask))


def test_actual_short_optimizer_windows_do_not_shift_schedule():
    mixed = SnapFlowRecipe(batch_size=2, gradient_accumulation_steps=3)
    assert branches_for_window(mixed, 2) == ["mixed", "mixed"]
    homogeneous = SnapFlowRecipe(
        batch_size=1, gradient_accumulation_steps=4, branch_mode="homogeneous"
    )
    assert branches_for_window(homogeneous, 4) == [
        "flow_matching",
        "shortcut",
        "flow_matching",
        "shortcut",
    ]
    assert branches_for_window(homogeneous, 2) == ["flow_matching", "shortcut"]
    with pytest.raises(ValueError, match="fraction exactly"):
        branches_for_window(homogeneous, 1)


def test_invalid_fraction_and_noise_rejected():
    with pytest.raises(ValueError, match="fraction exactly"):
        SnapFlowRecipe(batch_size=1)
    adapter = AffineAdapter()
    method = SnapFlowMethod(SnapFlowRecipe(batch_size=2))
    action = torch.ones(2, 1, 2)
    with pytest.raises(ValueError, match="noise must exactly"):
        method.compute_loss(
            adapter,
            {"action": action, "action_mask": torch.ones_like(action)},
            noise=torch.ones(1),
        )
    with pytest.raises(ValueError, match="quantiles"):
        sample_time(torch.tensor([float("nan")]))


def test_fp32_action_keeps_all_diffusion_state_math_fp32():
    adapter = AffineAdapter()
    action = torch.tensor([[[1.001, 2.003]], [[3.007, 4.009]]], dtype=torch.float32)
    noise = torch.tensor([[[0.101, -0.203]], [[0.307, -0.409]]], dtype=torch.float32)
    output = SnapFlowMethod(SnapFlowRecipe(batch_size=2)).compute_loss(
        adapter,
        {"action": action, "action_mask": torch.ones_like(action, dtype=torch.bool)},
        noise=noise,
        time_u=torch.tensor([0.123, 0.789], dtype=torch.float32),
    )
    assert output.loss.dtype == torch.float32
    assert len(adapter.calls) == 3
    for x, current, target, _, _ in adapter.calls:
        assert x.dtype == current.dtype == target.dtype == torch.float32


def test_linear_shortcut_weight_schedule_boundaries_and_validation():
    recipe = SnapFlowRecipe(
        batch_size=2,
        steps=10000,
        shortcut_weight=10.0,
        shortcut_weight_schedule="linear",
        shortcut_weight_start=0.1,
        shortcut_weight_start_step=1000,
        shortcut_weight_end_step=5000,
    )
    assert shortcut_weight_for_step(recipe, 0) == pytest.approx(0.1)
    assert shortcut_weight_for_step(recipe, 1000) == pytest.approx(0.1)
    assert shortcut_weight_for_step(recipe, 3000) == pytest.approx(5.05)
    assert shortcut_weight_for_step(recipe, 5000) == pytest.approx(10.0)
    assert shortcut_weight_for_step(recipe, 9999) == pytest.approx(10.0)
    with pytest.raises(ValueError, match="boundaries"):
        SnapFlowRecipe(batch_size=2, shortcut_weight_start=0.1)
    with pytest.raises(ValueError, match="start < end"):
        SnapFlowRecipe(
            batch_size=2,
            shortcut_weight_schedule="linear",
            shortcut_weight_start=0.1,
            shortcut_weight_start_step=1000,
            shortcut_weight_end_step=1000,
        )


def test_forward_accepts_scheduled_shortcut_weight_without_mutating_recipe():
    adapter = AffineAdapter()
    recipe = SnapFlowRecipe(batch_size=2)
    action = torch.zeros(2, 1, 1)
    mask = torch.ones_like(action, dtype=torch.bool)
    kwargs = {"noise": torch.ones_like(action), "time_u": torch.zeros(2)}
    baseline = DistillationModule(adapter, recipe)(
        {"action": action, "action_mask": mask}, **kwargs
    )
    scheduled = DistillationModule(AffineAdapter(), recipe)(
        {"action": action, "action_mask": mask}, shortcut_weight=10.0, **kwargs
    )
    torch.testing.assert_close(scheduled.shortcut_loss, baseline.shortcut_loss)
    expected = (scheduled.fm_loss + 10.0 * scheduled.shortcut_loss) / 2
    torch.testing.assert_close(scheduled.loss, expected)
    assert recipe.shortcut_weight == 0.1
