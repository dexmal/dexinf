"""Versioned training recipe and exact optimizer-window branch planning."""

from dataclasses import asdict, dataclass, fields
from fractions import Fraction
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class SnapFlowRecipe:
    schema_version: int = 1
    method: str = "snapflow"
    teacher_policy: str = "online_self"
    fm_fraction: float = 0.5
    shortcut_weight: float = 0.1
    shortcut_weight_schedule: str = "constant"
    shortcut_weight_start: float | None = None
    shortcut_weight_start_step: int = 0
    shortcut_weight_end_step: int = 0
    time_sampler: str = "beta_1p5_1"
    velocity_clip: float = 20.0
    precision_policy: str = "bf16_mixed"
    diffusion_state_precision: str = "working"
    target_time_init_seed: int = 20260805
    steps: int = 30000
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    export_every: int = 1000
    seed: int = 42
    distributed: str = "none"
    branch_mode: str = "mixed"
    max_grad_norm: float = 1.0
    ae_gradient_checkpointing: bool = True
    warmup_steps: int = 0
    optim: str = "adamw"
    optimizer_parameter_policy: str = "direct"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_lr_scale: float = 1.0
    muon_moonlight_coefficient: float = 0.2
    scheduler: str = "constant"
    scheduler_steps: int | None = None
    min_lr_rate: float = 0.1
    tf32: bool | None = None
    weight_ema_decay: float | None = None
    weight_ema_start_step: int = 0

    def __post_init__(self):
        if self.schema_version != 1 or self.method != "snapflow":
            raise ValueError("Only SnapFlow recipe schema_version=1 is supported")
        if self.teacher_policy != "online_self":
            raise ValueError("This recipe uses online_self, not a frozen or EMA teacher")
        if self.time_sampler not in {"beta_1p5_1", "uniform"}:
            raise ValueError("Unknown time_sampler")
        if self.shortcut_weight_schedule not in {"constant", "linear"}:
            raise ValueError("shortcut_weight_schedule must be constant or linear")
        if self.precision_policy not in {"bf16_mixed", "fp32_mixed"}:
            raise ValueError("Unknown precision_policy")
        if self.diffusion_state_precision not in {"working", "fp32"}:
            raise ValueError("diffusion_state_precision must be working or fp32")
        if self.distributed not in {"none", "ddp", "fsdp1"}:
            raise ValueError("distributed must be none, ddp or fsdp1")
        if self.branch_mode not in {"mixed", "homogeneous"}:
            raise ValueError("branch_mode must be mixed or homogeneous")
        if self.optim not in {"adamw", "muon_adamw"}:
            raise ValueError("optim must be adamw or muon_adamw")
        if self.optimizer_parameter_policy not in {"direct", "fp32_master"}:
            raise ValueError("optimizer_parameter_policy must be direct or fp32_master")
        if self.optimizer_parameter_policy == "fp32_master":
            if self.precision_policy != "bf16_mixed":
                raise ValueError("fp32_master requires bf16_mixed working parameters")
            if self.distributed == "fsdp1":
                raise ValueError("fp32_master does not support FSDP1 parameter sharding")
        if self.scheduler not in {"constant", "cosine_with_min_lr"}:
            raise ValueError("scheduler must be constant or cosine_with_min_lr")
        if self.weight_ema_decay is None:
            if self.weight_ema_start_step != 0:
                raise ValueError("weight_ema_start_step requires weight_ema_decay")
        else:
            if (
                isinstance(self.weight_ema_decay, bool)
                or not math.isfinite(self.weight_ema_decay)
                or not 0 < self.weight_ema_decay < 1
            ):
                raise ValueError("weight_ema_decay must lie strictly between 0 and 1")
            if type(self.weight_ema_start_step) is not int or self.weight_ema_start_step < 0:
                raise ValueError("weight_ema_start_step must be a nonnegative integer")
            if self.distributed == "fsdp1":
                raise ValueError("weight EMA does not support FSDP1 parameter sharding")
            if self.weight_ema_start_step >= self.steps:
                raise ValueError("weight_ema_start_step must be smaller than steps")
        if self.scheduler_steps is not None and (
            type(self.scheduler_steps) is not int or self.scheduler_steps < self.steps
        ):
            raise ValueError("scheduler_steps must cover all executed steps")
        if type(self.muon_nesterov) is not bool or (
            self.tf32 is not None and type(self.tf32) is not bool
        ):
            raise ValueError("muon_nesterov and optional tf32 must be boolean")
        for name in (
            "steps",
            "batch_size",
            "gradient_accumulation_steps",
            "export_every",
            "muon_ns_steps",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "target_time_init_seed", "warmup_steps", "weight_ema_start_step"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("shortcut_weight_start_step", "shortcut_weight_end_step"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        # A bounded probe may execute only the first 100 steps of a 1000-step
        # warmup belonging to a 30000-step schedule.
        for name in (
            "shortcut_weight",
            "velocity_clip",
            "learning_rate",
            "max_grad_norm",
            "adam_epsilon",
            "muon_lr_scale",
            "muon_moonlight_coefficient",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("adam_beta1", "adam_beta2", "muon_momentum"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must lie in [0, 1)")
        if (
            isinstance(self.min_lr_rate, bool)
            or not math.isfinite(self.min_lr_rate)
            or not 0 <= self.min_lr_rate <= 1
        ):
            raise ValueError("min_lr_rate must lie in [0, 1]")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if not math.isfinite(self.fm_fraction) or not 0 <= self.fm_fraction <= 1:
            raise ValueError("fm_fraction must lie in [0, 1]")
        if self.shortcut_weight_schedule == "constant":
            if (
                self.shortcut_weight_start is not None
                or self.shortcut_weight_start_step
                or self.shortcut_weight_end_step
            ):
                raise ValueError("constant shortcut weight cannot set schedule boundaries")
        else:
            if (
                self.shortcut_weight_start is None
                or isinstance(self.shortcut_weight_start, bool)
                or not math.isfinite(self.shortcut_weight_start)
                or self.shortcut_weight_start <= 0
            ):
                raise ValueError("linear shortcut_weight_start must be positive and finite")
            if (
                not 0
                <= self.shortcut_weight_start_step
                < self.shortcut_weight_end_step
                <= self.steps
            ):
                raise ValueError(
                    "linear shortcut weight steps must satisfy 0 <= start < end <= steps"
                )
        count = self.batch_size if self.branch_mode == "mixed" else self.gradient_accumulation_steps
        exact_count(self.fm_fraction, count)

    def to_dict(self):
        return asdict(self)


def load_recipe(value):
    if isinstance(value, SnapFlowRecipe):
        return value
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, dict):
        raise ValueError("recipe must be a JSON object or JSON file")
    unknown = set(value) - {item.name for item in fields(SnapFlowRecipe)}
    if unknown:
        raise ValueError(f"Unknown recipe fields: {sorted(unknown)}")
    return SnapFlowRecipe(**value)


def exact_count(fraction, count):
    number = Fraction(str(fraction)) * count
    if number.denominator != 1:
        raise ValueError("The batch/window cannot represent the requested FM fraction exactly")
    return number.numerator


def branches_for_window(recipe, actual_microbatches):
    """Plan every actual window, including a short epoch tail, independently."""
    if actual_microbatches < 1:
        raise ValueError("An optimizer window cannot be empty")
    if recipe.branch_mode == "mixed":
        return ["mixed"] * actual_microbatches
    fm_count = exact_count(recipe.fm_fraction, actual_microbatches)
    shortcuts = actual_microbatches - fm_count
    return [
        "shortcut"
        if (i + 1) * shortcuts // actual_microbatches > i * shortcuts // actual_microbatches
        else "flow_matching"
        for i in range(actual_microbatches)
    ]


def shortcut_weight_for_step(recipe, step):
    """Return the scalar applied to shortcut samples for one optimizer update."""
    if type(step) is not int or not 0 <= step <= recipe.steps:
        raise ValueError("step must be an integer in [0, recipe.steps]")
    if recipe.shortcut_weight_schedule == "constant":
        return recipe.shortcut_weight
    if step <= recipe.shortcut_weight_start_step:
        return recipe.shortcut_weight_start
    if step >= recipe.shortcut_weight_end_step:
        return recipe.shortcut_weight
    progress = (step - recipe.shortcut_weight_start_step) / (
        recipe.shortcut_weight_end_step - recipe.shortcut_weight_start_step
    )
    return recipe.shortcut_weight_start + progress * (
        recipe.shortcut_weight - recipe.shortcut_weight_start
    )
