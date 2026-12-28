"""Finite built-in adapters; no entry-point scanning or third-party code discovery.

A new family supplies a descriptor and its own source/build/artifact contracts.
Hardware registration alone never adds an operation to this registry.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from importlib import import_module
from dexinf.artifacts import ArtifactError


@dataclass(frozen=True)
class Recipe:
    id: str
    alias: str
    description: str


@dataclass(frozen=True)
class Capability:
    operation: str
    recipe: str | None = None
    targets: tuple[str, ...] = ()
    model_ids: tuple[str, ...] = ()
    variants: tuple[str, ...] = ("base", "snapflow1")
    artifact_kind: str | None = None
    runtime_kind: str | None = None
    sampling_modes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelAdapter:
    family: str
    handlers: dict[str, str]
    definitions_package: str | None = None
    raw_markers: tuple[str, ...] = ()
    exclusive_markers: tuple[str, ...] = ()
    recipe_resources: dict[str, str] = field(default_factory=dict)
    recipes: tuple[Recipe, ...] = ()
    capabilities: tuple[Capability, ...] = ()
    option_defaults: dict = field(default_factory=dict)
    # Options consumed by this build adapter, including shared-looking options.
    build_options: tuple[str, ...] = ()
    accepts_build_device: bool = False
    device_option: str | None = None
    source_formats: tuple[str, ...] = ()
    build_source_option: str | None = None
    raw_model_types: tuple[str, ...] = ()
    default_target: str | None = None

    def call(self, operation, *args, **kwargs):
        path = self.handlers.get(operation)
        if path is None:
            raise ArtifactError(f"{self.family} does not implement {operation}")
        module, name = path.split(":")
        return getattr(import_module(module), name)(*args, **kwargs)

    def recipe(self, name):
        for recipe in self.recipes:
            if name in (recipe.id, recipe.alias):
                return recipe
        raise ArtifactError(f"Unknown {self.family} precision recipe: {name!r}")

    def require(
        self,
        operation,
        *,
        recipe=None,
        target=None,
        model_id=None,
        variant=None,
        sampling_mode=None,
    ):
        for capability in self.capabilities:
            if capability.operation != operation or capability.recipe != recipe:
                continue
            if capability.targets and target not in capability.targets:
                continue
            if (
                model_id is not None
                and capability.model_ids
                and model_id not in capability.model_ids
            ):
                continue
            if variant is not None and variant not in capability.variants:
                continue
            if (
                sampling_mode is not None
                and capability.sampling_modes
                and sampling_mode not in capability.sampling_modes
            ):
                continue
            return capability
        raise ArtifactError(
            f"{self.family} does not implement {operation} for model={model_id!r}, "
            f"recipe={recipe!r}, target={target!r}, variant={variant!r}, "
            f"sampling={sampling_mode!r}; inspect capabilities"
        )


BUILTINS = {
    "dm05": "dexinf.models.dm05.adapter",
    "dm1": "dexinf.models.dm1.adapter",
    "pi05": "dexinf.models.pi05.adapter",
}


def get_adapter(family: str) -> ModelAdapter:
    try:
        descriptor = BUILTINS[family]
    except (KeyError, TypeError):
        raise ArtifactError(f"Missing or unsupported model family: {family!r}") from None
    return descriptor if isinstance(descriptor, ModelAdapter) else import_module(descriptor).ADAPTER


def adapters():
    return tuple(get_adapter(family) for family in BUILTINS)


def capabilities(family=None):
    selected = (get_adapter(family),) if family else adapters()
    return [
        {
            "family": item.family,
            "source_formats": list(item.source_formats),
            "precision_recipes": [asdict(recipe) for recipe in item.recipes],
            "operations": [asdict(capability) for capability in item.capabilities],
            "build_device_selection": item.accepts_build_device,
            "validation": "Build capability does not attest parity, task quality or latency",
        }
        for item in selected
    ]
