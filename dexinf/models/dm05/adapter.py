"""Registered DM05 sources, recipes and offline operations."""

from dexinf.models.registry import Capability, ModelAdapter, Recipe

_MODELS = ("dm05-libero", "dm05-robotwin2")
_PLANS = ("bf16_mixed", "thor_fp8")
ADAPTER = ModelAdapter(
    family="dm05",
    definitions_package="dexinf.models.dm05",
    raw_markers=("model.safetensors",),
    source_formats=("registered-safetensors", "model_package"),
    handlers={
        "build_selection": "dexinf.models.dm05.adapter:build_selection",
        "register_build_arguments": "dexinf.models.dm05.adapter:register_build_arguments",
        "training_selection": "dexinf.models.dm05.training:selection",
        "validate_training_recipe": "dexinf.models.dm05.training:validate_recipe",
        "distill": "dexinf.models.dm05.training:run",
        "prepare_data": "dexinf.models.dm05.training:prepare",
        "resolve": "dexinf.models.dm05.source:resolve",
        "write_package": "dexinf.models.dm05.source:write_package",
        "effective": "dexinf.models.dm05.source:_effective",
        "validate_definition": "dexinf.models.dm05.source:_validate_definition",
        "build": "dexinf.models.dm05.build:build_request",
        "finalize_build": "dexinf.models.dm05.build:finalize_build",
        "cli_options": "dexinf.models.dm05.build:cli_options",
        "assemble_bundle": "dexinf.models.dm05.bundle:assemble_candidate_bundle",
        "validate_bundle": "dexinf.models.dm05.manifest:validate_bundle",
    },
    recipes=tuple(
        Recipe(f"dm05/{plan}", plan, "DM05 OpenDM component precision plan") for plan in _PLANS
    ),
    recipe_resources={
        f"{model}/{recipe}": f"dexinf.models.dm05:recipes/{model}--{recipe}.json"
        for model in _MODELS
        for recipe in ("snapflow", "selection-confirmation")
    },
    capabilities=tuple(
        Capability(
            operation,
            f"dm05/{plan}",
            (target,),
            _MODELS,
            artifact_kind="execution_bundle"
            if target in {"nvidia/rtx4090d", "nvidia/thor"}
            else "build_components",
            runtime_kind="native" if target in {"nvidia/rtx4090d", "nvidia/thor"} else None,
            sampling_modes=("legacy_euler", "snapflow1"),
        )
        for operation in ("build", "optimize")
        for plan in _PLANS
        for target in ("nvidia/rtx4090d", "nvidia/rtx4090", "nvidia/thor")
        if plan != "thor_fp8" or target == "nvidia/thor"
    )
    + tuple(
        Capability(
            "inspect-bundle",
            f"dm05/{plan}",
            (target,),
            _MODELS,
            artifact_kind="execution_bundle",
            runtime_kind="native",
        )
        for plan in _PLANS
        for target in ("nvidia/rtx4090d", "nvidia/thor")
        if plan != "thor_fp8" or target == "nvidia/thor"
    )
    + (
        Capability("distill", model_ids=_MODELS, variants=("base",)),
        Capability("prepare-data", model_ids=_MODELS),
    ),
    build_options=(
        "vision_engine",
        "opendm_source",
        "runtime_source",
        "native_builder",
        "workspace_gb",
        "thor_quantized_weights",
    ),
)


def register_build_arguments(command):
    command.add_argument("--vision-engine")
    command.add_argument(
        "--thor-quantized-weights", help="thor_fp8: exported quantized pack with its .json sidecar"
    )
    command.add_argument("--opendm-source")


def build_selection(request):
    definition = request.source.definition
    mode = definition.get("sampling", {}).get("method")
    return {
        "model_id": getattr(request.source, "model_id", definition.get("model_id")),
        "variant": "snapflow1" if mode == "snapflow1" else "base",
        "sampling_mode": mode,
    }
