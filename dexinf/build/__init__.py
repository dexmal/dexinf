"""Model-dispatched offline construction; importing this module needs no Torch."""

from .contracts import BuildContext, BuildError, BuildRequest, BuildResult
from dexinf.targets import target_contract
from dexinf.models.registry import get_adapter

# Historical aliases. Supported recipes are queried on each model adapter.
PLANS = ("bf16_mixed", "thor_fp8")


def dispatch_build(request, context):
    from .options import validate_options

    adapter = get_adapter(request.family)
    source_family = getattr(request.source, "definition", {}).get("family")
    if source_family is not None and source_family != request.family:
        raise ValueError("Build request family differs from its resolved source")
    validate_options(adapter, {**request.options, "build_device": context.device})
    unknown = set(request.options) - set(adapter.build_options)
    if unknown:
        raise ValueError(f"Unknown {request.family} build options: {sorted(unknown)}")
    recipe = adapter.recipe(request.recipe)
    selection = adapter.call("build_selection", request)
    if not isinstance(selection, dict) or set(selection) - {"model_id", "variant", "sampling_mode"}:
        raise BuildError("Model adapter returned an invalid build selection")
    capability = adapter.require(
        request.operation, recipe=recipe.id, target=request.target["name"], **selection
    )
    result = adapter.call("build", request, context)
    metadata = dict(
        family=adapter.family,
        recipe_id=recipe.id,
        artifact_kind=capability.artifact_kind,
        runtime_kind=capability.runtime_kind,
    )
    if isinstance(result, BuildResult):
        for key, value in metadata.items():
            if getattr(result, key) is None:
                setattr(result, key, value)
    elif isinstance(result, dict):
        for key, value in metadata.items():
            result.setdefault(key, value)
    else:
        raise BuildError("Build adapter must return a build receipt")
    return result


def build_target(adapter, target):
    if target is None:
        target = adapter.default_target
        if target is None:
            raise ValueError("--target is required")
    return target_contract(target)


def build_model(
    source,
    *,
    plan,
    target=None,
    out,
    python_executable=None,
    dry_run=False,
    build_device=None,
    operation="build",
    **options,
):
    adapter = get_adapter(source.definition["family"])
    request = BuildRequest(
        source,
        adapter.family,
        operation,
        plan,
        build_target(adapter, target),
        out,
        {key: value for key, value in options.items() if value is not None},
    )
    return dispatch_build(request, BuildContext(python_executable, build_device, dry_run))


__all__ = [
    "BuildContext",
    "BuildRequest",
    "BuildError",
    "BuildResult",
    "PLANS",
    "build_model",
    "target_contract",
    "dispatch_build",
]
