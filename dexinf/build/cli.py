"""Thin CLI request translation shared by all built-in model adapters."""

from pathlib import Path
from dexinf.models import identify_adapter
from dexinf.models.registry import adapters, get_adapter
from . import build_target, dispatch_build
from .contracts import BuildContext, BuildRequest
from .options import validate_options


def run_build_command(args, *, resolver):
    values = vars(args)
    explicit = [
        item
        for item in adapters()
        if item.build_source_option and values.get(item.build_source_option) is not None
    ]
    if len(explicit) > 1:
        raise ValueError("Conflicting model-specific build source options")
    hint = explicit[0] if explicit else identify_adapter(args.model)
    if hint is not None:
        validate_options(hint, values)
        recipe = hint.recipe(args.plan)
        hint.require(args.command, recipe=recipe.id, target=build_target(hint, args.target)["name"])
    source = (
        Path(args.model).expanduser().absolute()
        if explicit
        else resolver(args.model, revision=args.revision)
    )
    adapter = hint if explicit else get_adapter(source.definition["family"])
    validate_options(adapter, values)
    options = {key: values[key] for key in adapter.build_options if values.get(key) is not None}
    if "cli_options" in adapter.handlers:
        options.update(adapter.call("cli_options", args))
    alias_device = options.get(adapter.device_option) if adapter.device_option else None
    if (
        args.build_device is not None
        and alias_device is not None
        and args.build_device != alias_device
    ):
        raise ValueError(
            f"Conflicting --build-device and --{adapter.device_option.replace('_', '-')}"
        )
    context = BuildContext(args.build_python, args.build_device or alias_device, args.dry_run)
    request = BuildRequest(
        source,
        adapter.family,
        args.command,
        args.plan,
        build_target(adapter, args.target),
        args.out,
        options,
    )
    result = dispatch_build(request, context)
    if "finalize_build" in adapter.handlers:
        result = adapter.call("finalize_build", request, context, result)
    status = result.get("status") if isinstance(result, dict) else result.status
    return result, 0 if args.dry_run or status in {"candidate", "built"} else 2
