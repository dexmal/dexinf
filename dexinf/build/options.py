"""Validate ownership before family defaults or expensive source loading."""

from dexinf.models.registry import adapters


def validate_options(adapter, values):
    owned = {key for item in adapters() for key in item.build_options}
    foreign = sorted(
        key
        for key, value in values.items()
        if value is not None and key in owned and key not in adapter.build_options
    )
    if foreign:
        raise ValueError(f"{adapter.family} incompatible options: {', '.join(foreign)}")
    if values.get("build_device") is not None and not adapter.accepts_build_device:
        raise ValueError(f"{adapter.family} does not implement explicit build device selection")


def family_defaults(adapter, values):
    return {
        **adapter.option_defaults,
        **{key: value for key, value in values.items() if value is not None},
    }
