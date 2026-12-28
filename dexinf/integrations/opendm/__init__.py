"""Offline adapters to pinned OpenDM; no quantization algorithm is vendored."""

from .source import OPENDM_REVISION, resolve_source

__all__ = ["OPENDM_REVISION", "resolve_source"]
