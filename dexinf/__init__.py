"""Offline model tools and a lightweight client for the native runtime."""

__version__ = "0.1.0"
__all__ = ["Client", "InferenceResult", "__version__"]


def __getattr__(name: str):
    if name in {"Client", "InferenceResult"}:
        from .client import Client, InferenceResult

        globals().update(Client=Client, InferenceResult=InferenceResult)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
