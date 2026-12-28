from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_public_client_is_lazy_and_cached() -> None:
    script = r"""
import sys

import dexinf

assert dexinf.__all__ == ["Client", "InferenceResult", "__version__"]
assert "dexinf.client" not in sys.modules
assert not any(name == "PIL" or name.startswith("PIL.") for name in sys.modules)

import dexinf.artifacts

assert "dexinf.client" not in sys.modules
assert not any(name == "PIL" or name.startswith("PIL.") for name in sys.modules)

try:
    dexinf.not_a_public_attribute
except AttributeError as error:
    assert "not_a_public_attribute" in str(error)
else:
    raise AssertionError("unknown public attribute did not raise AttributeError")

from dexinf import Client, InferenceResult

assert Client.__module__ == "dexinf.client"
assert InferenceResult.__module__ == "dexinf.client"
assert dexinf.Client is Client
assert dexinf.InferenceResult is InferenceResult
assert "dexinf.client" in sys.modules
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        check=True,
    )
