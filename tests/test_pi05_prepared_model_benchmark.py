from types import SimpleNamespace

import numpy as np
import pytest

from tools.diagnostics import pi05_prepared_model_benchmark as probe


def fixture_backend(clock):
    def synchronize(device):
        assert device == "cuda:0"
        clock[0] += 1.0  # Input readiness waiting must be outside Model time.

    def output(value):
        clock[0] += 2.0  # Output transform must also be outside Model time.
        return value[:, :7]

    frontend = SimpleNamespace(input=lambda _: None, model_inputs=lambda _: None, output=output)
    return SimpleNamespace(
        frontend=frontend,
        device="cuda:0",
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=synchronize)),
    )


def test_model_interval_excludes_readiness_and_output_transform(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(probe.time, "perf_counter", lambda: clock[0])
    backend = fixture_backend(clock)
    original = vars(backend.frontend).copy()
    transformed, inputs = {}, (object(),)
    normalized = np.zeros((10, 32), np.float32)
    with probe.prepared_interval(backend, transformed, inputs) as state:
        assert backend.frontend.input({}) is transformed
        assert backend.frontend.model_inputs(transformed, device="cuda:0") is inputs
        clock[0] += 0.125
        assert backend.frontend.output(normalized).shape == (10, 7)
        assert state["model_ms"] == pytest.approx(125)
        normalized[0, 0] = 1
        assert state["normalized"][0, 0] == 0
    assert vars(backend.frontend) == original


def test_model_interval_rejects_missing_start_and_restores_after_failure():
    backend = fixture_backend([0.0])
    original = vars(backend.frontend).copy()
    with pytest.raises(ValueError, match="missing or duplicated"):
        with probe.prepared_interval(backend, {}, ()):
            backend.frontend.output(np.zeros((10, 32), np.float32))
    assert vars(backend.frontend) == original
