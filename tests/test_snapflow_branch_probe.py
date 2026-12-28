from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "tools/scripts/probe_snapflow_branch_losses.py"
SPEC = spec_from_file_location("probe_snapflow_branch_losses", SCRIPT)
PROBE = module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def test_summarize_uses_sample_weighted_branch_means():
    result = PROBE.summarize(
        [
            {
                "fm_loss": 2.0,
                "shortcut_loss": 4.0,
                "fm_samples": 1,
                "shortcut_samples": 1,
            },
            {
                "fm_loss": 8.0,
                "shortcut_loss": 2.0,
                "fm_samples": 3,
                "shortcut_samples": 3,
            },
        ]
    )
    assert result["fm_loss_mean"] == pytest.approx(6.5)
    assert result["shortcut_loss_mean"] == pytest.approx(2.5)
    assert result["equal_unweighted_loss_contribution_shortcut_weight"] == pytest.approx(2.6)


def test_summarize_rejects_missing_branch_coverage():
    with pytest.raises(ValueError, match="both FM and shortcut"):
        PROBE.summarize(
            [{"fm_loss": 1.0, "shortcut_loss": 1.0, "fm_samples": 1, "shortcut_samples": 0}]
        )
