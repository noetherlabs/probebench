import json
import runpy
from pathlib import Path

import pytest

example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compare_probes.py"))


def test_phase_diversity_cost_and_residual():
    rows = json.loads(example["SUMMARY"].read_text())
    table = [line.split() for line in example["compare"](rows)]
    assert len(table) == 16
    assert ["positive_defocus", "phase_diversity", "0.285", "0.000"] in table
    assert ["negative_defocus", "phase_diversity", "0.427", "80.000"] in table


def test_reject_duplicate_or_changed_budget():
    rows = json.loads(example["SUMMARY"].read_text())
    with pytest.raises(ValueError, match="one episode"):
        list(example["compare"](rows[:-1] + rows[:1]))
    rows[0]["expected_photons_used"] += 1
    with pytest.raises(ValueError, match="budget"):
        list(example["compare"](rows))
