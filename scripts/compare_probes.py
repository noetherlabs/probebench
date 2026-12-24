"""Compare the cost of probing with the error left after correction."""

import json
from pathlib import Path

SUMMARY = Path(__file__).resolve().parents[1] / "results/development-20261014/summary.json"


def compare(rows):
    pairs = {(r["fixture"], r["method"]) for r in rows}
    fixtures = {"positive_defocus", "negative_defocus", "mixed_a", "mixed_b"}
    methods = {"no_action", "random_probe", "coordinate_search", "phase_diversity"}
    if len(rows) != len(pairs) or pairs != {(f, m) for f in fixtures for m in methods}:
        raise ValueError("Expected one episode per fixture and policy")
    if any(r["exposures"] != 3 or r["expected_photons_used"] != 600_000 for r in rows):
        raise ValueError("Unequal measurement budget")
    for r in rows:
        yield (f"{r['fixture']:<18} {r['method']:<18} "
               f"{r['residual_wfe_nm']:>8.3f} {r['peak_probe_wfe_increase_nm']:>11.3f}")


if __name__ == "__main__":
    print("Fixture            Policy             Final nm   Peak +nm")
    print(*compare(json.loads(SUMMARY.read_text())), sep="\n")
