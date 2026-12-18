import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_spread_experiment_returns_all_three_verified_partitions_headlessly():
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.spread_experiment", "--budget", "4", "--max-restarts", "1", "--seed", "5"],
        env=env, capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1], timeout=60,
    )
    report = json.loads(result.stdout)
    assert report["seeds"] == [5]
    assert report["budget"] == 4
    assert report["max_restarts"] == 1
    assert report["penalty_coefficient"] == pytest.approx(1234.52)
    assert [case["max_spread"] for case in report["cases"]] == [6, 8, 11]

    for case in report["cases"]:
        best = case["best"]
        groups = [c["pots"] for c in best["crucibles"]]
        assert len(groups) == 17
        assert all(len(group) == 3 for group in groups)
        assert sorted(pot for group in groups for pot in group) == list(range(1, 52))
        assert best["feasible"]
        assert best["maximum_observed_spread"] == max(max(group) - min(group) for group in groups)
        assert best["maximum_observed_spread"] <= case["max_spread"]
        assert best["penalty"] == 0
        assert best["penalized_score"] == pytest.approx(best["raw_value"])
        for group, crucible in zip(groups, best["crucibles"]):
            assert crucible["spread"] == max(group) - min(group)
            assert crucible["penalty"] == 0
        assert best["raw_value"] == pytest.approx(sum(c["raw_value"] for c in best["crucibles"]))
        assert best["raw_value"] >= case["baseline_raw_value"]
        assert case["runs"][0]["evaluation_count"] == 4
        assert case["runs"][0]["seed"] == 5
