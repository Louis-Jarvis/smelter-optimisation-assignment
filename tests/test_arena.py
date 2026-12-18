import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("plot", [False, True])
def test_arena_runs_headlessly_with_shared_budget(tmp_path, plot):
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["MPLBACKEND"] = "Agg"
    args = [sys.executable, "-m", "scripts.arena", "--budget", "4"]
    if plot:
        args.extend(["--plot", str(tmp_path / "comparison.png")])

    result = subprocess.run(
        args, capture_output=True, text=True, check=True, env=env,
        cwd=Path(__file__).resolve().parents[1], timeout=60,
    )

    assert [line for line in result.stdout.splitlines() if not line.startswith(" ")] == [
        "Next ascent", "Steepest ascent", "Next ascent with random restarts",
    ]
    assert result.stdout.count("Starting value: $") == 3
    assert result.stdout.count("Best value found: $") == 3
    assert result.stdout.count("Candidate evaluations: 4") == 3
    assert result.stdout.count("Stopping reason: budget_exhausted") == 3
    assert result.stdout.count("Elapsed time:") == 3
    starting_values = [line for line in result.stdout.splitlines() if line.lstrip().startswith("Starting value:")]
    assert len(set(starting_values)) == 1
    if plot:
        assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("budget", [-1, 0])
def test_arena_budget_lower_bound(budget):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.arena", "--budget", str(budget)],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1], timeout=60,
    )

    if budget < 0:
        assert result.returncode == 2
        assert "--budget must be non-negative" in result.stderr
    else:
        assert result.returncode == 0
        assert result.stdout.count("Candidate evaluations: 0") == 3


def test_arena_spread_score_and_feasibility_are_distinguished():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.arena", "--budget", "0", "--max-spread", "1"],
        capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1], timeout=60,
    )
    assert result.stdout.count("Starting penalized score: $-20250.59") == 3
    assert result.stdout.count("Best penalized score found: $-20250.59") == 3
    assert result.stdout.count("Raw total value: $736.25") == 3
    assert result.stdout.count("Spread feasible (limit 1): No") == 3


def test_headless_demo_spread():
    result = subprocess.run(
        [sys.executable, "main.py", "--max-spread", "1"],
        capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1], timeout=60,
    )
    assert "Best penalized score found: $-20250.59" in result.stdout
    assert "Raw total value: $736.25" in result.stdout
    assert "Spread feasible (limit 1): No" in result.stdout


@pytest.mark.parametrize("command", [["main.py"], ["-m", "scripts.arena"]])
def test_cli_rejects_negative_spread_limit(command):
    result = subprocess.run(
        [sys.executable, *command, "--max-spread", "-1"],
        capture_output=True, text=True,
        cwd=Path(__file__).resolve().parents[1], timeout=60,
    )
    assert result.returncode == 2
    assert "--max-spread must be non-negative" in result.stderr
