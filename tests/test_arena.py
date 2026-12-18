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
        args,
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        timeout=60,
    )

    assert [line for line in result.stdout.splitlines() if not line.startswith(" ")] == [
        "Next ascent",
        "Steepest ascent",
        "Sweep next ascent",
        "Next ascent with random restarts",
    ]
    assert result.stdout.count("Starting search score: ") == 4
    assert result.stdout.count("Best search score: ") == 4
    assert result.stdout.count("Candidate evaluations: 4") == 4
    assert result.stdout.count("Stopping reason: budget_exhausted") == 4
    assert result.stdout.count("Elapsed time:") == 4
    starting_values = [
        line for line in result.stdout.splitlines() if line.lstrip().startswith("Starting search score:")
    ]
    assert len(set(starting_values)) == 1
    if plot:
        assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("budget", [-1, 0])
def test_arena_budget_lower_bound(budget):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.arena", "--budget", str(budget)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=60,
    )

    if budget < 0:
        assert result.returncode == 2
        assert "--budget must be non-negative" in result.stderr
    else:
        assert result.returncode == 0
        assert result.stdout.count("Candidate evaluations: 0") == 4


def test_arena_log_level_suppresses_info():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.arena", "--budget", "0", "--log-level", "WARNING"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=60,
    )
    assert result.returncode == 0
    assert result.stdout == ""


def test_arena_compares_objectives():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.arena", "--budget", "4", "--compare-objectives"],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=60,
    )
    assert "Original objective" in result.stdout
    assert "Squared-progress objective" in result.stdout
    assert result.stdout.count("Monetary value: $") == 2
    assert result.stdout.count("Candidate evaluations: 4") == 2
    assert result.stdout.count("Starting search score: ") == 2
    assert result.stdout.count("Best search score: ") == 2
    assert "Starting search score: $" not in result.stdout
    assert "Best search score: $" not in result.stdout
