import os
import subprocess
import sys
from pathlib import Path


def test_benchmark_creates_report_and_plot(tmp_path):
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", GITHUB_SHA="abc123", RUNNER_OS="TestOS", RUNNER_ARCH="X64")
    output = tmp_path / "2026-12-17-09-30-00"
    subprocess.run(
        [sys.executable, "-m", "scripts.benchmark_report", "--output", str(output), "--budget", "4"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    report = (output / "README.md").read_text()
    assert (output / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "abc123" in report
    assert "TestOS" in report
    assert "4 candidate evaluations" in report
    assert "seed 0" in report
    assert "comparison.png" in report
    for name in ("Next ascent", "Steepest ascent", "Sweep next ascent", "Next ascent with random restarts"):
        assert name in report
    assert report.count("budget_exhausted") == 4
    assert "736.25" in report


def test_existing_report_is_not_overwritten(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "README.md").write_text("keep")
    result = subprocess.run(
        [sys.executable, "-m", "scripts.benchmark_report", "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert (output / "README.md").read_text() == "keep"
