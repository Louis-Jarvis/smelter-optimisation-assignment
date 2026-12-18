"""Generate a reproducible solver comparison and Markdown report."""

import argparse
import os
import platform
import sys
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from scripts.arena import make_solvers
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.objective import QualityObjective, SquaredProgressObjective
from smelter_optimisation.plotting import plot_best_so_far
from smelter_optimisation.solver import NextAscentSolver
from smelter_optimisation.utils import load_initial_solution, load_quality_tiers


def main() -> None:
    """Run the arena solvers and save their comparison to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New report directory")
    parser.add_argument("--budget", type=int, default=500, help="Candidate evaluations per solver")
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("--budget must be non-negative")
    args.output.mkdir(parents=True, exist_ok=False)

    initial = load_initial_solution()
    solvers = (
        *make_solvers(),
        (
            "Next ascent with squared progress",
            NextAscentSolver(SwapTwoPotsRule(), objective=SquaredProgressObjective(load_quality_tiers())),
        ),
    )
    results = [(name, solver.optimise(initial, max_iter=args.budget)) for name, solver in solvers]
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "axes.formatter.use_mathtext": True,
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.7,
            "font.size": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    styles = (
        ("#1f4e79", "-"),
        ("#9c3328", "-"),
        ("#3c6b48", "-"),
        ("#202020", (0, (3, 2))),
        ("#8b5a9e", "-."),
    )
    for (name, result), (colour, linestyle) in zip(results, styles, strict=True):
        plot_best_so_far(result, ax)
        ax.lines[-1].set(label=name, color=colour, linestyle=linestyle, linewidth=1.4)
    ax.set(title="Solver comparison", xlabel="Candidate evaluations", ylabel="Best search score")
    ax.set_xlim(left=0, right=max(args.budget, 1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(axis="y", which="major", color="0.9", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", direction="in", top=True, right=True, width=0.7)
    ax.tick_params(which="major", length=4)
    ax.tick_params(which="minor", length=2)
    ax.legend(frameon=True, fancybox=False, framealpha=1, edgecolor="0.35", loc="lower right", fontsize=9)
    fig.savefig(args.output / "comparison.png", dpi=200)
    plt.close(fig)

    runner = f"{os.getenv('RUNNER_OS', platform.system())} / {os.getenv('RUNNER_ARCH', platform.machine())}"
    commit = os.getenv("GITHUB_SHA", "not provided")
    lines = [
        "# 📊 Solver benchmark",
        "",
        f"- 🗓️ Report directory (UTC): `{args.output.name}`",
        f"- 🔖 Source commit: `{commit}`",
        f"- Runner: {runner}; Python {platform.python_version()}; Poetry {os.getenv('POETRY_VERSION', 'not provided')}",
        "- Data: bundled `initial_solution.csv` and `quality.csv`",
        "- 🎯 Objective: monetary quality-tier value, with a squared-progress bonus for the fifth solver",
        "- Search score: S = F + 0.0001 × sum(p²) for squared progress; S = F for the other solvers. "
        "F is monetary value and p is bottleneck progress to the next tier. "
        "Combined scores are not prices; the table reports monetary value separately.",
        f"- Budget: {args.budget} candidate evaluations per solver; random restart seed 0",
        "- ⏱️ Timing: one run per solver; hosted-runner load can affect elapsed times.",
        "",
        "![Best search score against candidate evaluations](comparison.png)",
        "",
        "| Solver | Starting score | Best score | Monetary value ($) | Evaluations | Elapsed (s) | Stopping reason |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    monetary_objective = QualityObjective(load_quality_tiers())
    for name, result in results:
        monetary = monetary_objective.evaluate(result.best_solution)
        lines.append(
            f"| {name} | {result.initial_value:.6f} | {result.best_value:.6f} | {monetary:.2f} | "
            f"{result.evaluation_count} | {result.elapsed_seconds:.3f} | {result.stopping_reason} |"
        )
    lines.extend(["", "## Solver settings", ""])
    for (name, solver), (_, result) in zip(solvers, results, strict=True):
        settings = dict(result.metadata)
        settings["incremental"] = solver.incremental
        if hasattr(solver, "prune_rejections"):
            settings["prune_rejections"] = solver.prune_rejections
        details = ", ".join(f"{key}={value}" for key, value in settings.items())
        lines.append(f"- **{name}**: `{details}`")
    lines.extend(
        [
            "",
            "The graph shows the best score seen, including initial and restart-start scores. "
            "Only candidate evaluations count against the budget. "
            "Budget exhaustion is expected when the search reaches its limit. "
            "Curves may overlap, including when random restarts have not yet occurred. "
            "Squared progress uses full arrangement scoring because it overrides evaluate; "
            "the incremental setting records the requested option, not whether caching was used.",
            "",
        ]
    )
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {args.output}", file=sys.stdout)


if __name__ == "__main__":
    main()
