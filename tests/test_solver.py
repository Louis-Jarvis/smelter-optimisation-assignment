from unittest import mock

import pytest

from smelter_optimisation.models import Crucible, Pot
from smelter_optimisation.neighbourhood_rule import SwapTwoPotsRule
from smelter_optimisation.solver import NextAscentSolver
from smelter_optimisation.utils import load_initial_solution


@pytest.fixture
def initial_solution():
    return load_initial_solution()


def test_initialization():
    """Check creation of Solver"""

    mock_neighbourhood_rule = mock.MagicMock()

    solver = NextAscentSolver(neighbourhood=mock_neighbourhood_rule)
    assert solver.verbose is False
    assert solver.converged is False
    assert solver.objective_value_history == []


def test_solver_converge_on_no_improvement(initial_solution):
    """Solver should converge if the objective value doesn't change."""
    with mock.patch("smelter_optimisation.objective.QualityObjective.evaluate") as mock_calculate:
        mock_calculate.return_value = 700  # Mock the objective value to be always 700

        mock_neighbourhood_rule = mock.MagicMock()
        mock_neighbourhood_rule.generate_neighbours.return_value = initial_solution

        solver = NextAscentSolver(neighbourhood=mock_neighbourhood_rule, verbose=False)

        # Run the solver
        solver.optimise(initial_solution)

        assert solver.converged is True, "Expected the solver to converge, but it did not."
        assert (
            solver.optimal_value == 700
        ), f"Expected final objective value to be 700, but it was {solver.optimal_value}"
        assert solver.evaluation_count > 0, "Expected the solver to perform some iterations, but it did not."
        assert (
            solver.objective_value_history[0] == 700
        ), f"Expected initial objective value to be 700, but it was {solver.objective_value_history[0]}"


def test_solver_max_iter_reached(initial_solution):
    """Solver should stop after max iterations."""
    with mock.patch("smelter_optimisation.objective.QualityObjective.evaluate") as mock_calculate:
        max_iter = 5

        # generate 10 neighbours, none leading to an improvement
        mock_calculate.side_effect = list(range(150, 10, -10))

        mock_neighbourhood_rule = mock.MagicMock()
        mock_neighbourhood_rule.generate_neighbours.side_effect = [initial_solution] * max_iter

        solver = NextAscentSolver(neighbourhood=mock_neighbourhood_rule)

        with pytest.warns():
            solver.optimise(initial_solution, max_iter=max_iter)

        assert mock_calculate.call_count == max_iter + 1  # extra evaluation call at the start.
        assert solver.evaluation_count == max_iter
        assert (
            solver.optimal_value == 150
        ), f"Expected final objective value to be 150, but it was {solver.optimal_value}"


def test_solver_improvement_in_objective_value(initial_solution):
    """Check solver continues to improve in objective value"""
    with mock.patch("smelter_optimisation.objective.QualityObjective.evaluate") as mock_calculate:
        mock_calculate.side_effect = [700, 690, 730, 650, 620, 600, 780, 810, 750, 760, 730]

        mock_neighbourhood_rule = mock.MagicMock()
        mock_neighbourhood_rule.generate_neighbours.return_value = [initial_solution] * 10

        solver = NextAscentSolver(neighbourhood=mock_neighbourhood_rule)

        with pytest.warns(UserWarning, match=r"Max iterations \(10\) reached"):
            solver.optimise(initial_solution, max_iter=10)

        assert mock_calculate.call_count == 11
        assert (
            solver.optimal_value == 810
        ), f"Expected final objective value to be 810, but it was {solver.optimal_value}"
        assert solver.objective_value_history[-1] == 730


@pytest.fixture
def two_crucibles():
    aluminium_percentages = [90, 100, 100, 100, 100, 90]
    pots = [Pot(index, aluminium, 100 - aluminium) for index, aluminium in enumerate(aluminium_percentages)]
    return [Crucible(pots[:3]), Crucible(pots[3:])]


def test_accepts_improvement_on_final_evaluation(two_crucibles):
    solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule(num_crucibles=2))

    with pytest.warns(UserWarning, match=r"Max iterations \(1\) reached"):
        solver.optimise(two_crucibles, max_iter=1)

    assert solver.optimal_value == pytest.approx(72.56)
    assert solver.evaluation_count == 1
    assert len(solver.objective_value_history) == 2
    assert solver.stopping_reason == "budget_exhausted"
    assert solver.converged is False


def test_complete_scan_at_budget_limit_converges(two_crucibles):
    mixed, other = two_crucibles
    optimal = [Crucible([mixed[1], mixed[2], other[0]]), Crucible([mixed[0], other[1], other[2]])]
    rule = SwapTwoPotsRule(num_crucibles=2)
    scan_size = len(list(rule.generate_neighbours(optimal)))
    solver = NextAscentSolver(neighbourhood=rule)

    solver.optimise(optimal, max_iter=scan_size)

    assert solver.optimal_solution == optimal
    assert solver.evaluation_count == scan_size
    assert solver.stopping_reason == "local_optimum"
    assert solver.converged is True


def test_zero_budget_resets_previous_run(two_crucibles):
    solver = NextAscentSolver(neighbourhood=SwapTwoPotsRule(num_crucibles=2))
    solver.optimise(two_crucibles, max_iter=20)
    assert solver.converged is True
    assert solver.evaluation_count > 0
    assert solver.optimal_value == pytest.approx(72.56)
    initial_value = solver.objective_value_history[0]

    with pytest.warns(UserWarning, match=r"Max iterations \(0\) reached"):
        solver.optimise(two_crucibles, max_iter=0)

    assert solver.optimal_solution == two_crucibles
    assert solver.optimal_value == initial_value
    assert solver.objective_value_history == [initial_value]
    assert solver.evaluation_count == 0
    assert solver.stopping_reason == "budget_exhausted"
    assert solver.converged is False
