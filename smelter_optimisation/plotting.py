"""Headless-friendly plots of optimisation results."""


def _axes(ax):
    if ax is None:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots()
    return ax


def plot_candidate_history(result, ax=None):
    """Plot every scored candidate, excluding initial scores."""
    ax = _axes(ax)
    ax.plot([r.evaluation for r in result.history], [r.candidate_value for r in result.history])
    ax.set(xlabel="Candidate evaluations", ylabel="Candidate score")
    return ax


def plot_best_so_far(result, ax=None):
    """Plot the global best, including labelled restart-start events."""
    ax = _axes(ax)
    points = [(0, result.initial_value)]
    points.extend((r.evaluation, r.candidate_value) for r in result.history)
    points.extend((r.evaluation_at_start, r.initial_value) for r in result.restart_history[1:])
    points.sort(key=lambda point: point[0])
    xs, ys, best = [], [], float("-inf")
    for index, value in points:
        best = max(best, value)
        xs.append(index)
        ys.append(best)
    ax.step(xs, ys, where="post", label="Best score (including starts)")
    ax.set(xlabel="Candidate evaluations", ylabel="Best score")
    return ax


def plot_local_optima(result, ax=None):
    """Plot completed restart outcomes and their running best."""
    ax = _axes(ax)
    values = [run.final_value for run in result.restart_history if run.converged]
    best = []
    for value in values:
        best.append(max(value, best[-1]) if best else value)
    ax.plot(range(1, len(values) + 1), values, label="Local optimum")
    ax.plot(range(1, len(best) + 1), best, label="Best local optimum")
    ax.set(xlabel="Completed ascents", ylabel="Score")
    ax.legend()
    return ax
