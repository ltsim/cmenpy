"""Record a run with `cm.Tracker`: custom metrics, a hook and a Pareto front.

Uses only NumPy and cmenpy. The first part solves a sphere function and records
a metric, a record field and a hook. The second solves a two-objective problem,
writes the run to an npz file in a temporary folder and reads it back.
"""

import tempfile
from pathlib import Path

import numpy as np

import cmenpy as cm


def sphere(x):
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def two_objectives(x):
    return np.array([x[0], 1.0 - x[0] + np.sum(x[1:] ** 2)], dtype=float)


@cm.template
class RandomSearch:
    def initialize(self, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.rng.uniform(-5.0, 5.0, (pop.size, ctx.bounds.ndim))

    def evolve(self, e, ctx):
        # The sampling box shrinks every epoch; the tracker records it.
        sigma = 5.0 * 0.8**e
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.rng.uniform(-sigma, sigma, (pop.size, ctx.bounds.ndim))
        if ctx.recording:
            ctx.record(sigma=sigma)


@cm.module
class TargetMixin:
    f_opt: cm.Argument[float, 0.0]

    def error(self, best):
        return abs(best - self.f_opt)


@cm.metrics(cm.DiversityMetrics, TargetMixin)
class SphereMetrics:
    sigma: cm.Record[float]

    @cm.metric
    def gap(self, state):
        # The column is named after the metric method: "gap".
        return self.error(state.best)

    @cm.on_target(1e-2)
    def solved(self, event):
        # Fires once, at the first evaluation that reaches 1e-2.
        return event.nfe


@cm.metrics
class FrontMetrics:
    sigma: cm.Record[float]

    @cm.metric(per_objective=True)
    def spread(self, state):
        return state.archive.F.max(axis=0) - state.archive.F.min(axis=0)

    @cm.on_target(0.5, 2.0)
    def solved(self, event):
        return event.nfe


if __name__ == "__main__":
    # Part 1: one objective, with a metric, a record field and a hook.
    tracker = cm.Tracker(metrics=SphereMetrics())
    model = RandomSearch(seed=1)
    result = model.solve(sphere, cm.Bounds([(-5.0, 5.0)] * 2), 30, 20, history=tracker)

    print("best fitness:", round(result.fitness, 6))
    print("columns:", tracker.data.dtype.names[-3:])
    print("last gap:", round(float(tracker.data["gap"][-1]), 6))
    print("hook events:", tracker.events.tolist())

    # Part 2: two objectives, written to an npz file as the run ends.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "front.npz"

        with open(path, "wb") as file:
            tracker = cm.Tracker(file, metrics=FrontMetrics())
            model = RandomSearch(seed=2)
            model.solve(
                two_objectives,
                cm.Bounds([(-5.0, 5.0)] * 3),
                30,
                20,
                sense=("min", "min"),
                history=tracker,
            )

        with open(path, "rb") as file:
            run = cm.history.load(file)

    print("front size:", len(run.front.F))
    print("final spread:", run.data["spread"][-1].tolist())
    print("hook events:", run.events.tolist())
