"""Regressions for findings on trackers, kernels and terminators."""

import sys

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.bounds import create_bounds
from cmenpy.target import TargetFunction

FLAVORS = [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not cm.HAS_NUMBA, reason="no numba")),
]
BOUNDS = [(0.0, 1.0)] * 2


def sphere(x):
    return float(np.sum(x**2))


def two(x):
    return np.array([x[0], 1.0 - x[0] + 0.05 * x[1]])


@cm.template
class RandomSearch:
    def initialize(self, ctx):
        self.evolve(-1, ctx)

    def evolve(self, e, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)


# --- typed kernels and read-only views ----------------------------------------


@pytest.mark.parametrize("numba", FLAVORS)
def test_typed_kernels_accept_the_views_and_cannot_change_them(numba):
    seen = []

    @cm.metrics
    class Mine:
        @cm.precompile
        def total(values: "Array[float, 2]"):
            return values.sum()

        @cm.precompile
        def wipe(values: "Array[float, 2]"):
            total = values.sum()
            values[:] = 0.0
            return total

        @cm.metric
        def rows(self, state):
            before = state.F.copy()
            self.total(state.X)
            self.wipe(state.F)
            self.total(state.archive.F)
            assert np.array_equal(state.F, before)

            with pytest.raises(ValueError):
                state.X[0] = 0.0

            return self.total(state.X)

        @cm.on_improve
        def front(self, event):
            seen.append(self.total(event.archive.F))

    tracker = cm.Tracker(metrics=Mine(numba=numba), snapshots=True)
    RandomSearch(seed=0).solve(two, BOUNDS, 2, 4, sense=("min", "min"), history=tracker)

    assert tracker.data["rows"].tolist() == [X.sum() for X in tracker.X]
    assert seen


@pytest.mark.parametrize("numba", FLAVORS)
def test_precompile_still_takes_a_full_signature(numba):
    double = cm.precompile(cm.Scalar[float, (cm.Scalar[float],)], numba=numba)

    assert double(lambda x: x * 2)(3.0) == 6.0


# --- composed terminators ------------------------------------------------------


def test_composed_terminators_have_a_readable_repr():
    a, b, c = cm.MaxEpoch(1), cm.MaxPatience(2), cm.MaxEvaluation(3)

    assert repr(a | b | c) == f"{a!r} | {b!r} | {c!r}"
    assert repr(a & b & c) == f"{a!r} & {b!r} & {c!r}"
    assert repr((a | b) & c) == f"({a!r} | {b!r}) & {c!r}"
    assert repr(a | (b & c)) == f"{a!r} | ({b!r} & {c!r})"

    tracker = cm.Tracker()
    model = RandomSearch(seed=0)
    model.solve(sphere, BOUNDS, 3, 4, terminator=a | b, history=tracker)

    assert tracker.meta.terminator == f"{a!r} | {b!r}"
    assert tracker.meta.reason == repr(a)


# --- on_improve with a full archive --------------------------------------------


@pytest.mark.parametrize("vectorized", [False, True])
def test_on_improve_needs_a_changed_archive(vectorized):
    blocks = []

    @cm.template
    class Spy:
        def initialize(self, ctx):
            self.evolve(-1, ctx)

        def evolve(self, e, ctx):
            archive = ctx.target.archive
            changes, start = archive.changes, ctx.target.nfe
            pop = cm.PopulationSwarm(ctx.buff)
            pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
            blocks.append((start, ctx.target.nfe, archive.changes != changes))

    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            return 1.0

    f = two
    if vectorized:
        f = cm.vectorized_target(lambda X: np.stack([two(x) for x in X]))

    tracker = cm.Tracker(metrics=Mine())
    Spy(seed=0).solve(f, BOUNDS, 60, 5, sense=("min", "min"), history=tracker)

    fired = tracker.events["nfe"].tolist()
    traced = tracker.trace["nfe"].tolist()
    inside = [[n for n in traced if start < n <= end] for start, end, _ in blocks]
    # The trace holds the admitted rows, so a block is traced iff it changed the archive.
    assert any(not changed for *_, changed in blocks)
    assert any(changed for *_, changed in blocks)
    assert all(bool(rows) == changed for rows, (*_, changed) in zip(inside, blocks))
    assert fired == [rows[-1] for rows, (*_, changed) in zip(inside, blocks) if changed]


# --- the objective call ---------------------------------------------------------


@pytest.mark.parametrize("vectorized", [False, True])
def test_the_objective_is_called_without_a_helper_frame(vectorized):
    callers = []

    def objective(x):
        # `VectorizedTarget.__call__` sits between the wrapper and the objective.
        callers.append(sys._getframe(1 + vectorized).f_code.co_name)

        return np.zeros(len(x)) if vectorized else 0.0

    f = cm.vectorized_target(objective) if vectorized else objective
    target = TargetFunction(f, create_bounds(BOUNDS))
    target.evaluate(np.zeros(2))

    if vectorized:
        target.evaluate_matrix(np.zeros((3, 2)))
        assert callers == ["evaluate", "evaluate_matrix"]
    else:
        assert callers == ["evaluate"]


# --- TargetFitness -------------------------------------------------------------


@pytest.mark.parametrize("objective", [0.5, 1.0, True, "1", None])
def test_target_fitness_rejects_a_non_integer_objective(objective):
    with pytest.raises(TypeError, match="objective"):
        cm.TargetFitness(0.0, objective=objective)


def test_target_fitness_takes_a_numpy_integer():
    assert repr(cm.TargetFitness(0.0, np.int64(1))) == repr(cm.TargetFitness(0.0, 1))
