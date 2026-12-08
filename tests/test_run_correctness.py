"""Ranking, optimization sense and run bookkeeping."""

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.target import MaxNumberOfCalls, TargetFunction

BOUNDS = cm.Bounds([(-10, 10)])
VALUES = np.array([[5.0], [1.0], [9.0]])


def first(x):
    return float(x[0])


def first_block(x):
    return x[:, 0].copy()


def make_buffer(sense="min", size=3, capacity=3, target=first, max_nfe=None):
    wrapped = TargetFunction(target, BOUNDS, max_nfe=max_nfe, sense=sense)

    return KernelBuffer(KernelSize(size, max_size=capacity), BOUNDS, wrapped, sense)


@pytest.mark.parametrize("sense, order", [("min", [1, 0, 2]), ("max", [2, 0, 1])])
def test_ranking_keeps_inactive_rows_last(sense, order) -> None:
    buff = make_buffer(sense, capacity=5)
    buff.apply(VALUES)

    assert buff.idx.sort.tolist() == [*order, 3, 4]
    assert buff.idx.best == order[0]
    assert buff.idx.worst == order[-1]


@pytest.mark.parametrize("sense", ["min", "max"])
def test_ranking_is_stable_and_puts_nan_last(sense) -> None:
    buff = make_buffer(sense)
    buff.apply(np.array([[np.nan], [2.0], [2.0]]))

    assert buff.idx.sort.tolist() == [1, 2, 0]
    assert buff.idx.worst == 2


@cm.declare()
def function_model(args, epoch, ctx):
    cm.PopulationSwarm(ctx.buff).compute << VALUES

    for e in epoch:
        assert ctx.epoch == e
        cm.PopulationSwarm(ctx.buff).compute << np.full((3, 1), 3.0)
        assert ctx.target.nfe == 3 * (e + 2)


@cm.template
class ClassModel:
    def initialize(self, ctx) -> None:
        cm.PopulationSwarm(ctx.buff).compute << VALUES

    def evolve(self, e, ctx) -> None:
        cm.PopulationSwarm(ctx.buff).compute << np.full((3, 1), 3.0)
        assert ctx.target.nfe == 3 * (e + 2)


@pytest.mark.parametrize("model", [function_model, ClassModel], ids=["fn", "cls"])
@pytest.mark.parametrize("sense, expected", [("min", 1.0), ("max", 9.0)])
def test_solve_returns_best_so_far(model, sense, expected) -> None:
    # Every epoch overwrites the population with 3.0, so the best seen is gone.
    fitness, x = model().solve(first, BOUNDS, 2, 3, sense=sense)

    assert fitness == expected
    assert x.tolist() == [expected]


def test_best_scored_only_in_a_snapshot_is_returned() -> None:
    @cm.template
    class Trial:
        def initialize(self, ctx) -> None:
            cm.PopulationSwarm(ctx.buff).compute << VALUES

        def evolve(self, e, ctx) -> None:
            trial = cm.PopulationSwarm(ctx.buff.snapshot)
            trial.compute << np.full((3, 1), -7.0)

    assert Trial().solve(first, BOUNDS, 1, 3)[0] == -7.0


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("selection", [None, 1])
def test_raising_target_never_mixes_solution_and_fitness(vectorized, selection) -> None:
    target = cm.vectorized_target(first_block) if vectorized else first
    buff = make_buffer(target=target, max_nfe=3)
    buff.apply(VALUES)
    before = buff.raw.tolist()

    with pytest.raises(MaxNumberOfCalls):
        buff.apply(np.full(1, -1.0), selection)

    assert buff.raw.tolist() == before


def test_row_by_row_keeps_rows_scored_before_the_error() -> None:
    buff = make_buffer(max_nfe=2)

    with pytest.raises(MaxNumberOfCalls):
        buff.apply(VALUES)

    assert buff.raw[:2].tolist() == [[5.0, 5.0], [1.0, 1.0]]
    assert np.isnan(buff.raw[2]).all()


def test_failed_insert_leaves_the_row_free() -> None:
    buff = make_buffer(size=1, capacity=2, max_nfe=0)
    pop = cm.PopulationSwarm(buff)

    with pytest.raises(MaxNumberOfCalls):
        pop.insert(np.zeros(1))

    assert pop.size == 1
    assert pop.free_space


def test_prewrapped_vectorized_target_scores_one_row() -> None:
    inner = TargetFunction(cm.vectorized_target(first_block), BOUNDS)
    outer = TargetFunction(inner, BOUNDS)

    assert outer.evaluate(np.array([4.0])) == 4.0
