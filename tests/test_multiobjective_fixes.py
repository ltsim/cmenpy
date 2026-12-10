"""Regression tests for the fixes to the multiobjective support."""

import warnings

import numpy as np
import pytest

import cmenpy as cm
from cmenpy import multiobjective as mo

MIN2 = ("min", "min")


@pytest.mark.parametrize("capacity", [None, 1, 4])
def test_one_candidate_matches_the_general_path(capacity):
    pool = np.array([0.0, -0.0, 1.0, 2.0, 3.0, 4.0, np.inf, -np.inf, np.nan])
    chance = np.array([2, 2, 4, 4, 4, 4, 2, 1, 1]) / 24
    sense = ("min", "max", "min")

    for seed in range(100):
        rng = np.random.default_rng(seed)
        one = mo.ParetoArchive(3, 1, capacity, sense)
        general = mo.ParetoArchive(3, 1, capacity, sense)

        for i in range(40):
            row = rng.choice(pool, (1, 3), p=chance)
            # A second, NaN row is ignored but takes the general path.
            padded = np.vstack([row, np.full((1, 3), np.nan)])

            assert one.offer(row, [[i]]) is general.offer(padded, [[i], [-1]])
            np.testing.assert_array_equal(one.F, general.F)
            np.testing.assert_array_equal(np.signbit(one.F), np.signbit(general.F))
            np.testing.assert_array_equal(one.X, general.X)
            assert one.changes == general.changes


def test_one_candidate_skips_the_full_sort(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("one candidate must not rebuild the dominance table")

    monkeypatch.setattr(mo, "non_dominated", refuse)
    archive = mo.ParetoArchive(2, 1)

    assert archive.offer([[1.0, 2.0]], [[0.0]])
    assert archive.offer([[2.0, 1.0]], [[1.0]])
    assert not archive.offer([[2.0, 2.0]], [[2.0]])


def test_crowding_with_an_infinite_objective():
    F = np.array(
        [[0, 10], [1, 9], [2, 8], [5, 5], [8, 2], [9, 1], [10, 0], [-1, np.inf]],
        dtype=float,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = mo.crowding_distance(F)
        archive = mo.ParetoArchive(2, 1, capacity=5)
        archive.offer(F, np.arange(len(F))[:, None])

    # The sorted ends and the extreme finite rows of both columns.
    assert np.isinf(distance[[0, 6, 7]]).all()
    assert np.isfinite(distance[1:6]).all()
    assert (distance[1:6] > 0).all()
    kept = archive.F.tolist()
    assert [0, 10] in kept and [10, 0] in kept and [-1, np.inf] in kept
    assert any(2 <= a <= 8 for a, _ in kept)


@pytest.mark.parametrize(
    "column",
    [
        [np.inf, np.inf, np.inf],
        [-np.inf, np.inf, np.inf],
        [1.0, 1.0, np.inf],
        [-np.inf, 1.0, np.inf],
    ],
)
def test_crowding_degenerate_infinite_columns_do_not_warn(column):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        distance = mo.crowding_distance(np.array(column)[:, None])

    assert not np.isnan(distance).any()


def test_crowding_of_no_rows():
    assert mo.crowding_distance(np.empty((0, 2))).shape == (0,)


def test_comparators_accept_a_single_column():
    column = np.array([[3.0], [1.0], [2.0]])

    assert cm.best_index(column) == 1
    assert cm.worst_index(column) == 0
    assert cm.is_best((column, column + 1)).tolist() == [0, 1, 2]
    assert cm.is_worst((column, np.full(3, 2.0))).tolist() == [0]

    for bad in (np.ones((3, 2)), np.ones((3, 1, 1))):
        with pytest.raises(ValueError):
            cm.best_index(bad)


def test_comparators_reject_a_sense_that_is_not_a_string():
    values = np.array([1.0, 2.0])

    for call in (
        lambda: cm.is_best((values, values), MIN2),
        lambda: cm.is_worst((values, values), MIN2),
        lambda: cm.best_index(values, MIN2),
        lambda: cm.worst_index(values, ["min"]),
    ):
        with pytest.raises(ValueError, match="sense"):
            call()


def _evaluate_one_row_block(target):
    seen = {}

    @cm.declare()
    def model(args, epoch, ctx):
        seen["score"] = ctx.target.evaluate(np.full((1, 3), 0.5))

    run = model(seed=1)
    result = run.solve(target, [(0, 1)] * 3, epochs=1, pop_size=2, sense=MIN2)

    return run.report.nfe, seen["score"], result


def test_plain_target_scores_a_one_row_block():
    nfe, score, result = _evaluate_one_row_block(lambda x: np.array([x[0], 1 - x[1]]))

    assert nfe == 1
    assert score.tolist() == [0.5, 0.5]
    assert result.fitness.tolist() == [[0.5, 0.5]]
    assert result.solution.tolist() == [[0.5, 0.5, 0.5]]


def test_plain_target_validates_a_one_row_block():
    with pytest.raises(ValueError, match="objectives"):
        _evaluate_one_row_block(lambda x: np.zeros(3))


def test_mixed_space_front_is_a_tuple_of_parts():
    @cm.declare()
    def model(args, epoch, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    result = model(seed=1).solve(
        lambda parts: np.array([parts[0][0], parts[1][0]], dtype=float),
        space=cm.Space(integer=(0, 50, 2), float=(0, 1, 1)),
        epochs=1,
        pop_size=8,
        sense=MIN2,
    )
    k = len(result.fitness)

    assert isinstance(result.front, tuple)
    assert [part.shape for part in result.front] == [(k, 2), (k, 1)]
