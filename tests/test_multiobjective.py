"""Pure Pareto helpers in ``cmenpy.multiobjective`` (#36, step 1)."""

import numpy as np
import pytest

from cmenpy.multiobjective import (
    ParetoArchive,
    crowding_distance,
    dominates,
    non_dominated,
    non_dominated_sort,
)

NAN = np.nan
INF = np.inf

# Three fronts under minimization, in shuffled order.
LAYERED = np.array(
    [[3, 3], [1, 4], [4, 4], [2, 2], [4, 1], [2, 5], [5, 2]],
    dtype=float,
)
LAYERED_RANKS = [1, 0, 2, 0, 0, 1, 1]


def reference_sort(F, sign):
    """Peel fronts one at a time with a plain O(n^2) dominance check."""
    G = F * sign
    ranks = np.full(len(G), -1)
    left = set(range(len(G)))
    rank = 0
    while left:
        front = [
            i
            for i in left
            if not any(np.all(G[j] <= G[i]) and np.any(G[j] < G[i]) for j in left)
        ]
        ranks[front] = rank
        left -= set(front)
        rank += 1
    return ranks


def pairs(archive):
    """Archive members as an order-free set of (fitness, solution) tuples."""
    return {(tuple(f), tuple(x)) for f, x in zip(archive.F, archive.X, strict=True)}


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, 1], [2, 2], True),
        ([1, 2], [2, 2], True),
        ([2, 2], [2, 2], False),
        ([1, 3], [2, 2], False),
        ([2, 2], [1, 1], False),
        ([1, NAN], [2, 2], False),
        ([NAN, NAN], [2, 2], False),
    ],
)
def test_dominates_pairs(a, b, expected):
    result = dominates(np.array(a, float), np.array(b, float))
    assert np.ndim(result) == 0
    assert bool(result) is expected


def test_dominates_broadcasts_over_leading_axes():
    F = np.array([[1, 1], [2, 2], [0, 3]], dtype=float)
    table = dominates(F[:, None, :], F[None, :, :])
    assert table.dtype == bool
    expected = np.zeros((3, 3), dtype=bool)
    expected[0, 1] = True
    np.testing.assert_array_equal(table, expected)


def test_dominates_mixed_sense():
    a, b = np.array([1.0, 9.0]), np.array([2.0, 3.0])
    assert bool(dominates(a, b, sense=("min", "max")))
    assert not bool(dominates(b, a, sense=("min", "max")))
    assert not bool(dominates(a, b, sense="min"))
    assert bool(dominates(a, b, sense=("max", "max"))) is False
    assert bool(dominates(b, a, sense="max")) is False


def test_non_dominated_and_sort_on_layered_fixture():
    front = non_dominated(LAYERED)
    assert front.dtype == np.intp
    assert sorted(front.tolist()) == [1, 3, 4]
    ranks = non_dominated_sort(LAYERED)
    assert ranks.dtype == np.intp
    assert ranks.tolist() == LAYERED_RANKS


def test_sense_string_and_sequence_flip_objectives():
    assert non_dominated_sort(-LAYERED, sense="max").tolist() == LAYERED_RANKS
    flipped = LAYERED * [1, -1]
    assert non_dominated_sort(flipped, sense=("min", "max")).tolist() == LAYERED_RANKS
    assert sorted(non_dominated(flipped, sense=["min", "max"]).tolist()) == [1, 3, 4]


def test_inputs_are_not_modified():
    F = LAYERED.copy()
    non_dominated_sort(F, sense=("max", "max"))
    non_dominated(F, sense="max")
    crowding_distance(F)
    np.testing.assert_array_equal(F, LAYERED)


def test_duplicates_share_a_front():
    F = np.array([[1, 1], [2, 2], [1, 1], [2, 2]], dtype=float)
    assert sorted(non_dominated(F).tolist()) == [0, 2]
    assert non_dominated_sort(F).tolist() == [0, 1, 0, 1]


def test_nan_rows_rank_behind_every_clean_row():
    F = np.array([[NAN, 0], [1, 2], [0, NAN], [2, 3], [NAN, NAN]])
    assert non_dominated(F).tolist() == [1]
    ranks = non_dominated_sort(F)
    assert ranks[[1, 3]].tolist() == [0, 1]
    assert np.all(ranks[[0, 2, 4]] > 1)


def test_all_nan_has_no_front():
    F = np.full((3, 2), NAN)
    assert non_dominated(F).size == 0
    assert np.all(non_dominated_sort(F) != 0)


@pytest.mark.parametrize("m", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sort_matches_quadratic_reference(m, seed):
    rng = np.random.default_rng(seed)
    F = rng.integers(0, 6, size=(80, m)).astype(float)  # ties and duplicates
    sense = ["min" if k % 2 == 0 else "max" for k in range(m)]
    sign = np.array([1.0 if s == "min" else -1.0 for s in sense])
    expected = reference_sort(F, sign)
    np.testing.assert_array_equal(non_dominated_sort(F, sense=sense), expected)
    assert sorted(non_dominated(F, sense=sense).tolist()) == (
        np.flatnonzero(expected == 0).tolist()
    )


def test_crowding_sums_normalized_neighbour_gaps():
    F = np.array([[5, 3], [0, 10], [10, 0], [1.5, 5.5], [1, 6]], dtype=float)
    np.testing.assert_allclose(crowding_distance(F), [1.4, INF, INF, 0.7, 0.6])


def test_crowding_ignores_a_zero_range_objective():
    F = np.array([[2, 7], [0, 7], [3, 7], [1, 7]], dtype=float)
    with np.errstate(all="raise"):
        distance = crowding_distance(F)
    np.testing.assert_allclose(distance, [2 / 3, INF, INF, 2 / 3])


def test_crowding_of_identical_points_is_zero():
    with np.errstate(all="raise"):
        distance = crowding_distance(np.ones((4, 3)))
    np.testing.assert_array_equal(distance, np.zeros(4))


def test_archive_starts_empty():
    archive = ParetoArchive(2, 3)
    assert archive.size == 0
    assert archive.changes == 0
    assert archive.F.shape == (0, 2)
    assert archive.X.shape == (0, 3)


def test_archive_keeps_only_the_front_with_aligned_solutions():
    archive = ParetoArchive(2, 1)
    X = np.arange(len(LAYERED), dtype=float)[:, None]
    assert archive.offer(LAYERED, X) is True
    assert archive.size == 3
    assert pairs(archive) == {
        ((1.0, 4.0), (1.0,)),
        ((2.0, 2.0), (3.0,)),
        ((4.0, 1.0), (4.0,)),
    }


def test_archive_rejects_dominated_and_removes_newly_dominated():
    archive = ParetoArchive(2, 1)
    archive.offer(np.array([[2.0, 2.0], [0.0, 5.0]]), np.array([[1.0], [2.0]]))
    changes = archive.changes

    assert archive.offer(np.array([[3.0, 3.0]]), np.array([[3.0]])) is False
    assert archive.changes == changes

    assert archive.offer(np.array([[1.0, 1.0]]), np.array([[4.0]])) is True
    assert archive.changes > changes
    assert pairs(archive) == {((1.0, 1.0), (4.0,)), ((0.0, 5.0), (2.0,))}


def test_archive_ignores_nan_rows():
    archive = ParetoArchive(2, 1)
    assert archive.offer(np.array([[NAN, 0.0]]), np.array([[1.0]])) is False
    assert (archive.size, archive.changes) == (0, 0)
    assert archive.offer(np.array([[NAN, 0.0], [1.0, 1.0]]), np.ones((2, 1))) is True
    assert pairs(archive) == {((1.0, 1.0), (1.0,))}


def test_archive_does_not_store_the_same_member_twice():
    archive = ParetoArchive(2, 1)
    F, X = np.array([[1.0, 2.0], [1.0, 2.0]]), np.array([[3.0], [3.0]])
    assert archive.offer(F, X) is True
    assert archive.size == 1
    changes = archive.changes
    assert archive.offer(F[:1], X[:1]) is False
    assert (archive.size, archive.changes) == (1, changes)


def test_archive_copies_what_it_is_offered():
    archive = ParetoArchive(2, 1)
    F, X = np.array([[1.0, 2.0]]), np.array([[3.0]])
    archive.offer(F, X)
    F[:] = 99
    X[:] = 99
    assert pairs(archive) == {((1.0, 2.0), (3.0,))}


def test_archive_drops_the_most_crowded_member_over_capacity():
    F = np.array([[0, 10], [1, 6], [1.5, 5.5], [5, 3], [10, 0]], dtype=float)
    X = np.arange(5, dtype=float)[:, None]
    archive = ParetoArchive(2, 1, capacity=4)
    archive.offer(F[[0, 2, 3, 4]], X[[0, 2, 3, 4]])
    assert archive.size == 4
    archive.offer(F[[1]], X[[1]])
    assert archive.size == 4
    assert sorted(archive.X[:, 0].tolist()) == [0, 2, 3, 4]  # row 1 is densest
    np.testing.assert_array_equal(archive.F, F[archive.X[:, 0].astype(int)])


@pytest.mark.parametrize("sense", ["max", ("max", "max")])
def test_archive_maximizes_when_sense_says_so(sense):
    F = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 3.0], [2.0, 2.0]])
    X = np.arange(len(F), dtype=float)[:, None]
    archive = ParetoArchive(2, 1, sense=sense)
    assert archive.offer(F, X) is True
    # Stored values are the caller's, not negated; [1, 1] is dominated by [2, 2].
    assert pairs(archive) == {((2.0, 2.0), (1.0,)), ((0.0, 3.0), (2.0,))}

    # Maximizing F is the same as minimizing -F, with the values flipped back.
    minimized = ParetoArchive(2, 1)
    minimized.offer(-F, X)
    assert {(tuple(-f), tuple(x)) for f, x in zip(minimized.F, minimized.X)} == pairs(
        archive
    )
    assert archive.size == 2
    assert archive.changes == 2


def test_archive_sense_sequence_must_match_m():
    with pytest.raises(ValueError, match="sense"):
        ParetoArchive(2, 1, sense=("max",))


def test_archive_capacity_holds_for_a_block_and_keeps_extremes():
    f1 = np.arange(20, dtype=float)
    F = np.column_stack([f1, 19 - f1])
    archive = ParetoArchive(2, 1, capacity=5)
    assert archive.offer(F, f1[:, None]) is True
    assert archive.size == 5
    assert {0.0, 19.0} <= set(archive.F[:, 0].tolist())
