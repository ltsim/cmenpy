"""Final items of issue 57: `ctx.record` on any tracker, and the archive trace."""

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.multiobjective import ParetoArchive

BOUNDS = cm.Bounds([(0, 9), (0, 9)])


def two(x):
    return [x[0], x[1]]


def run(history, written, vectorized=False, record=None):
    @cm.declare()
    def model(args, epoch, ctx):
        if record is not None:
            record(ctx)

        cm.PopulationSwarm(ctx.buff).compute << np.array(written, dtype=float)

        for _ in epoch:
            pass

    f = two
    if vectorized:
        f = cm.vectorized_target(lambda X: np.array(X, dtype=float))

    model(seed=0).solve(
        f,
        BOUNDS,
        1,
        len(written),
        sense=("min", "min"),
        history=history,
    )


# --- ctx.record ----------------------------------------------------------------


@pytest.mark.parametrize("history", [True, "tracker"])
def test_record_raises_on_an_undeclared_name_without_metrics(history) -> None:
    history = cm.Tracker() if history == "tracker" else history

    with pytest.raises(ValueError, match="mu"):
        run(history, [(1, 1)], record=lambda ctx: ctx.record(mu=1.0))


def test_record_raises_on_an_undeclared_name_with_metrics() -> None:
    @cm.metrics
    class Mine:
        mu: cm.Record[float]

    with pytest.raises(ValueError, match="nu"):
        run(cm.Tracker(metrics=Mine()), [(1, 1)], record=lambda ctx: ctx.record(nu=1.0))


def test_record_is_a_no_op_without_a_tracker_and_can_be_guarded() -> None:
    seen = []

    def record(ctx):
        seen.append(ctx.recording)
        ctx.record(mu=1.0)

    run(None, [(1, 1)], record=record)
    assert seen == [False]

    guarded = []
    run(
        cm.Tracker(),
        [(1, 1)],
        record=lambda ctx: guarded.append(ctx.recording) if not ctx.recording else None,
    )
    assert guarded == []


# --- the trace of a Pareto archive -------------------------------------------


def test_admitted_of_a_block_maps_back_through_nan_and_duplicates() -> None:
    archive = ParetoArchive(2, 2)
    X = np.arange(10.0).reshape(5, 2)
    F = np.array([[3, 3], [np.nan, 0], [1, 1], [1, 1], [4, 0]], dtype=float)

    assert archive.offer(F, X)
    assert archive.admitted.tolist() == [False, False, True, False, True]
    assert archive.offer(F[:1], X[:1]) is False
    assert archive.admitted.tolist() == [False]


def test_admitted_excludes_rows_dropped_by_the_thinning() -> None:
    archive = ParetoArchive(2, 2, capacity=2)
    X = np.zeros((3, 2))
    F = np.array([[0, 4], [2, 2], [4, 0]], dtype=float)

    archive.offer(F, X)
    assert archive.size == 2
    assert archive.admitted.tolist() == [True, False, True]

    one = ParetoArchive(2, 2, capacity=1)
    one.offer(np.array([[0.0, 4.0]]), np.zeros((1, 2)))
    assert one.admitted.tolist() == [True]
    # Nothing dominates the second point, but the archive has room for one.
    inserted = one.offer(np.array([[4.0, 0.0]]), np.zeros((1, 2)))
    assert one.admitted.tolist() == [inserted]
    assert one.size == 1


@pytest.mark.parametrize("vectorized", [False, True])
def test_the_trace_is_the_points_the_archive_admits(vectorized) -> None:
    # Capacity 4 leaves room; the second row dominates the first.
    tracker = cm.Tracker()
    run(tracker, [(3, 3), (1, 1), (0, 5), (5, 0)], vectorized)

    nfe = tracker.trace["nfe"].tolist()
    assert nfe == ([2, 3, 4] if vectorized else [1, 2, 3, 4])
    assert {tuple(row) for row in np.asarray(tracker.front[0]).tolist()} == {
        (1, 1),
        (0, 5),
        (5, 0),
    }


def test_the_trace_matches_the_archive_when_it_thins() -> None:
    rng = np.random.default_rng(3)
    archive = ParetoArchive(2, 2, capacity=3)
    seen = []

    for block in range(6):
        t = rng.uniform(0, 1, 5)
        F = np.stack([t, 1 - t], axis=1)
        archive.offer(F, F)
        kept = {tuple(row) for row in archive.F.tolist()}
        mask = archive.admitted
        assert all(tuple(F[i].tolist()) in kept for i in np.flatnonzero(mask))
        seen.append(int(mask.sum()))

    assert sum(seen) > 0
