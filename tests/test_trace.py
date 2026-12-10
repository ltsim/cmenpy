"""The improvement trace of `cm.Tracker`, and its cost to the run (#57).

Every objective here logs each call in order, so the evaluation index of a
score is its position in the log.
"""

import math

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.multiobjective import ParetoArchive
from cmenpy.target import MultiObjectiveTargetFunction, TargetFunction

NAN, INF = math.nan, math.inf
PAIR = cm.Bounds([(0, 1), (0, 1)])

both_styles = pytest.mark.parametrize("style", ["declare", "template"])
both_targets = pytest.mark.parametrize(
    "vectorized", [False, True], ids=["plain", "vectorized"]
)
two_senses = pytest.mark.parametrize("sense", ["min", "max"])


class Log:
    """Wrap a per-row objective and keep every call as ``(X, F)`` arrays."""

    def __init__(self, score, vectorized=False):
        self.score = score
        self.vectorized = vectorized
        self.calls = []

    def __call__(self, x):
        X = np.array(x, dtype=float, ndmin=2)
        F = np.array([self.score(row) for row in X], dtype=float)
        self.calls.append((X, F))

        return F.copy() if self.vectorized else F[0].tolist()

    @property
    def target(self):
        return cm.vectorized_target(self) if self.vectorized else self

    @property
    def F(self):
        return np.concatenate([F for _, F in self.calls])


def sphere(x):
    return float(np.sum((x - 0.3) ** 2))


def two(x):
    return [x[0], x[1]]


def line(x):
    """Every point is non-dominated, so the archive has to thin."""
    return [x[0], 1.0 - x[0]]


def scripted_scores(values):
    """An objective that returns ``values`` in the order rows are scored."""
    scores = iter(values)

    return lambda x: next(scores)


def make(style, init, step, seed=None):
    """A model that runs ``init(ctx)`` once, then ``step(e, ctx)`` per epoch."""
    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            init(ctx)

            for e in epoch:
                step(e, ctx)

        return scripted(seed=seed)

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            init(ctx)

        def evolve(self, e, ctx) -> None:
            step(e, ctx)

    return Scripted(seed=seed)


def random_search(style, seed=7, seen=None):
    """Writes a fresh uniform block per boundary; ``seen`` collects the buffer."""

    def write(ctx):
        size = (int(np.count_nonzero(ctx.buff.mask[:])), ctx.bounds.ndim)
        block = ctx.rng.uniform(ctx.bounds.lows, ctx.bounds.ups, size)
        cm.PopulationSwarm(ctx.buff).compute << block

        if seen is not None:
            seen.append(ctx.buff.raw.copy())

    return make(style, write, lambda e, ctx: write(ctx), seed)


def blocks(style, written):
    """Writes ``written[0]`` first, then ``written[e + 1]`` per epoch."""

    def write(i, ctx):
        block = np.asarray(written[i], dtype=float)
        cm.PopulationSwarm(ctx.buff).compute << block

    return make(style, lambda ctx: write(0, ctx), lambda e, ctx: write(e + 1, ctx))


def improvements(scores, sense="min"):
    """``(nfe, best)`` at every strict improvement; NaN never improves."""
    found, best = [], None

    for nfe, value in enumerate(np.ravel(scores).tolist(), start=1):
        if math.isnan(value):
            continue

        if best is None or (value < best if sense == "min" else value > best):
            best = value
            found.append((nfe, value))

    return found


def entries(calls, capacity, sense=("min", "min")):
    """``(nfe, F)`` of every row that enters the archive and is still in it after
    its call, one call at a time.

    A call is one block for a vectorized target and one row for a plain one.
    The rows that entered are found by looking for them among the members
    after the offer, so a row dominated by a later row of the call, dropped by
    the thinning or equal to an earlier point is not traced.
    """
    archive = ParetoArchive(len(sense), calls[0][0].shape[1], capacity, sense)
    found, spent = [], 0

    for X, F in calls:
        before = {
            tuple(x) + tuple(f) for x, f in zip(archive.X.tolist(), archive.F.tolist())
        }
        archive.offer(F, X)
        after = {
            tuple(x) + tuple(f) for x, f in zip(archive.X.tolist(), archive.F.tolist())
        }
        taken = set()

        for i, (x, f) in enumerate(zip(X.tolist(), F.tolist())):
            key = tuple(x) + tuple(f)

            if key in after and key not in before and key not in taken:
                found.append((spent + i + 1, f))

            taken.add(key)

        spent += len(F)

    return found


def trace_of(tracker):
    names = tracker.trace.dtype.names
    assert names in (("nfe", "best"), ("nfe", "F"))
    assert np.issubdtype(tracker.trace.dtype["nfe"], np.integer)

    return list(zip(*(tracker.trace[name].tolist() for name in names)))


# --- one objective -----------------------------------------------------------


@both_styles
@both_targets
@pytest.mark.parametrize(
    "sense, scores, expected",
    [
        ("min", [5, 7, 3, 3, 1, 2], [(1, 5), (3, 3), (5, 1)]),
        ("max", [1, 0, 4, 4, 6, 2], [(1, 1), (3, 4), (5, 6)]),
        ("min", [5, 5, 5, 5, 5, 5], [(1, 5)]),
        ("min", [NAN, NAN, 5, NAN, 4, NAN], [(3, 5), (5, 4)]),
        ("max", [NAN, 5, NAN, 6, 6, NAN], [(2, 5), (4, 6)]),
        ("min", [NAN] * 6, []),
        ("min", [INF, INF, 7, -INF, -INF, 0], [(1, INF), (3, 7), (4, -INF)]),
        ("max", [-INF, -INF, 7, INF, INF, 0], [(1, -INF), (3, 7), (4, INF)]),
        ("min", [NAN, INF, NAN, INF, 2, 2], [(2, INF), (5, 2)]),
    ],
    ids=[
        "min",
        "max",
        "ties",
        "nan-min",
        "nan-max",
        "all-nan",
        "inf-min",
        "inf-max",
        "nan-and-inf",
    ],
)
def test_scripted_scores(style, vectorized, sense, scores, expected) -> None:
    log = Log(scripted_scores(scores), vectorized)
    tracker = cm.Tracker()

    # Two blocks of three rows.
    random_search(style).solve(log.target, PAIR, 1, 3, sense=sense, history=tracker)

    assert tracker.trace.dtype.names == ("nfe", "best")
    assert trace_of(tracker) == expected
    assert expected == improvements(log.F, sense)


@both_styles
@both_targets
@two_senses
def test_random_run_matches_the_log(style, vectorized, sense) -> None:
    log = Log(sphere, vectorized)
    tracker = cm.Tracker()

    result = random_search(style).solve(
        log.target, PAIR, 20, 30, sense=sense, history=tracker
    )

    expected = improvements(log.F, sense)
    assert len(log.F) == 630
    assert any(nfe % 30 for nfe, _ in expected)  # not only at boundaries
    assert trace_of(tracker) == expected
    assert tracker.trace["best"][-1] == result.fitness == tracker.meta.best

    for nfe, best in zip(tracker.data["nfe"], tracker.data["best"]):
        assert best == [value for at, value in expected if at <= nfe][-1]


@both_styles
@both_targets
def test_block_cut_by_the_budget(style, vectorized) -> None:
    # Improves on every row of the cut block, up to the last one it can pay.
    log = Log(scripted_scores(range(1000, 0, -1)), vectorized)
    tracker = cm.Tracker()

    random_search(style).solve(
        log.target,
        PAIR,
        10,
        100,
        terminator=cm.MaxEvaluation(nfe=250),
        history=tracker,
    )

    assert len(log.F) == 250
    assert trace_of(tracker) == [(n, 1001 - n) for n in range(1, 251)]
    assert tracker.meta.nfe == tracker.data["nfe"][-1] == 250


@both_styles
@both_targets
@two_senses
def test_random_run_cut_by_the_budget(style, vectorized, sense) -> None:
    log = Log(sphere, vectorized)
    tracker = cm.Tracker()

    random_search(style).solve(
        log.target,
        PAIR,
        10,
        100,
        sense=sense,
        terminator=cm.MaxEvaluation(nfe=250),
        history=tracker,
    )

    assert len(log.F) == 250
    assert trace_of(tracker) == improvements(log.F, sense)


@both_styles
@both_targets
def test_every_does_not_thin_the_trace(style, vectorized) -> None:
    log = Log(sphere, vectorized)
    tracker = cm.Tracker(every=100)

    random_search(style).solve(log.target, PAIR, 20, 10, history=tracker)

    assert len(tracker.data) == 2
    assert trace_of(tracker) == improvements(log.F)


@both_styles
@both_targets
def test_single_rows_and_direct_scoring_are_counted(style, vectorized) -> None:
    log = Log(scripted_scores([9, 8, 7, 6, 5, 4]), vectorized)
    tracker = cm.Tracker()

    def init(ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << np.zeros((3, 2))  # 1, 2, 3
        pop.compute[1] << np.ones(2)  # 4

    def step(e, ctx):
        ctx.target.evaluate(np.zeros(2))  # 5
        ctx.target(np.ones(2))  # 6

    make(style, init, step).solve(log.target, PAIR, 1, 3, history=tracker)

    assert trace_of(tracker) == [(n, 10 - n) for n in range(1, 7)]


@both_styles
def test_a_run_that_scores_nothing_has_an_empty_trace(style) -> None:
    tracker = cm.Tracker()

    make(style, lambda ctx: None, lambda e, ctx: None).solve(
        Log(sphere), PAIR, 2, 3, history=tracker
    )

    assert tracker.trace.dtype.names == ("nfe", "best")
    assert len(tracker.trace) == 0


# --- multiobjective ----------------------------------------------------------

POINTS = [
    [(5, 5), (4, 6), (6, 6), (6, 4)],
    [(5, 5), (3, 3), (4, 4), (NAN, 0)],
    [(3, 3), (2, 5), (9, 9), (1, 7)],
    [(1, 7), (0, 9), (0, 9), (9, 9)],
]


@both_styles
@both_targets
def test_scripted_front(style, vectorized) -> None:
    log = Log(two, vectorized)
    tracker = cm.Tracker()

    blocks(style, POINTS).solve(
        log.target,
        cm.Bounds([(0, 9), (0, 9)]),
        3,
        4,
        sense=("min", "min"),
        history=tracker,
    )

    expected = [
        (1, [5, 5]),
        (2, [4, 6]),
        (4, [6, 4]),
        (6, [3, 3]),
        (10, [2, 5]),
        (12, [1, 7]),
        (14, [0, 9]),  # the first of two equal rows
    ]
    assert tracker.trace.dtype.names == ("nfe", "F")
    assert tracker.trace.dtype["F"].shape == (2,)
    assert trace_of(tracker) == expected
    assert expected == entries(log.calls, capacity=4)


@both_styles
@both_targets
def test_scripted_front_with_infinities(style, vectorized) -> None:
    log = Log(
        scripted_scores([(INF, INF), (INF, 0), (NAN, -INF), (-INF, INF)]), vectorized
    )
    tracker = cm.Tracker()

    # One block per row, so plain and vectorized targets archive alike.
    def step(e, ctx):
        cm.PopulationSwarm(ctx.buff).compute[e] << np.zeros(2)

    make(style, lambda ctx: None, step).solve(
        log.target, PAIR, 4, 4, sense=("min", "min"), history=tracker
    )

    assert trace_of(tracker) == [(1, [INF, INF]), (2, [INF, 0]), (4, [-INF, INF])]


@both_styles
@both_targets
def test_a_row_dominated_later_in_its_block_is_not_traced(style, vectorized) -> None:
    """A vectorized block is offered whole; a plain target offers row by row."""
    written = [[(3, 3), (1, 1)]]
    tracker = cm.Tracker()

    def init(ctx):
        cm.PopulationSwarm(ctx.buff).compute << np.array(written[0], dtype=float)

    make(style, init, lambda e, ctx: None).solve(
        Log(two, vectorized).target,
        cm.Bounds([(0, 9), (0, 9)]),
        1,
        2,
        sense=("min", "min"),
        history=tracker,
    )

    if vectorized:
        assert trace_of(tracker) == [(2, [1, 1])]
    else:
        assert trace_of(tracker) == [(1, [3, 3]), (2, [1, 1])]


@both_styles
@both_targets
@pytest.mark.parametrize("score", [two, line], ids=["small-front", "thinned"])
@pytest.mark.parametrize(
    "sense", [("min", "min"), ("min", "max")], ids=["minmin", "minmax"]
)
def test_random_front_matches_the_log(style, vectorized, score, sense) -> None:
    log = Log(score, vectorized)
    tracker = cm.Tracker()

    result = random_search(style).solve(
        log.target, PAIR, 8, 12, sense=sense, history=tracker
    )

    expected = entries(log.calls, 12, sense)
    assert len(log.F) == 108
    assert any(nfe % 12 for nfe, _ in expected)
    assert trace_of(tracker) == expected

    for nfe, F in trace_of(tracker):
        assert log.F[nfe - 1].tolist() == F

    final = [F for _, F in expected]
    assert all(row in final for row in result.fitness.tolist())


@both_styles
@both_targets
def test_front_cut_by_the_budget(style, vectorized) -> None:
    log = Log(two, vectorized)
    tracker = cm.Tracker()

    random_search(style).solve(
        log.target,
        PAIR,
        10,
        100,
        sense=("min", "min"),
        terminator=cm.MaxEvaluation(nfe=250),
        history=tracker,
    )

    assert len(log.F) == 250
    assert trace_of(tracker) == entries(log.calls, capacity=100)
    assert tracker.meta.nfe == 250


@both_styles
def test_multiobjective_events_are_empty(style) -> None:
    tracker = cm.Tracker()

    random_search(style).solve(
        Log(two), PAIR, 2, 5, sense=("min", "min"), history=tracker
    )

    assert set(tracker.events.dtype.names) == {"name", "nfe", "value"}
    assert len(tracker.events) == 0


# --- cost to the run ---------------------------------------------------------


def target_type(style, **kwargs):
    """The class of ``ctx.target`` during a run."""
    seen = []

    def look(ctx):
        seen.append(type(ctx.target))

    make(style, look, lambda e, ctx: look(ctx)).solve(
        Log(two if "sense" in kwargs else sphere), PAIR, 2, 3, **kwargs
    )
    assert len(set(seen)) == 1

    return seen[0]


@both_styles
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"history": False},
        {"history": None},
        {"terminator": cm.MaxEvaluation(100), "callback": lambda record: False},
    ],
    ids=["default", "false", "none", "monitored"],
)
def test_a_run_without_history_uses_the_plain_wrappers(style, extra) -> None:
    assert target_type(style, **extra) is TargetFunction
    assert (
        target_type(style, sense=("min", "min"), **extra)
        is MultiObjectiveTargetFunction
    )


@both_styles
def test_a_tracked_run_keeps_the_wrapper_interface(style) -> None:
    single = target_type(style, history=cm.Tracker())
    several = target_type(style, sense=("min", "min"), history=cm.Tracker())

    assert issubclass(single, TargetFunction)
    assert not issubclass(single, MultiObjectiveTargetFunction)
    assert issubclass(several, MultiObjectiveTargetFunction)


@both_styles
@both_targets
@pytest.mark.parametrize(
    "sense, score",
    [("min", sphere), ("max", sphere), (("min", "max"), two)],
    ids=["min", "max", "multi"],
)
@pytest.mark.parametrize("budget", [None, 250], ids=["epochs", "budget"])
def test_tracking_does_not_change_the_run(
    style, vectorized, sense, score, budget
) -> None:
    def run(history):
        log, seen = Log(score, vectorized), []
        model = random_search(style, seen=seen)
        result = model.solve(
            log.target,
            PAIR,
            5,
            100,
            sense=sense,
            terminator=None if budget is None else cm.MaxEvaluation(budget),
            history=history,
        )

        return result, model.report.nfe, log.F, seen

    plain = run(False)
    tracked = run(cm.Tracker(snapshots="buffer"))

    np.testing.assert_array_equal(plain[0].fitness, tracked[0].fitness)
    np.testing.assert_array_equal(plain[0].solution, tracked[0].solution)
    assert plain[1] == tracked[1] == (budget or 600)
    np.testing.assert_array_equal(plain[2], tracked[2])
    np.testing.assert_array_equal(plain[3], tracked[3])
