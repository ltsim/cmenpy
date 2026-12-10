"""`cm.Tracker`: the recorder, its data, snapshots and run data (#57)."""

import functools
import math
import time
import warnings

import numpy as np
import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-100, 100)])
PAIR = cm.Bounds([(-100, 100), (-100, 100)])
POP = 4
IMPROVING = [[9, 9, 9, 9], [8, 8, 8, 8], [7, 7, 7, 7]]
FIELDS = {
    "epoch",
    "nfe",
    "best",
    "mean",
    "std",
    "pop_size",
    "best_index",
    "front_size",
    "wall_time",
    "elapsed",
    "stall",
    "stall_time",
}

# Blocks of two-objective points, scored as they are (``f(x) = x``).
FRONTS = [
    [(5, 5), (4, 6), (6, 6), (6, 4)],
    [(5, 5), (3, 3), (4, 4), (8, 1)],
    [(8, 8), (9, 9), (7, 7), (8, 8)],
    [(9, 9), (2, 5), (7, 7), (8, 8)],
]

both_styles = pytest.mark.parametrize("style", ["declare", "template"])


def first(x):
    return float(x[0])


def identity(x):
    return np.array(x, dtype=float)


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


def build(style, steps=IMPROVING, delay=0.0, seed=None):
    """Model that writes ``steps[0]`` first, then ``steps[e + 1]`` per epoch.

    The last step repeats once the list runs out. ``None`` scores nothing.
    A step has one value, or one solution row, per active row.
    """

    def write(i, ctx):
        time.sleep(delay)
        values = steps[min(i, len(steps) - 1)]

        if values is None:
            return

        block = np.asarray(values, dtype=float)

        if block.ndim == 1:
            block = np.tile(block[:, None], ctx.bounds.ndim)

        cm.PopulationSwarm(ctx.buff).compute << block

    return make(
        style,
        lambda ctx: write(0, ctx),
        lambda e, ctx: write(e + 1, ctx),
        seed,
    )


def random_search(style, seed=None, seen=None):
    """Draws every row from ``ctx.rng``; ``seen`` collects the buffer per epoch."""

    def write(ctx):
        size = (int(np.count_nonzero(ctx.buff.mask[:])), ctx.bounds.ndim)
        block = ctx.rng.uniform(ctx.bounds.lows, ctx.bounds.ups, size)
        cm.PopulationSwarm(ctx.buff).compute << block

        if seen is not None:
            seen.append(ctx.buff.raw.copy())

    return make(style, write, lambda e, ctx: write(ctx), seed)


def solve(model, f=first, bounds=BOUNDS, epochs=3, pop_size=POP, **kwargs):
    return model.solve(f, bounds, epochs, pop_size, **kwargs)


def multi(model, f=identity, sense=("min", "min"), **kwargs):
    return solve(model, f, PAIR, sense=sense, **kwargs)


def column(data, name):
    return data[name].tolist()


# --- history= ----------------------------------------------------------------


@both_styles
def test_model_history_is_the_tracker_of_the_run(style) -> None:
    tracker = cm.Tracker()
    model = build(style)

    solve(model, history=tracker)

    assert model.history is tracker
    assert "Tracker" in cm.__all__


@both_styles
def test_history_true_builds_a_tracker(style) -> None:
    model = build(style)

    solve(model, history=True)

    assert isinstance(model.history, cm.Tracker)
    assert column(model.history.data, "epoch") == [-1, 0, 1, 2]


@both_styles
@pytest.mark.parametrize("history", [False, None])
def test_history_can_be_switched_off(style, history) -> None:
    Tracker = cm.Tracker
    model = build(style)

    solve(model, history=history)

    assert not isinstance(model.history, Tracker)


@both_styles
@pytest.mark.parametrize("suffix", [".npz", ".jsonl", ".csv", ".txt"])
@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_paths_are_rejected_before_scoring(style, suffix, as_str, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    scored = []

    with pytest.raises(TypeError, match="Tracker"):
        solve(build(style), scored.append, history=str(path) if as_str else path)

    assert scored == []
    assert not path.exists()


def test_the_old_history_classes_are_gone() -> None:
    assert not hasattr(cm.history, "History")
    assert not hasattr(cm.history, "NPZ")


@both_styles
def test_a_tracker_in_ram_writes_nothing(style, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    solve(build(style), history=cm.Tracker(None, snapshots="buffer"))

    assert list(tmp_path.iterdir()) == []


@both_styles
def test_a_reused_tracker_starts_fresh(style) -> None:
    tracker = cm.Tracker(snapshots=True)

    multi(build(style, FRONTS), history=tracker)
    assert tracker.front is not None

    solve(build(style), epochs=1, history=tracker)

    assert column(tracker.data, "epoch") == [-1, 0]
    assert column(tracker.data, "best") == [9, 8]
    assert column(tracker.data, "stall") == [0, 0]
    assert tracker.data.dtype["best"].shape == ()
    assert tracker.trace.dtype.names == ("nfe", "best")
    assert column(tracker.trace, "nfe") == [1, 5]
    assert len(tracker.X) == len(tracker.F) == 2
    assert tracker.front is None
    assert tracker.meta.epochs == 1


# --- data --------------------------------------------------------------------


@both_styles
def test_data_has_one_row_per_boundary(style) -> None:
    seen = []
    tracker = cm.Tracker()

    solve(build(style, delay=0.01), history=tracker, callback=seen.append)

    data = tracker.data
    assert isinstance(data, np.ndarray)
    assert set(data.dtype.names) == FIELDS
    assert data.shape == (4,)
    assert column(data, "epoch") == [-1, 0, 1, 2]
    assert column(data, "nfe") == [4, 8, 12, 16]
    assert column(data, "best") == [9, 8, 7, 7]
    assert column(data, "mean") == [9, 8, 7, 7]
    assert column(data, "std") == [0, 0, 0, 0]
    assert column(data, "pop_size") == [4, 4, 4, 4]
    assert column(data, "front_size") == [0, 0, 0, 0]
    assert column(data, "stall") == [0, 0, 0, 1]
    assert data["wall_time"][0] == 0.0
    assert all(data["wall_time"][1:] >= 0.005)
    assert column(data, "elapsed") == sorted(column(data, "elapsed"))

    for name in ("epoch", "nfe", "pop_size", "best_index", "front_size", "stall"):
        assert np.issubdtype(data.dtype[name], np.integer), name

    # The callback still receives `EpochRecord` s with the same values.
    for name in ("epoch", "nfe", "best", "mean", "std", "stall", "wall_time"):
        assert column(data, name) == [getattr(record, name) for record in seen]


@both_styles
@pytest.mark.parametrize("sense", ["min", "max"])
def test_statistics_and_best_index_of_the_active_rows(style, sense) -> None:
    steps = [[5, 9, 1, 3], [7, 2, 8, 6], [4, 4, 10, 0]]
    tracker = cm.Tracker()

    solve(build(style, steps), epochs=2, sense=sense, history=tracker)

    pick = np.argmin if sense == "min" else np.argmax
    running = np.minimum if sense == "min" else np.maximum
    data = tracker.data
    assert column(data, "best_index") == [int(pick(values)) for values in steps]
    assert (
        column(data, "best")
        == running.accumulate([running.reduce(values) for values in steps]).tolist()
    )
    np.testing.assert_allclose(data["mean"], [np.mean(v) for v in steps])
    np.testing.assert_allclose(data["std"], [np.std(v) for v in steps])


@both_styles
def test_best_index_is_a_buffer_row_when_the_population_shrinks(style) -> None:
    def init(ctx):
        cm.PopulationSwarm(ctx.buff).compute << np.array([[1.0], [5.0], [3.0]])

    def step(e, ctx):
        cm.PopulationSwarm(ctx.buff).remove(0)

    tracker = cm.Tracker()

    solve(
        make(style, init, step),
        epochs=1,
        pop_size=3,
        pop_range=(2, 5),
        history=tracker,
    )

    assert column(tracker.data, "pop_size") == [3, 2]
    assert column(tracker.data, "best_index") == [0, 2]
    assert column(tracker.data, "best") == [1, 1]  # best ever scored
    assert column(tracker.data, "mean") == [3, 4]


@both_styles
def test_nothing_scored_gives_nan_without_warnings(style) -> None:
    tracker = cm.Tracker()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(build(style, [None]), epochs=1, history=tracker)

    for name in ("best", "mean", "std"):
        assert np.isnan(tracker.data[name]).all(), name


@both_styles
@pytest.mark.parametrize("score", [math.inf, -math.inf])
def test_infinite_fitness_raises_no_warning(style, score) -> None:
    tracker = cm.Tracker()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(build(style), lambda x: score, epochs=1, history=tracker)

    assert column(tracker.data, "best") == [score, score]
    assert np.isnan(tracker.data["std"]).all()


@both_styles
def test_events_are_empty_without_hooks(style) -> None:
    tracker = cm.Tracker()

    solve(build(style), history=tracker)

    assert set(tracker.events.dtype.names) == {"name", "nfe", "value"}
    assert len(tracker.events) == 0


def test_declare_function_leaving_early_keeps_its_boundaries() -> None:
    @cm.declare()
    def leaves(args, epoch, ctx):
        for e in epoch:
            if e == 1:
                break

    tracker = cm.Tracker()
    model = leaves()

    solve(model, history=tracker)

    assert column(tracker.data, "epoch") == [-1, 0]
    assert tracker.meta.reason == model.report.reason == "returned"


# --- every, keep_last --------------------------------------------------------


@both_styles
@pytest.mark.parametrize(
    "every, keep_last, epochs, kept",
    [
        (3, None, 6, [-1, 2, 5]),
        (3, None, 5, [-1, 2, 4]),  # the last epoch is always kept
        (100, None, 5, [-1, 4]),
        (1, 2, 6, [4, 5]),
        (3, 2, 6, [2, 5]),
        (3, 2, 5, [2, 4]),
        (1, 100, 3, [-1, 0, 1, 2]),
        (np.int64(2), np.int32(2), 6, [3, 5]),
    ],
)
def test_every_and_keep_last(style, every, keep_last, epochs, kept) -> None:
    full = cm.Tracker()
    trimmed = cm.Tracker(every=every, keep_last=keep_last)

    solve(build(style), epochs=epochs, history=full)
    solve(build(style), epochs=epochs, history=trimmed)

    assert column(trimmed.data, "epoch") == kept
    rows = np.isin(full.data["epoch"], kept)

    # The skipped boundaries still count towards `stall`.
    for name in ("nfe", "best", "mean", "best_index", "stall"):
        assert column(trimmed.data, name) == full.data[name][rows].tolist(), name


@both_styles
@pytest.mark.parametrize(
    "stop, kept",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
        ({"callback": lambda record: record.epoch == -1}, [-1]),
        ({"terminator": cm.MaxEvaluation(12)}, [-1, 1]),
        ({"terminator": cm.MaxEvaluation(14)}, [-1, 2]),  # cut inside an epoch
        ({"terminator": cm.MaxEpoch(5)}, [-1, 4]),  # on the interval: once
    ],
    ids=["terminator", "callback", "initial", "boundary-budget", "cut", "interval"],
)
def test_every_keeps_the_stopping_row(style, stop, kept) -> None:
    tracker = cm.Tracker(every=5)

    solve(build(style), epochs=10, history=tracker, **stop)

    assert column(tracker.data, "epoch") == kept


@both_styles
@pytest.mark.parametrize(
    "nfe, expected",
    [
        (2, [(-1, 2)]),
        (8, [(-1, 4), (0, 8)]),  # met on a boundary: no extra row
        (10, [(-1, 4), (0, 8), (1, 10)]),
    ],
)
def test_budget_stop_ends_with_one_row_at_the_budget(style, nfe, expected) -> None:
    tracker = cm.Tracker()

    solve(build(style), epochs=10, terminator=cm.MaxEvaluation(nfe), history=tracker)

    assert tracker.data[["epoch", "nfe"]].tolist() == expected


@pytest.mark.parametrize("name", ["every", "keep_last"])
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.0, 2.5, True, False, "2", np.float64(2), np.bool_(True), np.int64(0)],
    ids=repr,
)
def test_every_and_keep_last_need_a_positive_integer(name, value) -> None:
    Tracker = cm.Tracker

    with pytest.raises((TypeError, ValueError)):
        Tracker(**{name: value})


def test_every_cannot_be_none() -> None:
    Tracker = cm.Tracker

    with pytest.raises((TypeError, ValueError)):
        Tracker(every=None)


def test_only_the_storage_is_positional() -> None:
    Tracker = cm.Tracker

    with pytest.raises(TypeError):
        Tracker(None, None)


# --- snapshots ---------------------------------------------------------------


@both_styles
def test_no_snapshots_by_default(style) -> None:
    tracker = cm.Tracker()

    solve(build(style), history=tracker)

    assert tracker.X == [] and tracker.F == []
    assert tracker.mask is None


def churn(style, states):
    """Three of five rows; epoch 0 removes row 1, epochs 1 and 2 insert two rows.

    ``states`` collects ``(raw, mask)`` at each boundary.
    """

    def save(ctx):
        states.append((ctx.buff.raw.copy(), ctx.buff.mask[:].copy()))

    def init(ctx):
        cm.PopulationSwarm(ctx.buff).compute << np.array([[9, 9], [8, 8], [7, 7]])
        save(ctx)

    def step(e, ctx):
        pop = cm.PopulationSwarm(ctx.buff)

        if e == 0:
            pop.remove(1)
        else:
            pop.insert(np.full(ctx.bounds.ndim, float(e)))

        save(ctx)

    return make(style, init, step)


@both_styles
@pytest.mark.parametrize("keep_last", [None, 2])
def test_snapshots_hold_the_active_rows(style, keep_last) -> None:
    states = []
    tracker = cm.Tracker(snapshots=True, keep_last=keep_last)

    solve(
        churn(style, states),
        bounds=PAIR,
        pop_size=3,
        pop_range=(2, 5),
        history=tracker,
    )

    states = states[-(keep_last or len(states)) :]
    assert isinstance(tracker.X, list) and isinstance(tracker.F, list)
    assert len(tracker.data) == len(tracker.X) == len(tracker.F) == len(states)
    assert column(tracker.data, "pop_size") == [len(x) for x in tracker.X]

    for X, F, (raw, mask) in zip(tracker.X, tracker.F, states):
        np.testing.assert_array_equal(X, raw[mask, 1:])
        np.testing.assert_array_equal(F, raw[mask, 0])


@both_styles
@pytest.mark.parametrize("every, keep_last", [(1, None), (2, None), (1, 2)])
def test_buffer_snapshots_hold_every_row_and_the_mask(style, every, keep_last) -> None:
    states = []
    tracker = cm.Tracker(snapshots="buffer", every=every, keep_last=keep_last)

    solve(
        churn(style, states),
        bounds=PAIR,
        pop_size=3,
        pop_range=(2, 5),
        history=tracker,
    )

    kept = tracker.data["epoch"] + 1  # position of the boundary in `states`
    k = len(kept)
    assert tracker.X.shape == (k, 5, 2)
    assert tracker.F.shape == (k, 5)
    assert tracker.mask.shape == (k, 5)
    assert tracker.mask.dtype == bool

    for i, boundary in enumerate(kept):
        raw, mask = states[boundary]
        np.testing.assert_array_equal(tracker.X[i], raw[:, 1:])
        np.testing.assert_array_equal(tracker.F[i], raw[:, 0])
        np.testing.assert_array_equal(tracker.mask[i], mask)
        assert tracker.mask[i].sum() == tracker.data["pop_size"][i]
        row = tracker.data["best_index"][i]
        assert tracker.F[i][row] == np.nanmin(tracker.F[i][mask])


@pytest.mark.parametrize("value", ["rows", "active", "Buffer", 2], ids=repr)
def test_unknown_snapshot_modes_are_rejected(value) -> None:
    Tracker = cm.Tracker

    with pytest.raises((TypeError, ValueError)):
        Tracker(snapshots=value)


# --- multiobjective ----------------------------------------------------------


@both_styles
@pytest.mark.parametrize("vectorized", [False, True])
def test_multiobjective_statistics_per_objective(style, vectorized) -> None:
    f = cm.vectorized_target(identity) if vectorized else identity
    tracker = cm.Tracker()

    multi(build(style, FRONTS), f, history=tracker)

    data = tracker.data
    assert set(data.dtype.names) == FIELDS

    for name in ("best", "mean", "std"):
        assert data.dtype[name].shape == (2,), name
        assert data[name].shape == (4, 2), name

    # The ideal point covers every scored row, also the overwritten ones.
    assert column(data, "best") == [[4, 4], [3, 1], [3, 1], [2, 1]]
    np.testing.assert_allclose(data["mean"], [np.mean(b, axis=0) for b in FRONTS])
    np.testing.assert_allclose(data["std"], [np.std(b, axis=0) for b in FRONTS])
    assert column(data, "best_index") == [-1] * 4
    # (5,5) (4,6) (6,4) -> (3,3) (8,1) -> unchanged -> and (2,5).
    assert column(data, "front_size") == [3, 2, 2, 3]
    assert column(data, "stall") == [0, 0, 1, 0]


@both_styles
def test_multiobjective_statistics_follow_the_sense(style) -> None:
    tracker = cm.Tracker()

    multi(build(style, FRONTS), sense=("min", "max"), history=tracker)

    assert column(tracker.data, "best") == [[4, 6], [3, 6], [3, 9], [2, 9]]
    np.testing.assert_allclose(tracker.data["mean"][0], np.mean(FRONTS[0], axis=0))


@both_styles
def test_multiobjective_nothing_scored_raises_no_warning(style) -> None:
    tracker = cm.Tracker()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi(build(style, [None]), epochs=1, history=tracker)

    for name in ("best", "mean", "std"):
        assert tracker.data[name].shape == (2, 2), name
        assert np.isnan(tracker.data[name]).all(), name

    assert column(tracker.data, "front_size") == [0, 0]
    assert tracker.front.F.shape == (0, 2)
    assert tracker.front.X.shape == (0, 2)


@both_styles
def test_multiobjective_snapshots(style) -> None:
    active = cm.Tracker(snapshots=True)
    full = cm.Tracker(snapshots="buffer")

    multi(build(style, FRONTS), history=active, pop_range=(4, 6))
    multi(build(style, FRONTS), history=full, pop_range=(4, 6))

    assert full.X.shape == (4, 6, 2)
    assert full.F.shape == (4, 6, 2)
    assert full.mask.shape == (4, 6)

    for i, block in enumerate(FRONTS):
        np.testing.assert_array_equal(active.X[i], block)
        np.testing.assert_array_equal(active.F[i], block)
        np.testing.assert_array_equal(full.F[i][full.mask[i]], block)
        assert np.isnan(full.F[i][~full.mask[i]]).all()


@both_styles
def test_front_is_the_final_archive(style) -> None:
    tracker = cm.Tracker(every=100, keep_last=1)

    result = multi(build(style, FRONTS), history=tracker)

    assert tracker.front.F.shape == tracker.front.X.shape == (3, 2)
    np.testing.assert_array_equal(tracker.front.F, result.fitness)
    np.testing.assert_array_equal(tracker.front.X, result.solution)
    assert sorted(tracker.front.F.tolist()) == [[2, 5], [3, 3], [8, 1]]


@both_styles
def test_front_keeps_the_stored_undecoded_rows(style) -> None:
    space = cm.permutations(4)
    tracker = cm.Tracker()

    def ends(order):
        return np.array([order[0], order[-1]], dtype=float)

    result = random_search(style, seed=1).solve(
        ends,
        epochs=3,
        pop_size=8,
        sense=("min", "max"),
        space=space,
        history=tracker,
    )

    assert tracker.front.X.dtype == float
    assert tracker.front.X.shape == (len(result.fitness), space.bounds.ndim)
    np.testing.assert_array_equal(tracker.front.F, result.fitness)
    np.testing.assert_array_equal(space.decode(tracker.front.X), result.solution)
    np.testing.assert_array_equal(space.correct(tracker.front.X), tracker.front.X)
    assert not np.array_equal(tracker.front.X, result.solution)


@both_styles
def test_one_objective_has_no_front(style) -> None:
    tracker = cm.Tracker()

    solve(build(style), history=tracker)

    assert tracker.front is None


# --- run data ----------------------------------------------------------------


@both_styles
def test_meta_describes_the_run(style) -> None:
    tracker = cm.Tracker()
    model = build(style, seed=3)

    result = model.solve(
        first,
        cm.Bounds([(-100, 100), (-5, 50)]),
        2,
        POP,
        (2, 6),
        sense="max",
        history=tracker,
    )

    meta = tracker.meta
    assert meta.schema == 2
    assert meta.version == cm.__version__
    assert meta.alias == model.alias
    assert meta.seed == 3
    assert meta.entropy is None
    assert meta.objective == "first"
    assert meta.sense == "max"
    assert np.asarray(meta.bounds).tolist() == [[-100, 100], [-5, 50]]
    assert meta.epochs == 2
    assert meta.pop_size == POP
    assert tuple(meta.pop_range) == (2, 6)
    assert meta.terminator is None
    assert meta.reason == model.report.reason == "epochs"
    assert meta.nfe == model.report.nfe == 12
    assert meta.best == result.fitness == 9


@both_styles
def test_meta_final_best_and_its_row(style) -> None:
    steps = [[5, 9, 3, 4], [5, 9, 3, 1]]
    tracker = cm.Tracker()

    result = solve(build(style, steps), history=tracker)

    assert tracker.meta.best == result.fitness == 1
    assert tracker.meta.best_index == tracker.data["best_index"][-1] == 3


@both_styles
@pytest.mark.parametrize(
    "terminator, nfe",
    [(cm.MaxEvaluation(nfe=10), 10), (cm.MaxEpoch(2), 12)],
    ids=["budget", "epoch"],
)
def test_meta_says_how_the_run_stopped(style, terminator, nfe) -> None:
    tracker = cm.Tracker()
    model = build(style)

    solve(model, epochs=10, terminator=terminator, history=tracker)

    assert tracker.meta.terminator == repr(terminator)
    assert tracker.meta.reason == model.report.reason == repr(terminator)
    assert tracker.meta.nfe == model.report.nfe == nfe


@both_styles
def test_meta_of_a_callback_stop(style) -> None:
    tracker = cm.Tracker()

    solve(build(style), history=tracker, callback=lambda record: True)

    assert tracker.meta.reason == "callback"
    assert tracker.meta.terminator is None


@both_styles
def test_meta_of_a_multiobjective_run(style) -> None:
    tracker = cm.Tracker()

    multi(build(style, FRONTS), sense=("min", "max"), history=tracker)

    assert tuple(tracker.meta.sense) == ("min", "max")
    assert tracker.meta.objective == "identity"
    assert tracker.meta.nfe == 16


def test_meta_accepts_numpy_values() -> None:
    tracker = cm.Tracker()

    solve(
        build("template", seed=np.int64(3)),
        epochs=np.int64(2),
        pop_size=np.int64(POP),
        history=tracker,
    )

    meta = tracker.meta
    assert (meta.seed, meta.epochs, meta.pop_size) == (3, 2, POP)


def block_sum(x):
    return np.sum(x, axis=1)


def shifted(x, shift):
    return float(x[0] + shift)


class Offset:
    def __call__(self, x):
        return float(x[0])


@pytest.mark.parametrize(
    "target, name",
    [
        (first, "first"),
        (cm.vectorized_target(block_sum), "block_sum"),
        (functools.partial(shifted, shift=1), "shifted"),
        (functools.partial(functools.partial(shifted), shift=1), "shifted"),
        (cm.vectorized_target(functools.partial(block_sum)), "block_sum"),
        (Offset(), "Offset"),
        (cm.vectorized_target(lambda x: x[:, 0]), "<lambda>"),
    ],
    ids=[
        "function",
        "vectorized",
        "partial",
        "nested-partial",
        "vectorized-partial",
        "object",
        "lambda",
    ],
)
def test_meta_takes_the_objective_name(target, name) -> None:
    tracker = cm.Tracker()

    solve(build("template"), target, history=tracker)

    assert tracker.meta.objective == name


@both_styles
def test_meta_arguments(style) -> None:
    if style == "declare":

        @cm.declare(
            step=cm.Argument[int, (0, 10), 2],
            rate=cm.Argument[float, 0.5],
        )
        def algorithm(args, epoch, ctx):
            for _ in epoch:
                pass

    else:

        @cm.template
        class algorithm:
            step: cm.Argument[int, (0, 10), 2]
            rate: cm.Argument[float, 0.5]

            def initialize(self, ctx) -> None: ...

            def evolve(self, e, ctx) -> None: ...

    tracker = cm.Tracker()

    solve(algorithm(step=7), history=tracker)

    assert tracker.meta.arguments.step == 7
    assert tracker.meta.arguments.rate == 0.5

    with pytest.raises(TypeError):
        tracker.meta.arguments["step"]

    with pytest.raises((AttributeError, TypeError)):
        tracker.meta.arguments.step = 1


def test_meta_compile_options() -> None:
    @cm.template
    class Plain:
        def initialize(self, ctx) -> None: ...

        def evolve(self, e, ctx) -> None: ...

    tracker = cm.Tracker()

    solve(Plain(numba=False, fastmath=True), history=tracker)

    options = tracker.meta.compile_options
    assert options.numba is False
    assert options.fastmath is True
    assert options.parallel is False
    assert options.cache is False


@both_styles
def test_meta_is_read_only_and_has_no_keys(style) -> None:
    tracker = cm.Tracker()

    solve(build(style, seed=3), history=tracker)

    with pytest.raises(TypeError):
        tracker.meta["seed"]

    with pytest.raises((AttributeError, TypeError)):
        tracker.meta.seed = 4

    with pytest.raises((AttributeError, TypeError)):
        del tracker.meta.seed

    assert tracker.meta.seed == 3


@both_styles
def test_entropy_reproduces_an_unseeded_run(style) -> None:
    tracker, again = cm.Tracker(), cm.Tracker()
    states, replay, other = [], [], []

    original = solve(random_search(style, seen=states), history=tracker)

    assert tracker.meta.seed is None
    assert isinstance(tracker.meta.entropy, int)

    seed = tracker.meta.entropy
    repeated = solve(random_search(style, seed=seed, seen=replay), history=again)

    np.testing.assert_array_equal(states, replay)
    assert original.fitness == repeated.fitness
    np.testing.assert_array_equal(original.solution, repeated.solution)
    assert again.meta.seed == seed
    assert again.meta.entropy is None

    # Entropy is drawn afresh by every unseeded run.
    solve(random_search(style, seen=other), history=tracker)
    assert tracker.meta.entropy != seed
    assert not np.array_equal(states, other)


# --- deprecated debug recording ----------------------------------------------


@both_styles
def test_debug_is_deprecated_and_still_records(style) -> None:
    model = build(style)

    with pytest.warns(DeprecationWarning, match="debug"):
        solve(model, epochs=2, debug=True)

    with pytest.warns(DeprecationWarning, match="tracker"):
        records = model.tracker

    assert [(h.epoch, h.nfe) for h in records] == [(-1, 4), (0, 8), (1, 12)]
    assert records[0].all[:, 0].tolist() == [9, 9, 9, 9]


@both_styles
def test_reading_model_tracker_is_deprecated(style) -> None:
    model = build(style)

    with pytest.warns(DeprecationWarning, match="tracker"):
        assert model.tracker == []

    solve(model, history=True)

    with pytest.warns(DeprecationWarning, match="tracker"):
        assert model.tracker == []  # `history` is not `debug`


@both_styles
def test_a_tracked_run_raises_no_deprecation(style) -> None:
    model = build(style)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        solve(model, history=cm.Tracker(snapshots=True))
        assert len(model.history.data) == 4
        solve(model)
