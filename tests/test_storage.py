"""Destinations of `cm.Tracker`: files, `cm.Storage` and `cm.history.load` (#57)."""

import contextlib
import csv
import io
import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-5, 5), (-5, 5)])
LINE = cm.Bounds([(-100, 100)])
POP = 4
IMPROVING = [[9, 9, 9, 9], [8, 8, 8, 8], [7, 7, 7, 7]]
FORMATS = ["npz", "jsonl", "csv"]
STREAMED = ["jsonl", "csv"]

both_styles = pytest.mark.parametrize("style", ["declare", "template"])
all_formats = pytest.mark.parametrize("fmt", FORMATS)
objectives = pytest.mark.parametrize("m", [1, 2], ids=["single", "multi"])


class Boom(Exception):
    """A failure of the objective."""


class Counter:
    """Score a solution as its first variable and remember every score."""

    def __init__(self, fail_after=None, error=Boom):
        self.scored = []
        self.fail_after = fail_after
        self.error = error

    def __call__(self, x):
        if self.fail_after is not None and len(self.scored) >= self.fail_after:
            raise self.error("objective failed")

        value = float(x[0])
        self.scored.append(value)

        return value


# --- models ------------------------------------------------------------------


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


def scripted(style, steps=IMPROVING):
    """Model that writes ``steps[0]`` first, then ``steps[e + 1]`` per epoch.

    The last step repeats once the list runs out. ``None`` scores nothing.
    """

    def write(i, ctx):
        values = steps[min(i, len(steps) - 1)]

        if values is not None:
            block = np.tile(np.reshape(values, (-1, 1)), ctx.bounds.ndim)
            cm.PopulationSwarm(ctx.buff).compute << block

    return make(style, lambda ctx: write(0, ctx), lambda e, ctx: write(e + 1, ctx))


def run(tracker, style="template", f=None, steps=IMPROVING, epochs=3, **kwargs):
    """One run of a scripted model, recorded by ``tracker``."""
    model = scripted(style, steps)

    return model.solve(f or Counter(), LINE, epochs, POP, history=tracker, **kwargs)


def sphere(x):
    return float((x**2).sum())


def two(x):
    return np.array([(x**2).sum(), ((x - 2) ** 2).sum()])


def metrics_for(m, hooks):
    """Metrics with a record, a scalar and a per-objective column, and hooks."""

    @cm.metrics
    class Columns:
        mu_f: cm.Record[float]

        @cm.metric
        def width(self, state):
            return len(state.X)

        @cm.metric(per_objective=True)
        def lowest(self, state):
            return state.F.min(axis=0)

    @cm.metrics
    class Hooked:
        mu_f: cm.Record[float]

        @cm.metric
        def width(self, state):
            return len(state.X)

        @cm.metric(per_objective=True)
        def lowest(self, state):
            return state.F.min(axis=0)

        @cm.on_improve
        def improved(self, event):
            return event.nfe

        @cm.on_nfe(5)
        def fifth(self, event):
            return math.nan

        @cm.on_target(*([1e9] * m))
        def solved(self, event):
            return -math.inf

    return Hooked() if hooks else Columns()


def rich(tracker, style="template", m=1, seed=3, **kwargs):
    """A random run that shrinks its population and records ``mu_f``."""

    def write(ctx):
        size = (int(np.count_nonzero(ctx.buff.mask[:])), ctx.bounds.ndim)
        block = ctx.rng.uniform(ctx.bounds.lows, ctx.bounds.ups, size)
        cm.PopulationSwarm(ctx.buff).compute << block

    def step(e, ctx):
        if e == 1:
            cm.PopulationSwarm(ctx.buff).remove(1)
        else:
            if getattr(tracker, "metrics", None) is not None:
                ctx.record(mu_f=e + 0.5)

        write(ctx)

    model = make(style, write, step, seed)

    if m == 2:
        kwargs["sense"] = ("min", "min")

    model.solve(
        sphere if m == 1 else two,
        BOUNDS,
        3,
        POP,
        pop_range=(2, 6),
        history=tracker,
        **kwargs,
    )


# --- files -------------------------------------------------------------------


def memory(fmt):
    return io.StringIO() if fmt in STREAMED else io.BytesIO()


def mode(fmt):
    return {"jsonl": "w", "csv": "w", "npz": "wb", "hdf5": "w+b"}[fmt]


def destination(fmt, file):
    """What `cm.Tracker` takes to write ``fmt`` into ``file``."""
    if fmt == "csv":
        return cm.CSV(file)

    if fmt == "hdf5":
        return cm.HDF5(file)

    return file


def load_path(path, fmt):
    with open(path, "r" if fmt in STREAMED else "rb") as file:
        return cm.history.load(file)


def load_memory(file):
    file.seek(0)

    return cm.history.load(file)


# --- comparisons -------------------------------------------------------------


def same_array(loaded, kept):
    """Equal layout and values; NaN equals NaN."""
    assert loaded.dtype == kept.dtype
    assert loaded.shape == kept.shape

    for name in kept.dtype.names or ():
        np.testing.assert_array_equal(loaded[name], kept[name], err_msg=name)

    if kept.dtype.names is None:
        np.testing.assert_array_equal(loaded, kept)


def normal(value):
    """A meta value with containers and NaN made comparable."""
    if isinstance(value, cm.history.Meta):
        value = vars(value)

    if isinstance(value, dict):
        return {key: normal(item) for key, item in value.items()}

    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()

    if isinstance(value, (list, tuple)):
        return [normal(item) for item in value]

    if isinstance(value, float) and math.isnan(value):
        return "nan"

    return value


def same_run(loaded, tracker, fmt):
    """Everything the format ``fmt`` holds matches the tracker."""
    same_array(loaded.data, tracker.data)
    assert normal(loaded.meta) == normal(tracker.meta)

    if fmt == "csv":
        assert len(loaded.trace) == len(loaded.events) == 0
        assert len(loaded.X) == len(loaded.F) == 0
        assert loaded.mask is None
        assert loaded.front is None
        return

    same_array(loaded.trace, tracker.trace)
    same_array(loaded.events, tracker.events)

    if tracker.front is None:
        assert loaded.front is None
    else:
        same_array(loaded.front.F, tracker.front.F)
        same_array(loaded.front.X, tracker.front.X)

    if tracker.snapshots == "buffer":
        same_array(loaded.X, tracker.X)
        same_array(loaded.F, tracker.F)
        same_array(loaded.mask, tracker.mask)
        return

    assert loaded.mask is None
    assert len(loaded.X) == len(tracker.X)
    assert len(loaded.F) == len(tracker.F)

    for found, kept in zip([*loaded.X, *loaded.F], [*tracker.X, *tracker.F]):
        same_array(found, kept)


def marks(data):
    return list(zip(data["epoch"].tolist(), data["nfe"].tolist()))


# --- the first argument ------------------------------------------------------


def test_storage_names_are_public() -> None:
    assert {"Storage", "CSV", "HDF5"} <= set(cm.__all__)
    assert isinstance(cm.CSV(io.StringIO()), cm.Storage)


def test_file_is_none_in_ram_and_for_a_custom_storage() -> None:
    class Quiet(cm.Storage):
        pass

    assert cm.Tracker().file is None
    assert cm.Tracker(None).file is None
    assert cm.Tracker(target=None).file is None
    assert cm.Tracker(Quiet()).file is None


@all_formats
def test_file_is_the_object_given(fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))

    assert tracker.file is file
    run(tracker)
    assert tracker.file is file


def test_the_first_argument_is_called_target() -> None:
    file = io.StringIO()

    assert cm.Tracker(target=file).file is file


@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_a_path_is_not_a_target(as_str, tmp_path) -> None:
    path = tmp_path / "run.jsonl"

    with pytest.raises(TypeError):
        cm.Tracker(str(path) if as_str else path)

    assert not path.exists()


@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_csv_takes_no_path(as_str, tmp_path) -> None:
    wrapper = cm.CSV
    path = tmp_path / "run.csv"

    with pytest.raises(TypeError):
        wrapper(str(path) if as_str else path)

    assert not path.exists()


def test_an_object_that_cannot_be_written_to_is_not_a_target() -> None:
    recorder = Counter()

    with pytest.raises(TypeError):
        run(cm.Tracker(42), f=recorder)

    assert recorder.scored == []


@both_styles
@pytest.mark.parametrize("in_memory", [True, False], ids=["memory", "disk"])
def test_a_text_file_is_written_as_jsonl(style, in_memory, tmp_path) -> None:
    path = tmp_path / "run.data"  # the suffix plays no part

    with io.StringIO() if in_memory else open(path, "w+") as file:
        run(cm.Tracker(file), style)
        file.seek(0)
        lines = file.read().splitlines()

    assert len(lines) >= 4

    for line in lines:
        json.loads(line)


@both_styles
@pytest.mark.parametrize("in_memory", [True, False], ids=["memory", "disk"])
def test_a_binary_file_is_written_as_npz(style, in_memory, tmp_path) -> None:
    path = tmp_path / "run.data"

    with io.BytesIO() if in_memory else open(path, "w+b") as file:
        run(cm.Tracker(file), style)
        file.seek(0)

        assert file.read(2) == b"PK"


def test_any_other_writable_object_is_written_as_npz() -> None:
    class Sink:
        """Only ``write`` and ``flush``: not seekable, not an `io` class."""

        def __init__(self):
            self.parts = []

        def write(self, data):
            self.parts.append(bytes(data))

            return len(self.parts[-1])

        def flush(self):
            pass

    sink = Sink()
    tracker = cm.Tracker(sink)
    run(tracker)

    assert tracker.file is sink
    loaded = cm.history.load(io.BytesIO(b"".join(sink.parts)))
    same_array(loaded.data, tracker.data)


@both_styles
@all_formats
def test_the_file_is_flushed_and_left_open(style, fmt, tmp_path) -> None:
    path = tmp_path / "run"

    with open(path, mode(fmt)) as file:
        tracker = cm.Tracker(destination(fmt, file))
        run(tracker, style)

        assert not file.closed
        same_run(load_path(path, fmt), tracker, fmt)  # read before the close


@all_formats
@pytest.mark.parametrize("state", ["closed", "read-only"])
@both_styles
def test_a_file_that_cannot_be_written_stops_the_run_early(
    style, fmt, state, tmp_path
) -> None:
    path = tmp_path / "run"
    path.write_text("keep me")
    binary = "" if fmt in STREAMED else "b"
    wrapper = cm.CSV
    recorder = Counter()

    if state == "closed":
        file = memory(fmt)
        file.close()
    else:
        file = open(path, "r" + binary)  # noqa: SIM115

    # `io.UnsupportedOperation` is a ValueError too. Not `with file`: entering
    # a closed file raises by itself.
    with contextlib.closing(file), pytest.raises(ValueError):
        target = wrapper(file) if fmt == "csv" else file
        run(cm.Tracker(target), style, f=recorder)

    assert recorder.scored == []
    assert path.read_text() == "keep me"


@both_styles
@all_formats
def test_one_file_holds_one_run(style, fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    run(tracker, style)
    written = file.getvalue()
    recorder = Counter()

    with pytest.raises(RuntimeError):
        run(tracker, style, f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == written
    assert not file.closed


@all_formats
def test_a_failed_run_also_fills_the_file(fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))

    with pytest.raises(Boom):
        run(tracker, f=Counter(fail_after=2 * POP))

    written = file.getvalue()
    recorder = Counter()

    with pytest.raises(RuntimeError):
        run(tracker, f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == written


def test_a_tracker_without_a_file_can_still_be_reused() -> None:
    tracker = cm.Tracker()

    run(tracker)
    run(tracker, epochs=1)

    assert tracker.data["epoch"].tolist() == [-1, 0]


@pytest.mark.parametrize("snapshots", [True, "buffer"])
def test_jsonl_rejects_snapshots(snapshots) -> None:
    file = io.StringIO()
    recorder = Counter()

    with pytest.raises(ValueError):
        run(cm.Tracker(file, snapshots=snapshots), f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == ""


@pytest.mark.parametrize("snapshots", [True, "buffer"])
def test_csv_rejects_snapshots(snapshots) -> None:
    wrapper = cm.CSV
    file = io.StringIO()
    recorder = Counter()

    with pytest.raises(ValueError):
        run(cm.Tracker(wrapper(file), snapshots=snapshots), f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == ""


def test_csv_rejects_a_class_with_hooks() -> None:
    wrapper = cm.CSV
    metrics = metrics_for(1, hooks=True)
    file = io.StringIO()
    recorder = Counter()

    with pytest.raises(ValueError):
        run(cm.Tracker(wrapper(file), metrics=metrics), f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == ""


# --- round trips -------------------------------------------------------------


@both_styles
@objectives
@all_formats
def test_round_trip(style, m, fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(
        destination(fmt, file), metrics=metrics_for(m, hooks=fmt != "csv")
    )
    rich(tracker, style, m)

    # The run holds what the round trip is meant to cover.
    assert np.isnan(tracker.data["mu_f"]).any()
    assert 2.5 in tracker.data["mu_f"].tolist()
    assert (tracker.front is None) == (m == 1)
    assert bool(len(tracker.events)) == (fmt != "csv")

    loaded = load_memory(file)

    same_run(loaded, tracker, fmt)
    assert loaded.meta.reason == "epochs"
    assert loaded.meta.seed == 3
    assert loaded.meta.nfe == tracker.meta.nfe
    assert loaded.meta.compile_options.parallel is False
    assert not file.closed


@pytest.mark.parametrize("snapshots", [True, "buffer"])
@both_styles
@objectives
def test_snapshots_round_trip_in_npz(style, m, snapshots) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(file, snapshots=snapshots)
    rich(tracker, style, m)

    if snapshots is True:
        assert len({len(x) for x in tracker.X}) > 1  # the population shrank

    same_run(load_memory(file), tracker, "npz")


@pytest.mark.parametrize("snapshots", [False, True, "buffer"])
@objectives
def test_npz_needs_no_pickle(m, snapshots) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(file, snapshots=snapshots, metrics=metrics_for(m, True))
    rich(tracker, m=m, seed=None)
    file.seek(0)

    with np.load(file, allow_pickle=False) as data:
        for name in data.files:
            assert data[name].dtype != object, name


@all_formats
def test_entropy_survives_exactly(fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    rich(tracker, seed=None)
    entropy = load_memory(file).meta.entropy

    assert tracker.meta.entropy.bit_length() > 64
    assert type(entropy) is int
    assert entropy == tracker.meta.entropy
    assert load_memory(file).meta.seed is None


@all_formats
def test_model_arguments_are_read_as_attributes(fmt) -> None:
    @cm.template
    class Tuned:
        f: cm.Argument[float, 0.5]
        n: cm.Argument[int, 3]

        def initialize(self, ctx) -> None:
            pass

        def evolve(self, e, ctx) -> None:
            pass

    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    Tuned(seed=np.int64(7), f=0.25).solve(
        sphere, BOUNDS, np.int64(2), np.int64(POP), history=tracker
    )
    meta = load_memory(file).meta

    assert (meta.arguments.f, meta.arguments.n) == (0.25, 3)
    assert (meta.seed, meta.epochs, meta.pop_size) == (7, 2, POP)
    assert meta.objective == "sphere"


@both_styles
@all_formats
@pytest.mark.parametrize("score", [math.inf, -math.inf])
def test_non_finite_values_round_trip(style, fmt, score) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))

    # Nothing is scored at first, then every score is infinite.
    run(
        tracker,
        style,
        f=lambda x: score,
        steps=[None, [1] * POP],
        epochs=2,
        sense="max",
    )
    loaded = load_memory(file)

    assert math.isnan(loaded.data["best"][0])
    assert loaded.data["best"][-1] == loaded.data["mean"][-1] == score
    assert loaded.meta.best == score
    same_run(loaded, tracker, fmt)


@all_formats
def test_a_stop_reason_round_trips(fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    run(tracker, epochs=10, terminator=cm.MaxEvaluation(10))
    loaded = load_memory(file)

    assert loaded.meta.reason == tracker.meta.reason
    assert "MaxEvaluation" in loaded.meta.reason
    assert loaded.meta.terminator == tracker.meta.terminator


def test_csv_flattens_subarray_columns() -> None:
    file = io.StringIO()
    tracker = cm.Tracker(cm.CSV(file), metrics=metrics_for(2, hooks=False))
    rich(tracker, m=2)
    table = list(csv.reader(io.StringIO(file.getvalue())))
    start = next(i for i, row in enumerate(table) if "nfe" in row)
    names, first = table[start], table[start + 1]

    for name in ("best", "mean", "std", "lowest"):
        assert f"{name}_0" in names and f"{name}_1" in names
        assert name not in names

    assert float(first[names.index("best_1")]) == tracker.data["best"][0, 1]
    assert int(first[names.index("nfe")]) == tracker.data["nfe"][0]


def test_csv_keeps_a_scalar_column_that_looks_flattened() -> None:
    @cm.metrics
    class Numbered:
        @cm.metric
        def level_0(self, state):
            return 1.0

    file = io.StringIO()
    tracker = cm.Tracker(cm.CSV(file), metrics=Numbered())
    run(tracker)

    same_array(load_memory(file).data, tracker.data)


# --- every, keep_last and stopped runs ---------------------------------------


@both_styles
@pytest.mark.parametrize("fmt", STREAMED)
def test_keep_last_does_not_trim_a_streamed_file(style, fmt) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file), every=3, keep_last=1)
    run(tracker, style, epochs=6)

    assert tracker.data["epoch"].tolist() == [5]
    assert load_memory(file).data["epoch"].tolist() == [-1, 2, 5]


@both_styles
def test_keep_last_trims_npz(style) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(file, every=3, keep_last=2, snapshots=True)
    run(tracker, style, epochs=6)
    loaded = load_memory(file)

    assert loaded.data["epoch"].tolist() == [2, 5]
    same_run(loaded, tracker, "npz")


@both_styles
@all_formats
@pytest.mark.parametrize(
    "nfe, expected",
    [
        (2, [(-1, 2)]),
        (8, [(-1, 4), (0, 8)]),
        (10, [(-1, 4), (0, 8), (1, 10)]),
    ],
)
def test_a_budget_stop_is_written_once(style, fmt, nfe, expected) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    run(tracker, style, epochs=10, terminator=cm.MaxEvaluation(nfe))

    assert marks(load_memory(file).data) == expected


@both_styles
@all_formats
@pytest.mark.parametrize(
    "stop, epochs",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
        ({"terminator": cm.MaxEvaluation(12)}, [-1, 1]),
        ({"terminator": cm.MaxEpoch(5)}, [-1, 4]),
    ],
    ids=["terminator", "callback", "boundary-budget", "on-interval"],
)
def test_every_keeps_the_stopping_row(style, fmt, stop, epochs) -> None:
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file), every=5)
    run(tracker, style, epochs=10, **stop)

    assert load_memory(file).data["epoch"].tolist() == epochs


@all_formats
def test_a_function_leaving_early_still_saves(fmt) -> None:
    @cm.declare()
    def leaves(args, epoch, ctx):
        for e in epoch:
            if e == 1:
                break

    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file))
    leaves().solve(sphere, BOUNDS, 3, POP, history=tracker)
    loaded = load_memory(file)

    assert loaded.data["epoch"].tolist() == [-1, 0]
    assert loaded.meta.reason == "returned"


# --- partial and failed runs -------------------------------------------------


@both_styles
@pytest.mark.parametrize("fmt", STREAMED)
def test_streamed_files_are_readable_during_the_run(style, fmt, tmp_path) -> None:
    path = tmp_path / "run"
    lines, seen = [], []

    def peek(record):
        lines.append(len(path.read_text().splitlines()))
        seen.append(load_path(path, fmt))

    with open(path, "w") as file:
        run(cm.Tracker(destination(fmt, file)), style, callback=peek)

    assert [len(loaded.data) for loaded in seen] == [1, 2, 3, 4]
    assert [b - a for a, b in itertools.pairwise(lines)] == [1, 1, 1]

    for loaded in seen:
        assert loaded.meta.reason is None
        assert loaded.meta.epochs == 3
        # Written when the run ends.
        assert len(loaded.trace) == len(loaded.events) == 0


def test_npz_is_written_at_the_end() -> None:
    file = io.BytesIO()
    sizes = []

    run(cm.Tracker(file), callback=lambda record: sizes.append(len(file.getvalue())))

    assert sizes == [0] * 4
    assert file.getvalue()


@both_styles
@all_formats
@pytest.mark.parametrize("error", [Boom, KeyboardInterrupt])
def test_a_failing_run_leaves_a_readable_file(style, fmt, error, tmp_path) -> None:
    path = tmp_path / "run"

    with open(path, mode(fmt)) as file:
        tracker = cm.Tracker(destination(fmt, file))

        with pytest.raises(error):
            run(tracker, style, f=Counter(fail_after=2 * POP, error=error))

        assert not file.closed
        loaded = load_path(path, fmt)

    assert marks(loaded.data) == [(-1, 4), (0, 8)]
    assert loaded.meta.reason is None
    same_run(loaded, tracker, fmt)


# --- load and to_pandas ------------------------------------------------------


@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_load_takes_no_path(as_str, tmp_path) -> None:
    load = cm.history.load
    path = tmp_path / "run.jsonl"

    with open(path, "w") as file:
        run(cm.Tracker(file))

    with pytest.raises(TypeError):
        load(str(path) if as_str else path)


def test_an_empty_text_file_is_a_value_error() -> None:
    load = cm.history.load

    with pytest.raises(ValueError):
        load(io.StringIO())


def flat_columns(data):
    names = []

    for name in data.dtype.names:
        shape = data.dtype[name].shape
        names += [f"{name}_{i}" for i in range(shape[0])] if shape else [name]

    return names


@objectives
@all_formats
def test_to_pandas(m, fmt) -> None:
    pytest.importorskip("pandas")
    file = memory(fmt)
    tracker = cm.Tracker(destination(fmt, file), metrics=metrics_for(m, False))
    rich(tracker, m=m)

    for source in (tracker, load_memory(file)):
        frame = source.to_pandas()

        assert list(frame.columns) == flat_columns(tracker.data)
        assert frame["nfe"].tolist() == tracker.data["nfe"].tolist()
        best = frame["best"] if m == 1 else frame["best_1"]
        kept = tracker.data["best"] if m == 1 else tracker.data["best"][:, 1]
        np.testing.assert_array_equal(best.to_numpy(), kept)


def test_to_pandas_without_pandas(monkeypatch) -> None:
    file = io.StringIO()
    tracker = cm.Tracker(file)
    run(tracker)
    loaded = load_memory(file)
    monkeypatch.setitem(sys.modules, "pandas", None)

    for source in (tracker, loaded):
        with pytest.raises(ImportError):
            source.to_pandas()


def test_files_need_neither_pandas_nor_h5py() -> None:
    code = """
import io, sys
import cmenpy as cm

@cm.declare()
def idle(args, epoch, ctx):
    for _ in epoch:
        pass

targets = [(io.StringIO(), None), (io.BytesIO(), None), (io.StringIO(), cm.CSV)]

for file, wrap in targets:
    tracker = cm.Tracker(file if wrap is None else wrap(file))
    idle().solve(lambda x: 0.0, cm.Bounds([(0, 1)]), 1, 2, history=tracker)
    file.seek(0)
    cm.history.load(file)

assert "pandas" not in sys.modules
assert "h5py" not in sys.modules
"""

    subprocess.run([sys.executable, "-c", code], check=True)


# --- custom storage ----------------------------------------------------------


def spy(log=None):
    """A storage that remembers every call; ``log`` collects their order."""
    log = [] if log is None else log

    class Spy(cm.Storage):
        def __init__(self):
            self.log = log
            self.starts, self.rows, self.finishes = [], [], []

        def start(self, meta, dtype):
            log.append("start")
            self.starts.append((meta, dtype))

        def write(self, row):
            log.append("write")
            self.rows.append(row)

        def finish(self, tracker):
            log.append("finish")
            self.finishes.append((tracker, tracker.meta.reason, len(tracker.data)))

    return Spy()


def table(rows):
    return np.concatenate([np.asarray(row).reshape(1) for row in rows])


@both_styles
def test_every_storage_method_is_optional(style) -> None:
    class Quiet(cm.Storage):
        pass

    tracker = cm.Tracker(Quiet())
    run(tracker, style)

    assert tracker.data["epoch"].tolist() == [-1, 0, 1, 2]


@both_styles
@objectives
def test_a_storage_receives_the_run(style, m) -> None:
    storage = spy()
    tracker = cm.Tracker(storage, metrics=metrics_for(m, hooks=True), snapshots=True)
    rich(tracker, style, m)

    assert storage.log == ["start", *["write"] * 4, "finish"]
    meta, dtype = storage.starts[0]
    assert dtype == tracker.data.dtype
    assert (meta.seed, meta.epochs, meta.reason) == (3, 3, None)
    same_array(table(storage.rows), tracker.data)
    assert storage.finishes == [(tracker, "epochs", 4)]


def test_a_storage_starts_before_any_evaluation() -> None:
    order = []

    def objective(x):
        order.append("score")

        return 0.0

    run(cm.Tracker(spy(order)), f=objective, epochs=1)

    assert order[:2] == ["start", "score"]
    assert order[-1] == "finish"


def test_rows_arrive_one_per_boundary_as_the_run_goes() -> None:
    storage = spy()
    counts = []

    run(
        cm.Tracker(storage),
        callback=lambda record: counts.append(len(storage.rows)),
    )

    assert counts == [1, 2, 3, 4]


@objectives
def test_a_storage_row_is_read_only(m) -> None:
    refused = []

    class Attack(cm.Storage):
        def write(self, row):
            assert row.dtype.names[:2] == ("epoch", "nfe")

            with pytest.raises((ValueError, TypeError)):
                row["nfe"] = 0

            if m > 1:
                with pytest.raises((ValueError, TypeError)):
                    row["best"][0] = 0.0

            refused.append(int(row["nfe"]))

    tracker = cm.Tracker(Attack())
    rich(tracker, m=m)

    assert refused == tracker.data["nfe"].tolist()


@both_styles
def test_every_applies_before_write_and_keep_last_does_not(style) -> None:
    storage = spy()
    tracker = cm.Tracker(storage, every=3, keep_last=1)
    run(tracker, style, epochs=6)

    assert [int(row["epoch"]) for row in storage.rows] == [-1, 2, 5]
    assert tracker.data["epoch"].tolist() == [5]


@both_styles
@pytest.mark.parametrize(
    "stop, epochs",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
        ({"terminator": cm.MaxEvaluation(10)}, [-1, 1]),
        ({"terminator": cm.MaxEpoch(5)}, [-1, 4]),
    ],
    ids=["terminator", "callback", "budget", "on-interval"],
)
def test_a_storage_gets_the_stopping_row_once(style, stop, epochs) -> None:
    storage = spy()
    run(cm.Tracker(storage, every=5), style, epochs=10, **stop)

    assert [int(row["epoch"]) for row in storage.rows] == epochs
    assert len(storage.finishes) == 1


@both_styles
@pytest.mark.parametrize("error", [Boom, KeyboardInterrupt])
def test_finish_is_called_once_when_the_run_raises(style, error) -> None:
    storage = spy()
    tracker = cm.Tracker(storage)

    with pytest.raises(error):
        run(tracker, style, f=Counter(fail_after=2 * POP, error=error))

    assert storage.log == ["start", "write", "write", "finish"]
    assert storage.finishes == [(tracker, None, 2)]


def test_finish_is_called_once_when_write_raises() -> None:
    finished = []

    class Full(cm.Storage):
        def write(self, row):
            raise Boom("full")

        def finish(self, tracker):
            finished.append(tracker)

    tracker = cm.Tracker(Full())

    with pytest.raises(Boom, match="full"):
        run(tracker)

    assert finished == [tracker]


@both_styles
def test_a_storage_can_be_reused(style) -> None:
    storage = spy()
    tracker = cm.Tracker(storage)

    run(tracker, style)
    run(tracker, style, epochs=1)

    assert len(storage.starts) == len(storage.finishes) == 2
    assert [int(row["epoch"]) for row in storage.rows] == [-1, 0, 1, 2, -1, 0]
