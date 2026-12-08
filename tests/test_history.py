"""Run history: records in RAM and in jsonl/csv/npz files (#35)."""

import dataclasses
import importlib.util
import json
import math
import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-100, 100)])
POP = 4
IMPROVING = [[9, 9, 9, 9], [8, 8, 8, 8], [7, 7, 7, 7]]
FORMATS = [".jsonl", ".csv", ".npz"]
FIELDS = [
    field.name for field in dataclasses.fields(cm.EpochRecord) if field.name != "ideal"
]
TIMES = {"wall_time", "elapsed", "stall_time"}

both_styles = pytest.mark.parametrize("style", ["declare", "template"])
all_formats = pytest.mark.parametrize("suffix", FORMATS)


class Recorder:
    """Score a solution as its first variable and remember every score."""

    def __init__(self):
        self.scored = []

    def __call__(self, x):
        value = float(x[0])
        self.scored.append(value)

        return value


def build(style, steps=IMPROVING, delay=0.0, seed=None):
    """Model that writes ``steps[0]`` first, then ``steps[e + 1]`` per epoch.

    The last step repeats once the list runs out. ``None`` scores nothing.
    Each step has one value per active row.
    """

    def write(i, ctx):
        time.sleep(delay)
        values = steps[min(i, len(steps) - 1)]

        if values is not None:
            block = np.tile(np.reshape(values, (-1, 1)), ctx.bounds.ndim)
            cm.PopulationSwarm(ctx.buff).compute << block

    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            write(0, ctx)

            for e in epoch:
                write(e + 1, ctx)

        return scripted(seed=seed)

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            write(0, ctx)

        def evolve(self, e, ctx) -> None:
            write(e + 1, ctx)

    return Scripted(seed=seed)


def solve(model, f=None, epochs=3, pop_size=POP, **kwargs):
    return model.solve(f or Recorder(), BOUNDS, epochs, pop_size, **kwargs)


def rows(records, skip=()):
    """Records as comparable tuples; NaN compares equal to NaN."""
    return [
        tuple(
            "nan" if math.isnan(value) else value
            for name, value in dataclasses.asdict(record).items()
            if name not in skip and name != "ideal"
        )
        for record in records
    ]


def marks(records):
    return [(record.epoch, record.nfe) for record in records]


def header(path):
    """The metadata exactly as stored in the file."""
    if path.suffix == ".npz":
        with np.load(path) as data:
            return json.loads(str(data["meta"]))

    first = path.read_text().splitlines()[0]

    if path.suffix == ".csv":
        assert first.startswith("# ")
        first = first[2:]

    return json.loads(first)


# --- unused ------------------------------------------------------------------


@both_styles
def test_nothing_is_recorded_or_written_by_default(
    style, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    model = build(style)
    assert model.history == []

    solve(model)

    assert model.history == []
    assert list(tmp_path.iterdir()) == []


@both_styles
def test_recording_does_not_change_the_run(style) -> None:
    plain, recorded = Recorder(), Recorder()
    model, other = build(style), build(style)

    first = solve(model, plain)
    second = solve(other, recorded, history=True)

    assert plain.scored == recorded.scored
    assert first[0] == second[0]
    assert model.report.nfe == other.report.nfe
    assert model.report.reason == other.report.reason == "epochs"
    assert other.tracker == []  # `history` is not `debug`


# --- records in RAM ----------------------------------------------------------


@both_styles
def test_history_true_records_every_boundary(style) -> None:
    seen = []
    model = build(style, delay=0.01)

    solve(model, history=True, callback=seen.append)

    records = model.history
    assert all(isinstance(record, cm.EpochRecord) for record in records)
    assert rows(records) == rows(seen)
    assert [(r.epoch, r.nfe, r.best, r.mean, r.std, r.pop_size) for r in records] == [
        (-1, 4, 9.0, 9.0, 0.0, 4),
        (0, 8, 8.0, 8.0, 0.0, 4),
        (1, 12, 7.0, 7.0, 0.0, 4),
        (2, 16, 7.0, 7.0, 0.0, 4),
    ]
    assert [r.stall for r in records] == [0, 0, 0, 1]
    assert records[0].wall_time == 0.0
    assert all(r.wall_time >= 0.005 for r in records[1:])
    assert [r.elapsed for r in records] == sorted(r.elapsed for r in records)


@both_styles
def test_each_run_starts_an_empty_history(style, tmp_path) -> None:
    keeper = cm.history.History(path=tmp_path / "run.jsonl")
    model = build(style)

    for _ in range(2):
        solve(model, history=keeper)

        assert [r.epoch for r in model.history] == [-1, 0, 1, 2]

    assert len(cm.history.load(tmp_path / "run.jsonl").records) == 4

    solve(model)

    assert model.history == []


@both_styles
@pytest.mark.parametrize(
    "sense, values, best",
    [
        ("min", [9, 3, 5, 8], [9, 3, 3, 3]),
        ("max", [1, 7, 5, 2], [1, 7, 7, 7]),
    ],
)
def test_best_is_the_best_ever_scored(style, sense, values, best) -> None:
    model = build(style, [[value] * POP for value in values])

    solve(model, sense=sense, history=True)

    assert [r.best for r in model.history] == best
    assert [r.mean for r in model.history] == values


# --- files -------------------------------------------------------------------


@both_styles
@all_formats
@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_file_round_trip(style, suffix, as_str, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    destination = str(path) if as_str else path
    model = build(style)

    solve(model, history=destination)
    run = cm.history.load(destination)

    assert marks(model.history) == [(-1, 4), (0, 8), (1, 12), (2, 16)]
    assert rows(run.records) == rows(model.history)  # floats are exact
    assert run.X == [] and run.F == []

    for record in run.records:
        for name in ("epoch", "nfe", "pop_size", "stall"):
            assert isinstance(getattr(record, name), int), name

    for name in FIELDS:
        column = run.column(name)
        assert isinstance(column, np.ndarray)
        assert column.tolist() == [getattr(r, name) for r in model.history]


@both_styles
@all_formats
def test_header_describes_the_run(style, suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    model = build(style, seed=3)

    model.solve(
        Recorder(),
        cm.Bounds([(-100, 100), (-5, 50)]),
        2,
        POP,
        (2, 6),
        sense="max",
        history=path,
    )

    meta = cm.history.load(path).meta
    assert meta == header(path)
    assert cm.__version__ in meta.values()
    expected = {
        "schema": 1,
        "alias": model.alias,
        "seed": 3,
        "sense": "max",
        "bounds": [[-100, 100], [-5, 50]],
        "epochs": 2,
        "pop_size": POP,
        "pop_range": [2, 6],
    }
    assert {key: meta[key] for key in expected} == expected


@both_styles
@all_formats
@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # std of infinities
def test_non_finite_values_round_trip(style, suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    # Nothing is scored at first, then every score is infinite.
    model = build(style, [None, [1] * POP])

    solve(model, lambda x: math.inf, epochs=2, sense="max", history=path)
    records = cm.history.load(path).records

    assert math.isnan(records[0].best) and math.isnan(records[0].mean)
    assert records[-1].best == records[-1].mean == math.inf
    assert rows(records) == rows(model.history)


@both_styles
def test_empty_population_statistics_raise_no_warning(style) -> None:
    model = build(style, [None])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(model, epochs=1, history=True)

    first = model.history[0]
    assert math.isnan(first.best)
    assert math.isnan(first.mean) and math.isnan(first.std)


@both_styles
@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_text_formats_are_streamed(style, suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    preamble = 2 if suffix == ".csv" else 1  # csv adds the column names
    lines = []

    def peek(record):
        lines.append(len(path.read_text().splitlines()))

    solve(build(style), history=path, callback=peek)

    assert lines == [preamble + n for n in (1, 2, 3, 4)]
    assert header(path)["schema"] == 1


@both_styles
def test_npz_is_written_at_the_end(style, tmp_path) -> None:
    path = tmp_path / "run.npz"
    existed = []

    solve(
        build(style),
        history=path,
        callback=lambda record: existed.append(path.exists()),
    )

    assert existed == [False] * 4
    assert header(path)["schema"] == 1


@both_styles
@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_a_failing_run_leaves_a_readable_file(style, suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    calls = []

    def fails_in_epoch_one(x):
        calls.append(x)

        if len(calls) > 2 * POP:
            raise RuntimeError("objective failed")

        return 1.0

    with pytest.raises(RuntimeError, match="objective failed"):
        solve(build(style), fails_in_epoch_one, history=path)

    assert marks(cm.history.load(path).records) == [(-1, 4), (0, 8)]


@all_formats
def test_unknown_schema_is_rejected(suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    solve(build("template"), history=path)
    meta = {**header(path), "schema": 2}

    if suffix == ".npz":
        with np.load(path) as data:
            arrays = dict(data)

        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(path, **arrays)
    else:
        lines = path.read_text().splitlines(keepends=True)
        prefix = "# " if suffix == ".csv" else ""
        lines[0] = f"{prefix}{json.dumps(meta)}\n"
        path.write_text("".join(lines))

    with pytest.raises(ValueError):
        cm.history.load(path)


def test_unknown_suffix_is_rejected_before_scoring(tmp_path) -> None:
    recorder = Recorder()

    with pytest.raises(ValueError):
        solve(build("template"), recorder, history=tmp_path / "run.txt")

    assert recorder.scored == []


# --- retention and snapshots -------------------------------------------------


@both_styles
@pytest.mark.parametrize(
    "every, keep_last, epochs",
    [
        (3, None, [-1, 2, 5]),
        (1, 2, [4, 5]),
        (3, 2, [2, 5]),
        (1, 100, [-1, 0, 1, 2, 3, 4, 5]),
    ],
)
def test_every_and_keep_last(style, every, keep_last, epochs, tmp_path) -> None:
    full, kept = build(style), build(style)
    path = tmp_path / "run.npz"

    solve(full, epochs=6, history=True)
    solve(
        kept,
        epochs=6,
        history=cm.history.History(path=path, every=every, keep_last=keep_last),
    )

    expected = rows([r for r in full.history if r.epoch in epochs], skip=TIMES)
    assert [r.epoch for r in kept.history] == epochs
    assert rows(kept.history, skip=TIMES) == expected  # stall counts every epoch
    assert rows(cm.history.load(path).records) == rows(kept.history)


@both_styles
@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_keep_last_does_not_trim_a_streamed_file(style, suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    model = build(style)

    solve(model, epochs=6, history=cm.history.History(path, every=3, keep_last=1))

    assert [r.epoch for r in model.history] == [5]
    assert [r.epoch for r in cm.history.load(path).records] == [-1, 2, 5]


@both_styles
@pytest.mark.parametrize("every", [1, 2])
def test_snapshots_hold_the_active_rows(style, every, tmp_path) -> None:
    path = tmp_path / "run.npz"
    steps = [[9, 8, 7], [6, 5, 4], [3, 2, 1], [0, -1, -2]]
    model = build(style, steps)
    keeper = cm.history.NPZ(path, every=every, snapshots=True)

    assert isinstance(keeper, cm.history.History)

    # Three active rows out of five.
    solve(model, pop_size=3, pop_range=(3, 5), history=keeper)
    run = cm.history.load(path)

    kept = steps[::every]
    assert len(run.records) == len(run.X) == len(run.F) == len(kept)

    for x, f, values in zip(run.X, run.F, kept):
        assert x.shape == (3, 1) and f.shape == (3,)
        assert x[:, 0].tolist() == values
        assert f.tolist() == values


@both_styles
def test_snapshots_in_ram_are_accepted(style, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = build(style)

    solve(model, history=cm.history.History(snapshots=True))

    assert [r.epoch for r in model.history] == [-1, 0, 1, 2]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_snapshots_need_npz_or_ram(suffix, tmp_path) -> None:
    history = cm.history  # outside `raises`, so only the ValueError counts
    recorder = Recorder()

    with pytest.raises(ValueError):
        keeper = history.History(tmp_path / f"run{suffix}", snapshots=True)
        solve(build("template"), recorder, history=keeper)

    assert recorder.scored == []


# --- stopped runs ------------------------------------------------------------


@both_styles
@all_formats
@pytest.mark.parametrize(
    "nfe, expected",
    [
        (2, [(-1, 2)]),
        (8, [(-1, 4), (0, 8)]),  # met on a boundary: no extra record
        (10, [(-1, 4), (0, 8), (1, 10)]),
    ],
)
def test_budget_stop_ends_with_one_record_at_the_budget(
    style, suffix, nfe, expected, tmp_path
) -> None:
    path = tmp_path / f"run{suffix}"
    model = build(style)

    solve(model, epochs=10, terminator=cm.MaxEvaluation(nfe), history=path)

    assert marks(model.history) == expected
    assert rows(cm.history.load(path).records) == rows(model.history)


@both_styles
@all_formats
@pytest.mark.parametrize(
    "stop, epochs",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 0, 1]),
        ({"callback": lambda record: record.epoch == -1}, [-1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
    ],
    ids=["terminator", "callback-initial", "callback-epoch"],
)
def test_early_stop_keeps_the_stopping_record(
    style, suffix, stop, epochs, tmp_path
) -> None:
    path = tmp_path / f"run{suffix}"
    model = build(style)

    solve(model, epochs=10, history=path, **stop)

    assert [r.epoch for r in model.history] == epochs
    assert [r.epoch for r in cm.history.load(path).records] == epochs


@all_formats
def test_declare_function_leaving_early_still_saves(suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"

    @cm.declare()
    def leaves(args, epoch, ctx):
        for e in epoch:
            if e == 1:
                break

    model = leaves()

    solve(model, history=path)

    assert [r.epoch for r in model.history] == [-1, 0]
    assert rows(cm.history.load(path).records) == rows(model.history)


# --- debug, time and imports -------------------------------------------------


@both_styles
def test_debug_also_records_the_initial_state(style) -> None:
    model = build(style)

    solve(model, epochs=2, debug=True)

    assert [(h.epoch, h.nfe) for h in model.tracker] == [(-1, 4), (0, 8), (1, 12)]
    assert model.tracker[0].all[:, 0].tolist() == [9, 9, 9, 9]
    assert model.history == []


def test_wall_time_replaces_cpu_time() -> None:
    times = []

    @cm.declare()
    def timed(args, epoch, ctx):
        for _ in epoch:
            time.sleep(0.01)

        times.append(epoch.wall_time)

        with pytest.warns(DeprecationWarning, match="wall_time"):
            times.append(epoch.cpu_time)

    # The library itself must not touch the deprecated name.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        solve(timed(), debug=True, history=True, callback=lambda record: False)

    assert times[0] == times[1] >= 0.005


def test_history_is_public_and_does_not_import_pandas() -> None:
    code = (
        "import sys, cmenpy as cm; cm.history.load; "
        "assert 'history' in cm.__all__; assert 'pandas' not in sys.modules"
    )

    subprocess.run([sys.executable, "-c", code], check=True)


def test_to_pandas(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    solve(build("template"), history=path)
    run = cm.history.load(path)

    if importlib.util.find_spec("pandas") is None:
        with pytest.raises(ImportError):
            run.to_pandas()

        return

    frame = run.to_pandas()

    assert list(frame.columns) == FIELDS
    assert frame["nfe"].tolist() == [4, 8, 12, 16]


# --- regressions -------------------------------------------------------------


@all_formats
def test_numpy_values_in_the_header(suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    model = build("template", seed=np.int64(3))

    solve(model, epochs=np.int64(2), pop_size=np.int64(POP), history=path)

    meta = cm.history.load(path).meta
    assert (meta["seed"], meta["epochs"], meta["pop_size"]) == (3, 2, POP)


@all_formats
def test_a_header_that_cannot_be_serialized_leaves_the_file(suffix, tmp_path) -> None:
    path = tmp_path / f"run{suffix}"
    path.write_text("keep me")

    with pytest.raises(TypeError):
        cm.history.History(path).start({"seed": object()})

    assert path.read_text() == "keep me"


@both_styles
@all_formats
def test_missing_directory_is_rejected_before_scoring(style, suffix, tmp_path) -> None:
    recorder = Recorder()

    with pytest.raises(FileNotFoundError, match="History directory"):
        solve(build(style), recorder, history=tmp_path / "nodir" / f"x{suffix}")

    assert recorder.scored == []


@both_styles
@pytest.mark.parametrize(
    "stop, epochs",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
        ({"terminator": cm.MaxEvaluation(12)}, [-1, 1]),
        ({"terminator": cm.MaxEpoch(5)}, [-1, 4]),  # kept by `every`: only once
    ],
    ids=["terminator", "callback", "boundary-budget", "on-interval"],
)
def test_every_keeps_the_stopping_record(style, stop, epochs, tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    model = build(style)

    solve(model, epochs=10, history=cm.history.History(path, every=5), **stop)

    assert [r.epoch for r in model.history] == epochs
    assert [r.epoch for r in cm.history.load(path).records] == epochs


@both_styles
@pytest.mark.parametrize("score", [math.inf, -math.inf])
def test_infinite_fitness_raises_no_warning(style, score) -> None:
    model = build(style)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(model, lambda x: score, epochs=1, history=True)

    assert math.isnan(model.history[-1].std)


@both_styles
def test_a_reused_history_leaves_the_first_model_alone(style) -> None:
    keeper = cm.history.History()
    first, second = build(style), build(style)

    solve(first, history=keeper)
    solve(second, epochs=1, history=keeper)

    assert [r.epoch for r in first.history] == [-1, 0, 1, 2]
    assert [r.epoch for r in second.history] == [-1, 0]
    assert [r.epoch for r in keeper.records] == [-1, 0]


def test_empty_jsonl_is_a_value_error(tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    path.touch()

    with pytest.raises(ValueError):
        cm.history.load(path)
