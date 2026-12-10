"""HDF5 output of `cm.Tracker` (`cm.HDF5`), behind the ``hdf5`` extra (#57)."""

import contextlib
import io
import math
import pathlib
import sys
import tomllib

import numpy as np
import pytest
from test_storage import (
    POP,
    Boom,
    Counter,
    both_styles,
    load_memory,
    marks,
    metrics_for,
    objectives,
    rich,
    run,
    same_run,
)

import cmenpy as cm

SIGNATURE = b"\x89HDF\r\n\x1a\n"


@pytest.fixture
def h5py():
    return pytest.importorskip("h5py")


needs_h5py = pytest.mark.usefixtures("h5py")


def copy_of(path):
    """The file as it is on disk right now, read without closing the writer."""
    return cm.history.load(io.BytesIO(path.read_bytes()))


# --- without h5py ------------------------------------------------------------


def test_the_extra_holds_h5py_and_numpy_stays_the_only_dependency() -> None:
    path = pathlib.Path(__file__).parents[1] / "pyproject.toml"
    project = tomllib.loads(path.read_text())["project"]

    assert any(
        name.startswith("h5py") for name in project["optional-dependencies"]["hdf5"]
    )
    assert [name.split(">")[0] for name in project["dependencies"]] == ["numpy"]


def test_hdf5_without_h5py_names_the_extra(monkeypatch) -> None:
    wrapper = cm.HDF5
    monkeypatch.setitem(sys.modules, "h5py", None)
    file = io.BytesIO()
    recorder = Counter()

    with pytest.raises(ImportError, match=r"cmenpy\[hdf5\]"):
        run(cm.Tracker(wrapper(file)), f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == b""


def test_loading_hdf5_without_h5py_names_the_extra(monkeypatch) -> None:
    load = cm.history.load
    monkeypatch.setitem(sys.modules, "h5py", None)

    with pytest.raises(ImportError, match=r"cmenpy\[hdf5\]"):
        load(io.BytesIO(SIGNATURE + bytes(512)))


@pytest.mark.parametrize("as_str", [False, True], ids=["pathlike", "str"])
def test_hdf5_takes_no_path(as_str, tmp_path) -> None:
    wrapper = cm.HDF5
    path = tmp_path / "run.h5"

    with pytest.raises(TypeError):
        wrapper(str(path) if as_str else path)

    assert not path.exists()


# --- with h5py ---------------------------------------------------------------


@needs_h5py
def test_hdf5_is_a_storage_that_reports_its_file() -> None:
    file = io.BytesIO()
    storage = cm.HDF5(file)

    assert isinstance(storage, cm.Storage)
    assert cm.Tracker(storage).file is file


def test_the_file_is_hdf5(h5py) -> None:
    file = io.BytesIO()
    run(cm.Tracker(cm.HDF5(file)))

    assert file.getvalue().startswith(SIGNATURE)
    file.seek(0)

    with h5py.File(file, "r") as opened:
        assert len(opened.keys())


@needs_h5py
@pytest.mark.parametrize("snapshots", [False, True, "buffer"])
@both_styles
@objectives
def test_round_trip(style, m, snapshots) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(
        cm.HDF5(file), snapshots=snapshots, metrics=metrics_for(m, hooks=True)
    )
    rich(tracker, style, m)

    assert len(tracker.events)
    loaded = load_memory(file)

    same_run(loaded, tracker, "hdf5")
    assert loaded.meta.reason == "epochs"
    assert not file.closed


@needs_h5py
@both_styles
def test_round_trip_on_disk(style, tmp_path) -> None:
    path = tmp_path / "run.h5"

    with open(path, "w+b") as file:
        tracker = cm.Tracker(cm.HDF5(file), snapshots=True)
        rich(tracker, style, seed=None)

        assert not file.closed
        same_run(copy_of(path), tracker, "hdf5")  # flushed before the close
        same_run(load_memory(file), tracker, "hdf5")
        assert not file.closed

    with open(path, "rb") as file:
        meta = cm.history.load(file).meta

    assert tracker.meta.entropy.bit_length() > 64
    assert type(meta.entropy) is int
    assert meta.entropy == tracker.meta.entropy


@needs_h5py
@pytest.mark.parametrize("score", [math.inf, -math.inf])
def test_non_finite_values_round_trip(score) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file))
    run(tracker, f=lambda x: score, steps=[None, [1] * POP], epochs=2, sense="max")
    loaded = load_memory(file)

    assert math.isnan(loaded.data["best"][0])
    assert loaded.data["best"][-1] == score
    same_run(loaded, tracker, "hdf5")


@needs_h5py
@pytest.mark.parametrize("snapshots", [True, "buffer"])
@both_styles
def test_data_and_snapshots_are_appended_as_the_run_goes(
    style, snapshots, tmp_path
) -> None:
    path = tmp_path / "run.h5"
    seen = []

    with open(path, "w+b") as file:
        tracker = cm.Tracker(cm.HDF5(file), snapshots=snapshots)
        run(tracker, style, callback=lambda record: seen.append(copy_of(path)))

    assert [len(loaded.data) for loaded in seen] == [1, 2, 3, 4]
    assert [len(loaded.X) for loaded in seen] == [1, 2, 3, 4]
    assert [len(loaded.F) for loaded in seen] == [1, 2, 3, 4]

    for i, loaded in enumerate(seen):
        assert loaded.meta.reason is None
        np.testing.assert_array_equal(loaded.X[i], tracker.X[i])


@needs_h5py
def test_keep_last_does_not_trim_hdf5() -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file), every=3, keep_last=1, snapshots=True)
    run(tracker, epochs=6)
    loaded = load_memory(file)

    assert tracker.data["epoch"].tolist() == [5]
    assert loaded.data["epoch"].tolist() == [-1, 2, 5]
    assert len(loaded.X) == len(loaded.F) == 3


@needs_h5py
@pytest.mark.parametrize(
    "stop, epochs",
    [
        ({"terminator": cm.MaxEpoch(2)}, [-1, 1]),
        ({"callback": lambda record: record.epoch == 0}, [-1, 0]),
        ({"terminator": cm.MaxEvaluation(10)}, [-1, 1]),
    ],
    ids=["terminator", "callback", "budget"],
)
def test_every_keeps_the_stopping_row(stop, epochs) -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file), every=5)
    run(tracker, epochs=10, **stop)
    loaded = load_memory(file)

    assert loaded.data["epoch"].tolist() == epochs
    assert loaded.meta.reason == tracker.meta.reason


@needs_h5py
@both_styles
@pytest.mark.parametrize("error", [Boom, KeyboardInterrupt])
def test_a_failing_run_leaves_a_readable_file(style, error, tmp_path) -> None:
    path = tmp_path / "run.h5"

    with open(path, "w+b") as file:
        tracker = cm.Tracker(cm.HDF5(file), snapshots=True)

        with pytest.raises(error):
            run(tracker, style, f=Counter(fail_after=2 * POP, error=error))

        assert not file.closed
        loaded = copy_of(path)

    assert marks(loaded.data) == [(-1, 4), (0, 8)]
    assert loaded.meta.reason is None
    same_run(loaded, tracker, "hdf5")


@needs_h5py
def test_one_file_holds_one_run() -> None:
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file))
    run(tracker)
    written = file.getvalue()
    recorder = Counter()

    with pytest.raises(RuntimeError):
        run(tracker, f=recorder)

    assert recorder.scored == []
    assert file.getvalue() == written
    assert not file.closed


class Unseekable(io.BytesIO):
    def seekable(self):
        return False

    def seek(self, *args):
        raise io.UnsupportedOperation("seek")


@needs_h5py
@pytest.mark.parametrize("kind", ["write-only", "unseekable", "read-only", "closed"])
def test_a_file_hdf5_cannot_use_stops_the_run_early(kind, tmp_path) -> None:
    wrapper = cm.HDF5
    path = tmp_path / "run.h5"
    path.write_bytes(b"keep me")
    recorder = Counter()

    if kind == "write-only":
        file = open(tmp_path / "other.h5", "wb")  # noqa: SIM115
    elif kind == "read-only":
        file = open(path, "rb")  # noqa: SIM115
    elif kind == "unseekable":
        file = Unseekable()
    else:
        file = io.BytesIO()
        file.close()

    # Not `with file`: entering a closed file raises by itself.
    with contextlib.closing(file), pytest.raises(ValueError):
        run(cm.Tracker(wrapper(file)), f=recorder)

    assert recorder.scored == []
    assert path.read_bytes() == b"keep me"


@needs_h5py
def test_hdf5_rejects_a_text_file() -> None:
    wrapper = cm.HDF5
    recorder = Counter()

    with pytest.raises((TypeError, ValueError)):
        run(cm.Tracker(wrapper(io.StringIO())), f=recorder)

    assert recorder.scored == []


@needs_h5py
def test_to_pandas() -> None:
    pytest.importorskip("pandas")
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file))
    rich(tracker, m=2)
    frame = load_memory(file).to_pandas()

    assert "best_1" in frame.columns
    assert frame["nfe"].tolist() == tracker.data["nfe"].tolist()
