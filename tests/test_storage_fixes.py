"""Regressions of the file outputs of `cm.Tracker` and of `cm.history.load` (#57)."""

import codecs
import io
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import threading
import warnings
import zipfile

import numpy as np
import pytest
from test_storage import LINE, POP, Boom, Counter, load_memory, run, same_run

import cmenpy as cm
from cmenpy.target import MaxNumberOfCalls, TargetFunction

HERE = pathlib.Path(__file__).parent

# --- HDF5, interrupts and failing writes -------------------------------------

# A file that does something at its N-th write; for several N, one tracked run.
CHILD = """
import io, signal, sys
sys.path.insert(0, {here!r})
from test_storage import run
import cmenpy as cm

class Probe(io.BytesIO):
    def __init__(self, at):
        super().__init__()
        self.at, self.writes = at, 0

    def write(self, data):
        self.writes += 1
        if self.writes == self.at:
            {action}
        return super().write(data)

def attempt(at):
    file = Probe(at)
    tracker = cm.Tracker(cm.HDF5(file), snapshots=True)
    try:
        run(tracker, epochs=100)
    except {error}:
        return file, tracker, True
    return file, tracker, False

signal.signal(signal.SIGINT, signal.default_int_handler)
total = attempt(0)[0].writes
points = sorted({{1, 2, 5, total // 4, total // 2, total - 20, total - 2, total}})

for at in points:
    file, tracker, raised = attempt(at)
    # The last writes may differ by one between runs.
    assert raised or file.writes < at, f"write {{at}} of {{total}}: error lost"
    {check}

print("done")
"""


def child(action, error, check="pass"):
    pytest.importorskip("h5py")
    code = textwrap.dedent(CHILD).format(
        here=str(HERE), action=action, error=error, check=check
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip() == "done"


def test_ctrl_c_during_hdf5_output_is_delivered_and_leaves_a_readable_file() -> None:
    child(
        "signal.raise_signal(signal.SIGINT)",
        "KeyboardInterrupt",
        # Before the first row is kept there may be nothing to read.
        "file.seek(0); assert len(cm.history.load(file).data) >= len(tracker.data)",
    )


@pytest.mark.parametrize("error", ["OSError", "KeyboardInterrupt"])
def test_a_failing_write_under_hdf5_raises_instead_of_crashing(error) -> None:
    child(f"raise {error}('full')", error)


def test_hdf5_outside_the_main_thread() -> None:
    pytest.importorskip("h5py")
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file))
    failures = []

    def work():
        try:
            run(tracker)
        except BaseException as error:  # noqa: BLE001
            failures.append(error)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()

    assert failures == []
    same_run(load_memory(file), tracker, "hdf5")


def test_hdf5_keeps_the_data_rows_in_one_dataset() -> None:
    h5py = pytest.importorskip("h5py")
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file))
    run(tracker)

    with h5py.File(file, "r") as opened:
        assert isinstance(opened["data"], h5py.Dataset)
        assert opened["data"].dtype.names == tracker.data.dtype.names


@pytest.mark.parametrize("snapshots", [True, "buffer"])
def test_hdf5_snapshots_of_a_run_without_rows(snapshots) -> None:
    pytest.importorskip("h5py")
    file = io.BytesIO()
    tracker = cm.Tracker(cm.HDF5(file), snapshots=snapshots)

    with pytest.raises(Boom):
        run(tracker, f=Counter(fail_after=0))

    loaded = load_memory(file)

    for name in ("X", "F"):
        got, kept = getattr(loaded, name), getattr(tracker, name)
        assert type(got) is type(kept)
        assert np.shape(got) == np.shape(kept)

    if snapshots == "buffer":
        assert loaded.mask.shape == tracker.mask.shape


@pytest.mark.parametrize("mode", ["wb", "a+b"])
def test_a_refused_mode_does_not_use_up_the_hdf5_storage(mode, tmp_path) -> None:
    pytest.importorskip("h5py")
    recorder = Counter()

    with open(tmp_path / "run.h5", mode) as file:
        storage = cm.HDF5(file)

        for _ in range(2):
            with pytest.raises(ValueError):
                run(cm.Tracker(storage), f=recorder)

    assert recorder.scored == []
    assert (tmp_path / "run.h5").read_bytes() == b""


# --- which format, and writing it --------------------------------------------


def text_files(tmp_path):
    yield tempfile.NamedTemporaryFile("w+", encoding="utf-8")  # noqa: SIM115
    yield tempfile.SpooledTemporaryFile(mode="w+", encoding="utf-8")  # noqa: SIM115

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = str(tmp_path / "codecs")
        yield codecs.open(path, "w+", encoding="utf-8")  # noqa: SIM115


def test_every_kind_of_text_file_is_written_as_jsonl(tmp_path) -> None:
    for file in text_files(tmp_path):
        with file:
            tracker = cm.Tracker(file)
            run(tracker)
            file.seek(0)
            content = file.read()

        assert content.startswith("{"), type(file)
        same_run(cm.history.load(io.StringIO(content)), tracker, "jsonl")


def test_text_files_are_refused_where_binary_is_needed(tmp_path) -> None:
    for file in text_files(tmp_path):
        with file:
            with pytest.raises(TypeError):
                cm.HDF5(file)

            with pytest.raises(ValueError, match=r"cm\.HDF5"):
                cm.Tracker(file, snapshots=True)


@pytest.mark.parametrize("kind", ["NamedTemporaryFile", "SpooledTemporaryFile"])
def test_binary_temporary_files_are_written_as_npz(kind) -> None:
    with getattr(tempfile, kind)() as file:
        tracker = cm.Tracker(file)
        run(tracker)
        file.seek(0)

        same_run(cm.history.load(file), tracker, "npz")


class Trickle(io.RawIOBase):
    """An unbuffered file that takes only a few bytes per call."""

    def __init__(self):
        self.content = bytearray()

    def writable(self):
        return True

    def write(self, data):
        part = bytes(data[:100])
        self.content += part

        return len(part)


def test_npz_survives_short_writes() -> None:
    file = Trickle()
    tracker = cm.Tracker(file)
    run(tracker)

    same_run(cm.history.load(io.BytesIO(file.content)), tracker, "npz")


# --- one file, one run -------------------------------------------------------


@pytest.mark.parametrize("fmt", ["npz", "jsonl", "csv", "hdf5"])
@pytest.mark.parametrize("on_disk", [False, True], ids=["memory", "disk"])
def test_a_file_with_content_is_refused(fmt, on_disk, tmp_path) -> None:
    if fmt == "hdf5":
        pytest.importorskip("h5py")

    wrap = {"csv": cm.CSV, "hdf5": cm.HDF5}.get(fmt, lambda file: file)
    text = fmt in ("jsonl", "csv")

    if on_disk:
        file = open(tmp_path / "run", "w+" if text else "w+b")  # noqa: SIM115
    else:
        file = io.StringIO() if text else io.BytesIO()

    with file:
        run(cm.Tracker(wrap(file)))
        file.seek(0)
        written = file.read()
        recorder = Counter()

        # A new tracker and storage, wherever the file position is.
        for position in (0, None):
            if position is not None:
                file.seek(position)

            with pytest.raises(RuntimeError):
                run(cm.Tracker(wrap(file)), f=recorder)

        file.seek(0)
        assert file.read() == written

    assert recorder.scored == []


# --- load --------------------------------------------------------------------


def archive(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)

    return buffer.getvalue()


def written(fmt):
    file = io.StringIO() if fmt in ("jsonl", "csv") else io.BytesIO()
    wrap = {"csv": cm.CSV, "hdf5": cm.HDF5}.get(fmt, lambda file: file)
    run(cm.Tracker(wrap(file)))

    return file.getvalue()


def refused(content):
    file = io.StringIO(content) if isinstance(content, str) else io.BytesIO(content)

    with pytest.raises(ValueError) as caught:
        cm.history.load(file)

    error = caught.value
    assert "allow_pickle" not in str(error)
    assert "allow_pickle" not in str(error.__cause__)
    assert error.__suppress_context__ or error.__context__ is None


def test_load_refuses_malformed_input() -> None:
    npz = written("npz")
    flipped = bytearray(npz)
    flipped[len(npz) // 3] ^= 255
    header = written("jsonl").split("\n")[0]
    csv_lines = written("csv").split("\n")
    empty_zip = io.BytesIO()
    zipfile.ZipFile(empty_zip, "w").close()

    for content in [
        b"PK",
        b"PKxxxx",
        b"PK\x03\x04junk",
        b"\x80\x04N.",
        empty_zip.getvalue(),
        npz[: len(npz) // 2],
        npz[:-10],
        bytes(flipped),
        archive(a=np.arange(3)),
        archive(meta=np.array([{}], dtype=object)),
        "{abc\n",
        "{}\n",
        "# hi\n",
        "# []\n",
        '{"meta": {"schema": 2}}\n',
        header + "\n5\n",
        header + '\n{"a": 1}\n',
        header + '\n{"epoch": 1}\n',
        "\n".join([*csv_lines[:2], "1,2", ""]),
    ]:
        refused(content)


def test_load_refuses_malformed_hdf5() -> None:
    h5py = pytest.importorskip("h5py")
    content = written("hdf5")
    foreign = io.BytesIO()

    with h5py.File(foreign, "w") as opened:
        opened["z"] = 1

    for bad in [content[: len(content) // 2], content[:8], foreign.getvalue()]:
        refused(bad)


# --- run data ----------------------------------------------------------------


@cm.template
class WithArgument:
    p: cm.Argument[object, None]

    def initialize(self, ctx) -> None:
        pass

    def evolve(self, e, ctx) -> None:
        pass


def circular():
    value: list = []
    value.append(value)

    return value


@pytest.mark.parametrize("value", [circular(), 10**5000], ids=["circular", "huge"])
@pytest.mark.parametrize("fmt", ["npz", "jsonl", "csv", "hdf5"])
def test_an_argument_that_cannot_be_serialised_gets_a_placeholder(fmt, value) -> None:
    if fmt == "hdf5":
        pytest.importorskip("h5py")

    file = io.StringIO() if fmt in ("jsonl", "csv") else io.BytesIO()
    wrap = {"csv": cm.CSV, "hdf5": cm.HDF5}.get(fmt, lambda file: file)
    tracker = cm.Tracker(wrap(file))
    WithArgument(p=value).solve(Counter(), LINE, 2, POP, history=tracker)

    stored = load_memory(file).meta.arguments.p
    assert isinstance(stored, str)
    assert "unserialisable" in stored


# --- a target that carries its own budget ------------------------------------


@pytest.mark.parametrize("tracked", [False, True], ids=["plain", "tracked"])
@pytest.mark.parametrize("vectorized", [False, True], ids=["rows", "block"])
@pytest.mark.parametrize("depth", [1, 2])
def test_a_refused_evaluation_is_not_counted(tracked, vectorized, depth) -> None:
    scored = []

    def objective(x):
        rows = np.atleast_2d(x)
        scored.extend(rows[:, 0])

        return rows[:, 0] if vectorized else float(rows[0, 0])

    f = cm.vectorized_target(objective) if vectorized else objective
    inner = TargetFunction(f, LINE, max_nfe=10)
    given = TargetFunction(inner, LINE) if depth == 2 else inner
    seen = {}

    @cm.template
    class Watched:
        def initialize(self, ctx) -> None:
            seen["target"] = ctx.target
            self.evolve(-1, ctx)

        def evolve(self, e, ctx) -> None:
            cm.PopulationSwarm(ctx.buff).compute << np.zeros((POP, 1))

    tracker = cm.Tracker() if tracked else None

    with pytest.raises(MaxNumberOfCalls):
        Watched().solve(given, LINE, 5, POP, history=tracker)

    done = 8 if vectorized else 10
    assert len(scored) == inner.nfe == seen["target"].nfe == done

    if tracker is not None:
        assert tracker.meta.nfe == done


def test_an_evaluation_that_raised_is_still_counted() -> None:
    tracker = cm.Tracker()

    with pytest.raises(Boom):
        run(tracker, f=Counter(fail_after=5))

    assert tracker.meta.nfe == 6
