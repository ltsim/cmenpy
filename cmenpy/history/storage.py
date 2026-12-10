"""Destinations of a `Tracker` (`Storage`, `CSV`, `HDF5`) and reading them back (`load`)."""

import contextlib
import csv
import dataclasses
import importlib
import io
import json
import math
import signal
import threading
import typing

import numpy as np
import numpy.typing as npt

from cmenpy.history.meta import SCHEMA, Meta
from cmenpy.history.views import Front

if typing.TYPE_CHECKING:
    from cmenpy.history.recorder import Tracker

#: A structured array, or one row of it: fields are read by name.
Rows: typing.TypeAlias = npt.NDArray[typing.Any]


def trace_dtype(m: int) -> np.dtype[np.void]:
    """Layout of a trace row with ``m`` objectives."""
    value = ("best", np.float64) if m == 1 else ("F", np.float64, (m,))

    return np.dtype([("nfe", np.int64), value])


def events_dtype(width: int = 1) -> np.dtype[np.void]:
    """Layout of an event row whose ``name`` holds ``width`` characters."""
    return np.dtype([("name", f"U{width}"), ("nfe", np.int64), ("value", np.float64)])


class Storage:
    """Destination of the rows of a `Tracker`; subclass it to write your own.

    Pass an instance as the first argument of `cm.Tracker`. Every method does
    nothing unless overridden.
    """

    # What the tracker may be configured with; the built-in formats narrow it.
    _accepts_snapshots = True
    _accepts_hooks = True

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Begin a run, before anything is evaluated.

        Args:
            meta: The run data known so far.
            dtype: Layout of the rows `write` receives.
        """

    def write(self, row: Rows) -> None:
        """Take one kept row, as the run goes.

        When the run ends the tracker may replace its last row: `write` then
        receives a second row with the same ``epoch``.

        Args:
            row: A read-only structured scalar, read as ``row["nfe"]``.
        """

    def finish(self, tracker: "Tracker") -> None:
        """End the run; called once after `start`, also when the run raised.

        Args:
            tracker: The tracker, with the complete data of the run.
        """

    def _write(self, row: Rows, X: typing.Any, F: typing.Any, mask: typing.Any) -> None:
        """`write`, plus the snapshot of the row for formats that stream it."""
        self.write(row)


def is_text(file: typing.Any) -> bool:
    """Whether ``file`` takes ``str``: a text file, or one with an ``encoding``.

    The wrappers of ``tempfile`` and ``codecs`` are not `io.TextIOBase`.
    """
    return isinstance(file, io.TextIOBase) or isinstance(
        getattr(file, "encoding", None), str
    )


def _has_content(file: typing.Any) -> bool:
    """Whether a seekable file is not empty; ``False`` when that cannot be told."""
    seekable = getattr(file, "seekable", None)

    if seekable is None or not seekable():
        return False

    try:
        if file.tell():
            return True

        file.seek(0, io.SEEK_END)
        size = file.tell()  # a `codecs` file returns nothing from `seek`
        file.seek(0)
    except (OSError, ValueError):  # gzip cannot seek from the end
        return False

    return bool(size)


def _write_all(file: typing.Any, data: typing.Any) -> None:
    """Write every byte of ``data``; an unbuffered file may take only a part.

    Raises:
        OSError: If the file takes nothing.
    """
    left = memoryview(data).cast("B")
    written = file.write(data)

    while isinstance(written, int) and written < len(left):
        if written <= 0:
            raise OSError(f"The file took no data: {file!r}.")

        left = left[written:]
        written = file.write(left)

    # `None` from a raw file means it would block; other writers just return it.
    if written is None and isinstance(file, io.RawIOBase):
        raise OSError(f"The file took no data: {file!r}.")


class FileStorage(Storage):
    """A `Storage` over an open file, which holds one run and is never closed.

    Args:
        file: An object with a ``write`` method.

    Raises:
        TypeError: If ``file`` cannot be written to, such as a path.
    """

    def __init__(self, file: typing.Any) -> None:
        """Keep the file."""
        if not callable(getattr(file, "write", None)):
            raise TypeError(f"Expected an open file, not {file!r}.")

        self.file: typing.Any = file
        self.__used = False

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Claim the file for this run.

        Args:
            meta: The run data known so far.
            dtype: Layout of the rows.

        Raises:
            RuntimeError: If the file already holds a run, or a seekable file
                is not empty.
            ValueError: If the file is closed or not writable.
        """
        taken = "This file already holds a run; give each solve its own file."

        if self.__used:
            raise RuntimeError(taken)

        writable = getattr(self.file, "writable", None)

        if getattr(self.file, "closed", False) or (writable and not writable()):
            raise ValueError(f"The file is closed or not writable: {self.file!r}.")

        if _has_content(self.file):
            raise RuntimeError(taken)

        self.__used = True

    def _flush(self) -> None:
        """Flush the file, if it can be."""
        flush = getattr(self.file, "flush", None)

        if flush is not None:
            flush()


def _jsonable(value: typing.Any) -> typing.Any:
    """``value`` as JSON types; anything JSON cannot hold becomes its ``repr``."""
    if isinstance(value, Meta):
        return {name: _storable(item) for name, item in vars(value).items()}

    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]

    if value is None or isinstance(value, (str, int, float)):
        return value

    return repr(value)


def _storable(value: typing.Any) -> typing.Any:
    """`_jsonable`, or a placeholder for a value that cannot be serialised.

    A list holding itself, or an integer too long to print, must not fail a run.
    """
    try:
        found = _jsonable(value)
        json.dumps(found)
    except Exception:  # noqa: BLE001
        return f"<unserialisable {type(value).__name__}>"

    return found


def _spec(dtype: np.dtype[typing.Any]) -> list[tuple[str, str, tuple[int, ...]]]:
    """A structured dtype as ``(name, type, shape)`` per field."""
    return [
        (name, dtype[name].base.str, dtype[name].shape) for name in dtype.names or ()
    ]


def _dtype(spec: list[typing.Any]) -> np.dtype[np.void]:
    """The structured dtype described by `_spec`."""
    return np.dtype([(name, kind, tuple(shape)) for name, kind, shape in spec])


def _values(array: Rows) -> list[typing.Any]:
    """The fields of a structured scalar as Python values."""
    return [array[name].tolist() for name in array.dtype.names or ()]


def _table(rows: list[typing.Any], dtype: np.dtype[np.void]) -> Rows:
    """A structured array from one sequence of field values per row."""
    return np.array([tuple(row) for row in rows], dtype=dtype)


class _Text(FileStorage):
    """A format streamed line by line; the run data is appended at the end."""

    _accepts_snapshots = False

    def _line(self, text: str) -> None:
        """Write one line and flush it."""
        self.file.write(f"{text}\n")
        self._flush()


class JSONL(_Text):
    """One JSON object per line: a header, one per row, then the run's end."""

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Write the header line."""
        super().start(meta, dtype)
        header = {"meta": _jsonable(meta), "dtype": _spec(dtype)}
        self._line(json.dumps(header))

    def write(self, row: Rows) -> None:
        """Write one row."""
        self._line(json.dumps(dict(zip(row.dtype.names or (), _values(row)))))

    def finish(self, tracker: "Tracker") -> None:
        """Write the final run data, trace, events and front."""
        front = tracker.front
        end = {
            "meta": _jsonable(tracker.meta),
            "trace": [
                _values(tracker.trace[i, ...]) for i in range(len(tracker.trace))
            ],
            "events_dtype": _spec(tracker.events.dtype),
            "events": tracker.events.tolist(),
            "front": None if front is None else _jsonable(front._asdict()),
        }
        self._line(json.dumps({"end": end}))


class CSV(_Text):
    """Write the data rows of a run to an open text file as csv.

    Pass it to `cm.Tracker`. A column with one value per objective is split into
    ``name_0``, ``name_1``, and so on. Lines starting with ``#`` hold the run
    data. The trace, events and front are not written, so snapshots and metrics
    with hooks are refused.

    Args:
        file: A text file opened for writing.

    Raises:
        TypeError: If ``file`` cannot be written to, such as a path.
    """

    _accepts_hooks = False

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Write the run data and the column names."""
        super().start(meta, dtype)
        header = {"meta": _jsonable(meta), "dtype": _spec(dtype)}
        self._line(f"# {json.dumps(header)}")
        self._line(",".join(_columns(dtype)))

    def write(self, row: Rows) -> None:
        """Write one row."""
        cells: list[typing.Any] = []

        for value in _values(row):
            cells += value if isinstance(value, list) else [value]

        self._line(",".join(map(str, cells)))

    def finish(self, tracker: "Tracker") -> None:
        """Write the final run data."""
        self._line(f"# {json.dumps({'meta': _jsonable(tracker.meta)})}")


class NPZ(FileStorage):
    """An npz archive, written once when the run ends; it holds snapshots too."""

    def finish(self, tracker: "Tracker") -> None:
        """Write everything the tracker kept."""
        arrays: dict[str, typing.Any] = {
            "meta": np.array(json.dumps(_jsonable(tracker.meta))),
            "data": tracker.data,
            "trace": tracker.trace,
            "events": tracker.events,
        }

        if tracker.front is not None:
            arrays["front_F"], arrays["front_X"] = tracker.front

        if tracker.snapshots == "buffer":
            arrays.update(X=tracker.X, F=tracker.F, mask=tracker.mask)
        else:
            for i, (X, F) in enumerate(zip(tracker.X, tracker.F)):
                arrays[f"x{i}"], arrays[f"f{i}"] = X, F

        # Built in memory: `file` need not be seekable.
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        _write_all(self.file, buffer.getvalue())
        self._flush()


#: First bytes of every HDF5 file.
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _h5py() -> typing.Any:
    """The ``h5py`` module, imported only when an HDF5 file is written or read.

    Raises:
        ImportError: If h5py is not installed.
    """
    try:
        return importlib.import_module("h5py")
    except ImportError as error:
        raise ImportError(
            "HDF5 output needs h5py: install it with 'cmenpy[hdf5]'."
        ) from error


@contextlib.contextmanager
def _hold_interrupts() -> typing.Iterator[None]:
    """Hold Ctrl-C back until the block ends, then deliver it.

    An interrupt raised inside h5py corrupts the file or is swallowed. Only the
    main thread handles signals, so other threads are left as they are.
    """
    previous = None

    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGINT)

    # `None` also stands for a handler not set from Python: it cannot be restored.
    if previous is None:
        yield
        return

    held: list[int] = []
    signal.signal(signal.SIGINT, lambda number, frame: held.append(number))

    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)

        if held:
            signal.raise_signal(signal.SIGINT)


class _Guard:
    """The file as h5py gets it: no call raises, and the first error is kept.

    An exception raised inside an h5py call can crash the process, so `HDF5`
    raises `error` after that call has returned. From the first error on, the
    file is not touched again.
    """

    def __init__(self, file: typing.Any) -> None:
        """Wrap ``file``."""
        self.file = file
        self.error: BaseException | None = None

    def _call(
        self,
        fallback: typing.Any,
        method: typing.Callable[..., typing.Any],
        *args: typing.Any,
    ) -> typing.Any:
        """Call ``method``, or return ``fallback`` once something has failed."""
        if self.error is None:
            try:
                return method(*args)
            except BaseException as error:  # noqa: BLE001
                self.error = error

        return fallback

    def seek(self, offset: int, whence: int = 0) -> typing.Any:
        """Move in the file."""
        return self._call(0, self.file.seek, offset, whence)

    def tell(self) -> typing.Any:
        """Position in the file."""
        return self._call(0, self.file.tell)

    def read(self, size: int = -1) -> typing.Any:
        """Read up to ``size`` bytes."""
        return self._call(b"", self.file.read, size)

    def readinto(self, buffer: typing.Any) -> typing.Any:
        """Fill ``buffer`` from the file, with zeros after an error."""
        view = memoryview(buffer).cast("B")
        count = self._call(None, self._fill, view)

        if self.error is not None:
            view[:] = bytes(len(view))

        return count

    def _fill(self, view: memoryview) -> typing.Any:
        """``readinto``, also for a file that only has ``read``."""
        readinto = getattr(self.file, "readinto", None)

        if readinto is not None:
            return readinto(view)

        data = self.file.read(len(view))
        view[: len(data)] = data

        return len(data)

    def write(self, data: typing.Any) -> int:
        """Write all of ``data``."""
        self._call(None, _write_all, self.file, data)

        return memoryview(data).nbytes

    def truncate(self, size: int | None = None) -> typing.Any:
        """Cut the file at ``size``."""
        return self._call(size, self.file.truncate, size)

    def flush(self) -> None:
        """Flush the file, if it can be."""
        flush = getattr(self.file, "flush", None)

        if flush is not None:
            self._call(None, flush)


def _h5_dtype(h5py: typing.Any, base: np.dtype[typing.Any]) -> typing.Any:
    """Storage type of a field; text is stored as variable-length utf-8."""
    return h5py.string_dtype("utf-8") if base.kind == "U" else base


def _grow(group: typing.Any, name: str, value: Rows, chunk: int) -> None:
    """Append ``value`` along the first axis of the resizable dataset ``name``."""
    tail = value.shape[1:]

    if name not in group:
        group.create_dataset(
            name,
            shape=(0, *tail),
            maxshape=(None, *tail),
            chunks=(chunk, *tail),
            dtype=value.dtype,
        )

    dataset = group[name]
    size = len(dataset)
    dataset.resize(size + len(value), axis=0)

    if len(value):
        dataset[size:] = value


def _put_table(h5py: typing.Any, parent: typing.Any, name: str, table: Rows) -> None:
    """Store a whole structured array as one dataset per field."""
    group = parent.create_group(name)
    group.attrs["spec"] = json.dumps(_spec(table.dtype))

    for field in table.dtype.names or ():
        base = table.dtype[field].base
        column = np.ascontiguousarray(table[field])

        if base.kind == "U":
            column = column.astype(object)

        group.create_dataset(field, data=column, dtype=_h5_dtype(h5py, base))


def _read_table(h5py: typing.Any, group: typing.Any) -> Rows:
    """A structured array read back from a group made by `_put_table`."""
    dtype = _dtype(json.loads(str(group.attrs["spec"])))
    names = dtype.names or ()
    table = np.empty(len(group[names[0]]), dtype=dtype)

    for name in names:
        values = group[name]

        if h5py.check_string_dtype(values.dtype) is not None:
            values = values.asstr()

        table[name] = values[()]

    return table


class HDF5(FileStorage):
    """A run written to an open binary file as HDF5, flushed as it goes.

    Each data row and snapshot is appended and flushed as it is recorded, so a
    copy of the file taken mid-run loads with the rows so far. In the main
    thread, Ctrl-C waits for the write in progress to end. An error of the file
    is raised after the h5py call that met it. Needs the ``hdf5`` extra, which
    installs ``h5py``; numpy stays the only runtime dependency.

    Args:
        file: An empty binary file that is readable, seekable and writable, not
            in append mode, such as ``open(path, "w+b")`` or ``io.BytesIO()``.
            It is never closed.

    Raises:
        TypeError: If ``file`` cannot be written to, such as a path, or is text.
    """

    def __init__(self, file: typing.Any) -> None:
        """Keep the file, which must be binary."""
        super().__init__(file)

        if is_text(file):
            raise TypeError(f"HDF5 needs a binary file, not {file!r}.")

        self._h5: typing.Any = None
        self._guard = _Guard(file)
        self._rows = 0

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Create the datasets and write the run data known so far.

        Args:
            meta: The run data known so far.
            dtype: Layout of the rows.

        Raises:
            ImportError: If h5py is not installed.
            RuntimeError: If the file already holds a run or is not empty.
            ValueError: If the file is closed, in append mode, or not readable,
                seekable and writable.
        """
        h5py = _h5py()
        readable = getattr(self.file, "readable", None)
        seekable = getattr(self.file, "seekable", None)

        if readable is None or seekable is None or not (readable() and seekable()):
            raise ValueError(f"HDF5 needs a readable, seekable file: {self.file!r}.")

        # Append mode writes at the end, wherever HDF5 seeks to.
        if "a" in str(getattr(self.file, "mode", "")):
            raise ValueError(f"HDF5 cannot use append mode: {self.file!r}.")

        super().start(meta, dtype)

        try:
            with self._guarded():
                self._create(h5py, meta, dtype)
        except BaseException:
            # `finish` is not called for a run that did not start.
            with contextlib.suppress(Exception):
                self._close()

            raise

    @contextlib.contextmanager
    def _guarded(self) -> typing.Iterator[None]:
        """Around h5py calls: hold Ctrl-C, then raise what the file raised."""
        with _hold_interrupts():
            try:
                yield
            finally:
                if self._guard.error is not None:
                    raise self._guard.error

    def _create(self, h5py: typing.Any, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Make the h5py file, the run data and the empty data rows."""
        self._h5 = h5py.File(self._guard, "w")
        self._h5.create_dataset(
            "meta",
            data=json.dumps(_jsonable(meta)),
            dtype=h5py.string_dtype("utf-8"),
        )
        data = self._h5.create_dataset(
            "data", shape=(0,), maxshape=(None,), chunks=(64,), dtype=dtype
        )
        data.attrs["spec"] = json.dumps(_spec(dtype))
        self._sync()

    def _write(self, row: Rows, X: typing.Any, F: typing.Any, mask: typing.Any) -> None:
        """Append the row and its snapshot, then flush them."""
        with self._guarded():
            self._append(row, X, F, mask)

    def _append(
        self, row: Rows, X: typing.Any, F: typing.Any, mask: typing.Any
    ) -> None:
        """The h5py calls of `_write`."""
        data = self._h5["data"]
        data.resize((self._rows + 1,))
        data[self._rows] = row
        self._rows += 1

        if X is not None:
            self._append_snapshot(X, F, mask)

        self._sync()

    def _append_snapshot(self, X: typing.Any, F: typing.Any, mask: typing.Any) -> None:
        """Append a snapshot: the whole buffer, or the active rows of one."""
        if mask is None:
            group = self._h5.require_group("snapshots")
            _grow(group, "X", np.asarray(X), 64)
            _grow(group, "F", np.asarray(F), 64)
            _grow(group, "counts", np.array([len(X)], dtype=np.int64), 64)
            return

        group = self._h5.require_group("buffer")
        _grow(group, "X", np.asarray(X)[np.newaxis], 1)
        _grow(group, "F", np.asarray(F)[np.newaxis], 1)
        _grow(group, "mask", np.asarray(mask)[np.newaxis], 1)

    def _sync(self) -> None:
        """Flush the h5py file, then the file under it."""
        self._h5.flush()
        self._flush()

    def _close(self) -> None:
        """Close the h5py file, if it is open."""
        h5, self._h5 = self._h5, None

        if h5 is not None:
            with _hold_interrupts():
                h5.close()

    def finish(self, tracker: "Tracker") -> None:
        """Write the final run data and close the h5py file, not the file given.

        Args:
            tracker: The tracker, with the complete data of the run.
        """
        if self._h5 is None:
            return

        # Already raised: the file cannot take the end of the run.
        if self._guard.error is not None:
            with contextlib.suppress(Exception):
                self._close()

            return

        with self._guarded():
            try:
                self._complete(tracker)
            finally:
                self._close()
                self._flush()

    def _complete(self, tracker: "Tracker") -> None:
        """Write what is only known when the run ends."""
        h5py, h5 = _h5py(), self._h5
        del h5["meta"]
        h5.create_dataset(
            "meta",
            data=json.dumps(_jsonable(tracker.meta)),
            dtype=h5py.string_dtype("utf-8"),
        )
        _put_table(h5py, h5, "trace", tracker.trace)
        _put_table(h5py, h5, "events", tracker.events)

        if tracker.front is not None:
            front = h5.create_group("front")
            front.create_dataset("F", data=np.asarray(tracker.front.F))
            front.create_dataset("X", data=np.asarray(tracker.front.X))

        # No row made the datasets; their shapes are still part of the run.
        if tracker.snapshots == "buffer" and not self._rows:
            group = h5.create_group("buffer")
            group.create_dataset("X", data=tracker.X)
            group.create_dataset("F", data=tracker.F)
            group.create_dataset("mask", data=tracker.mask)


def _columns(dtype: np.dtype[np.void]) -> list[str]:
    """Column names of a flat table: subarray fields become ``name_0``, ..."""
    names: list[str] = []

    for name in dtype.names or ():
        shape = dtype[name].shape
        names += [f"{name}_{i}" for i in range(shape[0])] if shape else [name]

    return names


def to_frame(data: Rows) -> typing.Any:
    """Return data rows as a ``pandas.DataFrame``; pandas is imported only here."""
    pandas = importlib.import_module("pandas")
    columns: list[Rows] = []

    for name in data.dtype.names or ():
        column = data[name]
        columns += list(column.T) if column.ndim > 1 else [column]

    # Keyed by position first: a metric may be called like a flattened column.
    frame = pandas.DataFrame(dict(enumerate(columns)))
    frame.columns = _columns(data.dtype)

    return frame


@dataclasses.dataclass(frozen=True, eq=False)
class Run:
    """A run read back by `load`, laid out like a `Tracker`.

    Attributes:
        meta: The run data.
        data: The rows, as a structured array.
        trace: One row per improvement.
        events: One row per hook result.
        X: Solutions per row, as `Tracker.X`; empty without snapshots.
        F: Fitness per row, laid out as `X`.
        mask: Active rows per row with ``snapshots="buffer"``, else ``None``.
        front: Final Pareto front, or ``None``.
    """

    meta: Meta
    data: Rows
    trace: Rows
    events: Rows
    X: typing.Any = dataclasses.field(default_factory=list)
    F: typing.Any = dataclasses.field(default_factory=list)
    mask: Rows | None = None
    front: Front | None = None

    def to_pandas(self) -> typing.Any:
        """Return `data` as a ``pandas.DataFrame``.

        Returns:
            One column per field, ``name_0``, ... for per-objective fields.

        Raises:
            ImportError: If pandas is not installed.
        """
        return to_frame(self.data)


def _meta(values: typing.Any) -> Meta:
    """Rebuild the run data from its JSON form.

    Raises:
        ValueError: If ``values`` is not run data of the current schema.
    """
    if not isinstance(values, dict) or values.get("schema") != SCHEMA:
        raise ValueError(f"expected run data of schema {SCHEMA}.")

    if isinstance(values["sense"], list):
        values["sense"] = tuple(values["sense"])

    values["bounds"] = tuple(map(tuple, values["bounds"]))
    values["pop_range"] = tuple(values["pop_range"])
    values["arguments"] = Meta(values["arguments"])
    values["compile_options"] = Meta(values["compile_options"])

    return Meta(values)


def _objectives(meta: Meta) -> int:
    """Number of objectives of a run."""
    return 1 if isinstance(meta.sense, str) else len(meta.sense)


def _kept(epochs: Rows) -> Rows:
    """Which rows a later row of the same epoch did not replace."""
    keep = np.ones(len(epochs), dtype=bool)
    keep[:-1] = epochs[1:] != epochs[:-1]

    return keep


def _load_jsonl(lines: list[str]) -> Run:
    """Read the lines of a jsonl history."""
    header = json.loads(lines[0])
    meta = _meta(header.get("meta"))
    dtype = _dtype(header["dtype"])
    m = _objectives(meta)
    rows: list[typing.Any] = []
    end: dict[str, typing.Any] | None = None

    for line in lines[1:]:
        found = json.loads(line)

        # Every row has an epoch, whatever the metrics are called.
        if "epoch" in found:
            rows.append([found[name] for name in dtype.names or ()])
        else:
            end = found["end"]

    data = _table(rows, dtype)
    data = data[_kept(data["epoch"])]

    if end is None:
        return Run(meta, data, _table([], trace_dtype(m)), _table([], events_dtype()))

    front = end["front"]

    if front is not None:
        front = Front(
            np.array(front["F"], dtype=float).reshape(-1, m),
            np.array(front["X"], dtype=float).reshape(-1, len(meta.bounds)),
        )

    return Run(
        _meta(end["meta"]),
        data,
        _table(end["trace"], trace_dtype(m)),
        _table(end["events"], _dtype(end["events_dtype"])),
        front=front,
    )


def _load_csv(lines: list[str]) -> Run:
    """Read the lines of a csv history."""
    comments = [json.loads(line[2:]) for line in lines if line.startswith("# ")]
    meta = _meta(comments[-1].get("meta"))
    dtype = _dtype(comments[0]["dtype"])
    table = csv.reader(line for line in lines if not line.startswith("#"))
    next(table, None)  # the column names
    rows = []

    for cells in table:
        values = iter(cells)
        row: list[typing.Any] = []

        for name in dtype.names or ():
            field = dtype[name]
            convert = int if field.base.kind == "i" else float
            items = [convert(next(values)) for _ in range(math.prod(field.shape))]
            row.append(items if field.shape else items[0])

        rows.append(row)

    data = _table(rows, dtype)

    return Run(
        meta,
        data[_kept(data["epoch"])],
        _table([], trace_dtype(_objectives(meta))),
        _table([], events_dtype()),
    )


def _load_npz(content: bytes) -> Run:
    """Read an npz history."""
    with np.load(io.BytesIO(content), allow_pickle=False) as stored:
        front = None

        if "front_F" in stored.files:
            front = Front(stored["front_F"], stored["front_X"])

        mask = None
        X: typing.Any
        F: typing.Any

        if "mask" in stored.files:
            X, F, mask = stored["X"], stored["F"], stored["mask"]
        else:
            count = sum(name.startswith("x") for name in stored.files)
            X = [stored[f"x{i}"] for i in range(count)]
            F = [stored[f"f{i}"] for i in range(count)]

        return Run(
            _meta(json.loads(str(stored["meta"]))),
            stored["data"],
            stored["trace"],
            stored["events"],
            X,
            F,
            mask,
            front,
        )


def _load_hdf5(content: bytes) -> Run:
    """Read an HDF5 history, dropping the rows a later row of an epoch replaced.

    Raises:
        ImportError: If h5py is not installed.
    """
    h5py = _h5py()

    with h5py.File(io.BytesIO(content), "r") as stored:
        meta = _meta(json.loads(str(stored["meta"].asstr()[()])))
        m = _objectives(meta)
        spec = json.loads(str(stored["data"].attrs["spec"]))
        data = stored["data"][()].astype(_dtype(spec))
        keep = _kept(data["epoch"])
        data = data[keep]
        trace = _table([], trace_dtype(m))
        events = _table([], events_dtype())
        front = None

        if "trace" in stored:
            trace = _read_table(h5py, stored["trace"])
            events = _read_table(h5py, stored["events"])

        if "front" in stored:
            front = Front(stored["front/F"][()], stored["front/X"][()])

        X: typing.Any = []
        F: typing.Any = []
        mask: Rows | None = None

        if "buffer" in stored:
            X = stored["buffer/X"][()][keep]
            F = stored["buffer/F"][()][keep]
            mask = stored["buffer/mask"][()][keep]
        elif "snapshots" in stored:
            cut = np.cumsum(stored["snapshots/counts"][()])[:-1]
            X_parts = np.split(stored["snapshots/X"][()], cut)
            F_parts = np.split(stored["snapshots/F"][()], cut)
            kept = np.flatnonzero(keep)
            X = [X_parts[i] for i in kept]
            F = [F_parts[i] for i in kept]

    return Run(meta, data, trace, events, X, F, mask, front)


def load(file: typing.Any) -> Run:
    """Read a history written by a `Tracker` from an open file.

    The format is told from the content, so a file's name plays no part. A
    jsonl or csv file of a run still going holds its rows, but no trace, events
    or front yet.

    Args:
        file: An open file, text or binary, read from its current position.

    Returns:
        The run.

    Raises:
        ImportError: If the content is HDF5 and h5py is not installed.
        TypeError: If ``file`` is not an open file, such as a path.
        ValueError: If the content is not a run history, or is cut short.
    """
    if not callable(getattr(file, "read", None)):
        raise TypeError(f"`load` takes an open file, not {file!r}.")

    content = file.read()

    try:
        return _parse(content)
    except (ImportError, MemoryError):
        raise
    except Exception as error:  # noqa: BLE001
        # Whatever the reader tripped on. NumPy's advice to allow pickled data
        # must not reach the user, hence no chaining either.
        reason = str(error)

        if "pickle" in reason:
            reason = "it holds Python objects"

        raise ValueError(
            f"Not a run history ({type(error).__name__}: {reason})"
        ) from None


def _parse(content: typing.Any) -> Run:
    """Read the content of a history, told apart by how it begins."""
    if isinstance(content, bytes):
        if content.startswith(b"PK\x03\x04"):
            return _load_npz(content)

        if content.startswith(_HDF5_SIGNATURE):
            return _load_hdf5(content)

        content = content.decode("utf-8")

    # A line still being written has no newline yet.
    lines = content.split("\n")[:-1]

    if lines and lines[0].startswith("{"):
        return _load_jsonl(lines)

    if lines and lines[0].startswith("# "):
        return _load_csv(lines)

    raise ValueError("expected npz, HDF5, jsonl or csv content.")
