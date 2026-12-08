"""Destinations of a `Tracker` (`Storage`, `CSV`, `HDF5`) and reading them back (`load`)."""

import csv
import dataclasses
import importlib
import io
import json
import math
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
            RuntimeError: If the file already holds a run.
            ValueError: If the file is closed or not writable.
        """
        if self.__used:
            raise RuntimeError(
                "This file already holds a run; give each solve its own file."
            )

        writable = getattr(self.file, "writable", None)

        if getattr(self.file, "closed", False) or (writable and not writable()):
            raise ValueError(f"The file is closed or not writable: {self.file!r}.")

        self.__used = True

    def _flush(self) -> None:
        """Flush the file, if it can be."""
        flush = getattr(self.file, "flush", None)

        if flush is not None:
            flush()


def _jsonable(value: typing.Any) -> typing.Any:
    """``value`` as JSON types; anything JSON cannot hold becomes its ``repr``."""
    if isinstance(value, Meta):
        value = vars(value)

    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]

    if value is None or isinstance(value, (str, int, float)):
        return value

    return repr(value)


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
        self.file.write(buffer.getvalue())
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
    copy of the file taken mid-run loads with the rows so far. Needs the
    ``hdf5`` extra, which installs ``h5py``; numpy stays the only runtime
    dependency.

    Args:
        file: A binary file that is readable, seekable and writable, such as
            ``open(path, "w+b")`` or ``io.BytesIO()``. It is never closed.

    Raises:
        TypeError: If ``file`` cannot be written to, such as a path, or is text.
    """

    def __init__(self, file: typing.Any) -> None:
        """Keep the file, which must be binary."""
        super().__init__(file)

        if isinstance(file, io.TextIOBase):
            raise TypeError(f"HDF5 needs a binary file, not {file!r}.")

        self._h5: typing.Any = None
        self._rows = 0
        self._names: tuple[str, ...] = ()

    def start(self, meta: Meta, dtype: np.dtype[np.void]) -> None:
        """Create the datasets and write the run data known so far.

        Args:
            meta: The run data known so far.
            dtype: Layout of the rows.

        Raises:
            ImportError: If h5py is not installed.
            RuntimeError: If the file already holds a run.
            ValueError: If the file is closed, or not readable, seekable or
                writable.
        """
        h5py = _h5py()
        super().start(meta, dtype)
        readable = getattr(self.file, "readable", None)
        seekable = getattr(self.file, "seekable", None)

        if readable is None or seekable is None or not (readable() and seekable()):
            raise ValueError(f"HDF5 needs a readable, seekable file: {self.file!r}.")

        self._h5 = h5py.File(self.file, "w")
        self._h5.create_dataset(
            "meta",
            data=json.dumps(_jsonable(meta)),
            dtype=h5py.string_dtype("utf-8"),
        )
        data = self._h5.create_group("data")
        data.attrs["spec"] = json.dumps(_spec(dtype))
        self._names = tuple(dtype.names or ())

        for name in self._names:
            field = dtype[name]
            data.create_dataset(
                name,
                shape=(0, *field.shape),
                maxshape=(None, *field.shape),
                chunks=(64, *field.shape),
                dtype=_h5_dtype(h5py, field.base),
            )

        self._sync()

    def _write(self, row: Rows, X: typing.Any, F: typing.Any, mask: typing.Any) -> None:
        """Append the row and its snapshot, then flush them."""
        data = self._h5["data"]

        for name in self._names:
            column = data[name]
            column.resize(self._rows + 1, axis=0)
            column[self._rows] = row[name]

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

    def finish(self, tracker: "Tracker") -> None:
        """Write the final run data and close the h5py file, not the file given.

        Args:
            tracker: The tracker, with the complete data of the run.
        """
        if self._h5 is None:
            return

        h5 = self._h5
        self._h5 = None

        try:
            h5py = _h5py()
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
        finally:
            h5.close()
            self._flush()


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
        raise ValueError(f"Not a run history of schema {SCHEMA}.")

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


def _last_per_epoch(data: Rows) -> Rows:
    """Drop the rows a later row of the same epoch replaced."""
    return data[_kept(data["epoch"])]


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

    data = _last_per_epoch(_table(rows, dtype))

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

    return Run(
        meta,
        _last_per_epoch(_table(rows, dtype)),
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
        data = _read_table(h5py, stored["data"])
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
        ValueError: If the content is not a run history.
    """
    if not callable(getattr(file, "read", None)):
        raise TypeError(f"`load` takes an open file, not {file!r}.")

    content = file.read()

    if isinstance(content, bytes):
        if content.startswith(b"PK"):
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

    raise ValueError("Not a run history: expected npz, jsonl or csv content.")
