"""Run history (`cm.history`): `EpochRecord` s kept in RAM and written to jsonl, csv or npz files.

Pass ``history=True`` to `solve` to keep the records in memory, a path to also
write them, or a `History` to control retention. Read a file back with `load`.
"""

import collections
import csv
import dataclasses
import importlib
import json
import os
import pathlib
import typing

import numpy as np

from cmenpy.hints import NDArrayType
from cmenpy.kernel import KernelSize
from cmenpy.terminator import EpochRecord

#: Version of the file layout; `load` rejects any other value.
SCHEMA = 1

#: Column order of every format: the numeric fields of `EpochRecord`. The
#: multiobjective ``ideal`` point is a tuple, so it is not written to files.
FIELDS: tuple[str, ...] = tuple(
    field.name for field in dataclasses.fields(EpochRecord) if field.name != "ideal"
)

_INTS = frozenset({"epoch", "nfe", "pop_size", "stall"})
_TEXT = (".jsonl", ".csv")
_SUFFIXES = (*_TEXT, ".npz")


def _plain(record: EpochRecord) -> list[int | float]:
    """The record as plain Python numbers, in `FIELDS` order."""
    return [
        int(getattr(record, name)) if name in _INTS else float(getattr(record, name))
        for name in FIELDS
    ]


def _json_default(value: typing.Any) -> typing.Any:
    """Turn a NumPy value of the header (seed, epochs, ...) into a Python one."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()

    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _record(values: typing.Mapping[str, typing.Any]) -> EpochRecord:
    """Build an `EpochRecord` from a parsed row, restoring the integer fields."""
    fields: dict[str, typing.Any] = {
        name: int(values[name]) if name in _INTS else float(values[name])
        for name in FIELDS
    }

    return EpochRecord(**fields)


def header(
    *,
    alias: str,
    seed: int | None,
    sense: str | typing.Sequence[str],
    lows: NDArrayType,
    ups: NDArrayType,
    epochs: int,
    size: KernelSize,
) -> dict[str, typing.Any]:
    """Describe a run: the metadata stored first in every history file.

    Args:
        alias: The model name.
        seed: The random seed of the run, or ``None``.
        sense: ``"min"`` or ``"max"``, or one of them per objective.
        lows: Lower bound of each dimension.
        ups: Upper bound of each dimension.
        epochs: Total number of epochs.
        size: The population size and its allowed range.

    Returns:
        The header; `History.start` serializes it, NumPy values included.
    """
    # Imported here: the package imports this module while it is being built.
    import cmenpy

    return {
        "schema": SCHEMA,
        "version": cmenpy.__version__,
        "alias": alias,
        "seed": seed,
        "sense": sense,
        "bounds": [[low, up] for low, up in zip(lows.tolist(), ups.tolist())],
        "epochs": epochs,
        "pop_size": size.size,
        "pop_range": [size.min, size.max],
    }


class History:
    """Keeps the `EpochRecord` s of a run in RAM and, optionally, writes them to a file.

    Each `solve` starts a fresh history, so a `History` can be reused. The
    file is chosen by its suffix. ``.jsonl`` and ``.csv`` are streamed one
    line per record, so a partial run is still readable. ``.npz`` is written
    once, when the run ends, and is the only format that can hold snapshots.

    Args:
        path: File to write, or ``None`` to keep the records in RAM only.
        every: Keep every ``every``-th boundary; the one after initialization
            is the first. The record at which a terminator, callback or budget
            stops the run is always kept.
        keep_last: Keep only the last ``keep_last`` records in RAM and in an
            npz file. Streamed files keep every kept record.
        snapshots: Also keep the solutions and fitness of the active rows at
            each kept boundary. Needs an npz file or RAM only.

    Attributes:
        path: The file to write, or ``None``.
        every: Boundary interval of the kept records.
        keep_last: Number of most recent records kept, or ``None`` for all.
        snapshots: Whether the active rows are kept at each boundary.

    Raises:
        ValueError: If the suffix of ``path`` is not ``.jsonl``, ``.csv`` or
            ``.npz``, if snapshots are asked for with a text format, or if
            ``every`` or ``keep_last`` is below 1.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        every: int = 1,
        keep_last: int | None = None,
        snapshots: bool = False,
    ) -> None:
        """Validate the retention settings and the file format."""
        self.path = None if path is None else pathlib.Path(path)

        if self.path is not None and self.path.suffix not in _SUFFIXES:
            raise ValueError("History files must end in .jsonl, .csv or .npz.")

        if snapshots and self.path is not None and self.path.suffix in _TEXT:
            raise ValueError("Snapshots need an .npz file or RAM only.")

        if every < 1:
            raise ValueError("`every` must be at least 1.")

        if keep_last is not None and keep_last < 1:
            raise ValueError("`keep_last` must be at least 1.")

        self.every = every
        self.keep_last = keep_last
        self.snapshots = snapshots
        self.__meta: dict[str, typing.Any] = {}
        self.__entries: collections.deque[tuple[EpochRecord, NDArrayType | None]] = (
            collections.deque(maxlen=keep_last)
        )
        self.__stream: typing.TextIO | None = None
        self.__writer: typing.Any = None
        # Fitness columns of a snapshot row: 0, or a slice over the objectives.
        self.__fcol: int | slice = 0
        self.__xcol = slice(1, None)

    @property
    def records(self) -> list[EpochRecord]:
        """The kept records of the last run, oldest first."""
        return [record for record, _ in self.__entries]

    @property
    def run(self) -> "Run":
        """The last run as a `Run`, with snapshots when they were kept."""
        entries = list(self.__entries)
        snaps = [rows for _, rows in entries if rows is not None]

        return Run(
            meta=dict(self.__meta),
            records=[record for record, _ in entries],
            X=[rows[:, self.__xcol] for rows in snaps],
            F=[rows[:, self.__fcol] for rows in snaps],
        )

    def start(self, meta: dict[str, typing.Any]) -> None:
        """Begin a run: clear the RAM records and write the header.

        Args:
            meta: The header of the run, from `header`.

        Raises:
            FileNotFoundError: If the directory of ``path`` does not exist.
            TypeError: If ``meta`` cannot be written as JSON.
        """
        if self.path is not None and not self.path.parent.is_dir():
            raise FileNotFoundError(
                f"History directory {str(self.path.parent)!r} does not exist."
            )

        # Serialized before the file is opened, so a failure truncates nothing.
        text = json.dumps(meta, default=_json_default)
        self.__meta = json.loads(text)
        self.__entries.clear()

        sense = self.__meta.get("sense")
        m = len(sense) if isinstance(sense, list) else 1
        self.__fcol = slice(0, m) if m > 1 else 0
        self.__xcol = slice(m, None)

        if self.path is None or self.path.suffix == ".npz":
            return

        # Kept open across the epochs; `close` releases it.
        self.__stream = open(  # noqa: SIM115
            self.path, "w", encoding="utf-8", newline="", buffering=1
        )

        if self.path.suffix == ".csv":
            self.__stream.write(f"# {text}\n")
            self.__writer = csv.writer(self.__stream, lineterminator="\n")
            self.__writer.writerow(FIELDS)
        else:
            self.__stream.write(f"{text}\n")

    def add(
        self,
        record: EpochRecord,
        rows: NDArrayType | None,
        final: bool = False,
    ) -> bool:
        """Keep one boundary record, and write it if the file streams.

        Args:
            record: The record taken at the boundary.
            rows: The active rows (fitness first) when snapshots are
                kept, else ``None``.
            final: ``True`` for the record a run stops at, which is always
                kept whatever ``every`` says.

        Returns:
            ``True`` when the record was kept.
        """
        if not final and (record.epoch + 1) % self.every:
            return False

        self.__entries.append((record, rows))

        if self.__stream is None:
            return True

        values = _plain(record)

        if self.__writer is None:
            self.__stream.write(f"{json.dumps(dict(zip(FIELDS, values)))}\n")
        else:
            self.__writer.writerow(values)

        return True

    def close(self) -> None:
        """End the run: close the stream, or write the npz file."""
        if self.__stream is not None:
            self.__stream.close()
            self.__stream = None
            self.__writer = None

        if self.path is not None and self.path.suffix == ".npz":
            self.__write_npz()

    def __write_npz(self) -> None:
        """Write the kept records (and snapshots) to the npz file."""
        table = np.array(
            [_plain(record) for record, _ in self.__entries], dtype=np.float64
        ).reshape(-1, len(FIELDS))
        arrays: dict[str, typing.Any] = {
            "meta": np.array(json.dumps(self.__meta)),
            "records": table,
        }

        if self.snapshots:
            for i, (_, rows) in enumerate(self.__entries):
                if rows is not None:
                    arrays[f"x{i}"] = rows[:, self.__xcol]
                    arrays[f"f{i}"] = rows[:, self.__fcol]

        assert self.path is not None
        np.savez(self.path, **arrays)


#: What `solve` accepts for ``history``.
HistorySpec: typing.TypeAlias = bool | str | os.PathLike[str] | History | None


def NPZ(
    path: str | os.PathLike[str],
    *,
    every: int = 1,
    keep_last: int | None = None,
    snapshots: bool = False,
) -> History:
    """Return a `History` that writes an ``.npz`` file when the run ends.

    Args:
        path: The ``.npz`` file to write.
        every: Keep every ``every``-th boundary.
        keep_last: Keep only the last ``keep_last`` records.
        snapshots: Also keep the active rows at each kept boundary.

    Returns:
        The configured `History`.

    Raises:
        ValueError: If ``path`` does not end in ``.npz``.
    """
    if pathlib.Path(path).suffix != ".npz":
        raise ValueError("NPZ needs a path ending in .npz.")

    return History(path, every=every, keep_last=keep_last, snapshots=snapshots)


def resolve(history: HistorySpec) -> History | None:
    """Turn the ``history`` argument of `solve` into a `History`, or ``None``.

    Args:
        history: ``False``/``None`` for no history, ``True`` for RAM only, a
            path to write, or a `History` to use as given.

    Returns:
        The history of the run, or ``None``.
    """
    if history is None or history is False:
        return None

    if history is True:
        return History()

    if isinstance(history, History):
        return history

    return History(history)


@dataclasses.dataclass(frozen=True)
class Run:
    """A history read back from a file, or taken from a `History`.

    Attributes:
        meta: The header of the run, as stored.
        records: The records, oldest first.
        X: The solutions of the active rows per record; empty unless snapshots
            were kept.
        F: The fitness of the active rows per record, ``(pop, m)`` in a
            multiobjective run; empty unless snapshots were kept.
    """

    meta: dict[str, typing.Any]
    records: list[EpochRecord]
    X: list[NDArrayType]
    F: list[NDArrayType]

    def column(self, name: str) -> NDArrayType:
        """Return one field of every record as an array.

        Args:
            name: The name of an `EpochRecord` field.

        Returns:
            The values of that field, in record order.
        """
        return np.array([getattr(record, name) for record in self.records])

    def to_pandas(self) -> typing.Any:
        """Return the records as a ``pandas.DataFrame``.

        pandas is optional: it is imported only here.

        Returns:
            A frame with one row per record and one column per field.

        Raises:
            ImportError: If pandas is not installed.
        """
        pandas = importlib.import_module("pandas")

        return pandas.DataFrame.from_records(
            [dataclasses.asdict(record) for record in self.records],
            columns=list(FIELDS),
        )


def load(path: str | os.PathLike[str]) -> Run:
    """Read a history file written by `solve`.

    Args:
        path: A ``.jsonl``, ``.csv`` or ``.npz`` history file.

    Returns:
        The run stored in the file.

    Raises:
        ValueError: If the suffix is unknown, a text file has no metadata line,
            or the schema is not 1.
    """
    path = pathlib.Path(path)
    X: list[NDArrayType] = []
    F: list[NDArrayType] = []

    if path.suffix == ".npz":
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            rows = [dict(zip(FIELDS, row)) for row in data["records"].tolist()]

            if rows and "x0" in data.files:
                X = [data[f"x{i}"] for i in range(len(rows))]
                F = [data[f"f{i}"] for i in range(len(rows))]
    elif path.suffix == ".jsonl":
        lines = path.read_text(encoding="utf-8").splitlines()

        if not lines:
            raise ValueError("A jsonl history starts with a metadata line.")

        meta = json.loads(lines[0])
        rows = [json.loads(line) for line in lines[1:]]
    elif path.suffix == ".csv":
        lines = path.read_text(encoding="utf-8").splitlines()

        if not lines or not lines[0].startswith("# "):
            raise ValueError("A csv history starts with a '# ' metadata line.")

        meta = json.loads(lines[0][2:])
        rows = list(csv.DictReader(lines[1:]))
    else:
        raise ValueError("History files must end in .jsonl, .csv or .npz.")

    if meta.get("schema") != SCHEMA:
        raise ValueError(
            f"Unsupported history schema {meta.get('schema')!r}; expected {SCHEMA}."
        )

    return Run(meta, [_record(row) for row in rows], X, F)


__all__ = ["FIELDS", "NPZ", "SCHEMA", "History", "HistorySpec", "Run", "load"]
