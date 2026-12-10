"""The recorder of a run (`cm.Tracker`)."""

import collections
import math
import typing

import numpy as np

from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType
from cmenpy.history.declare import BUILTIN_COLUMNS, Declaration, count, declaration_of
from cmenpy.history.meta import Meta
from cmenpy.history.storage import (
    JSONL,
    NPZ,
    FileStorage,
    Storage,
    events_dtype,
    is_text,
    to_frame,
    trace_dtype,
)
from cmenpy.history.views import Front, State, read_only
from cmenpy.kernel import KernelBuffer
from cmenpy.target import TargetFunction
from cmenpy.terminator import EpochRecord

# ``id`` of every metrics instance recording a run.
_RECORDING: set[int] = set()


def _data_dtype(m: int, declared: Declaration) -> np.dtype[np.void]:
    """Layout of a data row; ``best``, ``mean`` and ``std`` hold ``m`` values.

    The columns of ``declared`` (records, then metrics) follow the built-in ones.
    """
    shape = () if m == 1 else (m,)
    integers = ("epoch", "nfe", "pop_size", "best_index", "front_size", "stall")
    fields: list[tuple[typing.Any, ...]] = [
        (
            name,
            np.int64 if name in integers else np.float64,
            shape if name in ("best", "mean", "std") else (),
        )
        for name in BUILTIN_COLUMNS
    ]
    fields += [(name, np.float64) for name in declared.records]
    fields += [
        (name, np.float64, shape if per_objective else ())
        for name, per_objective in declared.metrics
    ]

    return np.dtype(fields)


def _best_row(buff: KernelBuffer) -> int:
    """Buffer row of the best active, scored individual, or ``-1``."""
    scored = buff.mask[:] & ~np.isnan(buff.raw[:, 0])

    return int(buff.idx.best) if scored.any() else -1


class _Entry(typing.NamedTuple):
    """One kept boundary: its data row and, with snapshots, the population."""

    row: tuple[typing.Any, ...]
    X: NDArrayType | None = None
    F: NDArrayType | None = None
    mask: NDArrayType | None = None


class Tracker:
    """Records a run: pass it to `solve` as ``history=``.

    A data row is taken after initialization (``epoch == -1``) and after each
    epoch. Each `solve` starts afresh, so a `Tracker` can be reused, but it, and
    its metrics instance, record one run at a time. A run that leaves its loop
    early, or evaluates after it, ends with a row of the final state. Calling
    ``ctx.target`` from several threads is not supported.

    The rows are kept in RAM and, with a ``target``, also written out. A file is
    flushed but never closed, holds one run, and can be read back with
    `cm.history.load`. A text file (one with an ``encoding``) is written as
    jsonl, one line per kept row as the run goes; any other file as npz, once,
    when the run ends. A seekable file must be empty.

    Args:
        target: ``None`` for RAM only, an open file, or a `cm.Storage` such as
            `cm.CSV`. Paths are not accepted.
        every: Keep every ``every``-th boundary; the one after initialization
            is the first. The last epoch, and the row at which a terminator,
            callback or budget stops the run, are always kept.
        keep_last: Keep only the last ``keep_last`` rows, or ``None`` for all.
            It limits RAM and an npz file, not what a streamed file or a custom
            `cm.Storage` receives.
        snapshots: ``True`` also keeps the active rows at each kept boundary,
            ``"buffer"`` every row of the buffer and the active mask.
        metrics: An instance of a `cm.metrics` class, which adds columns to
            `data` and fills `events`. Its time counts towards ``elapsed``.

    Attributes:
        metrics: The metrics instance, or ``None``.
        every: Boundary interval of the kept rows.
        keep_last: Number of most recent rows kept, or ``None`` for all.
        snapshots: ``False``, ``True`` or ``"buffer"``.

    Raises:
        TypeError: If ``target`` cannot be written to, ``every`` or
            ``keep_last`` is not an integer, or ``metrics`` is not an instance
            of a metrics class.
        ValueError: If one of them is below 1, ``snapshots`` is unknown, or the
            format cannot hold the snapshots or hooks asked for.
    """

    def __init__(
        self,
        target: typing.Any = None,
        *,
        every: int = 1,
        keep_last: int | None = None,
        snapshots: bool | typing.Literal["buffer"] = False,
        metrics: typing.Any = None,
    ) -> None:
        """Validate the retention settings and the destination."""
        declared = Declaration((), (), ())

        if metrics is not None:
            found = declaration_of(metrics)

            if found is None:
                raise TypeError(
                    f"`metrics` takes an instance of a cm.metrics class, not {metrics!r}."
                )

            declared = found

        if not (isinstance(snapshots, bool) or snapshots == "buffer"):
            raise ValueError(
                f"`snapshots` must be False, True or 'buffer', not {snapshots!r}."
            )

        self.metrics = metrics
        self.__declared = declared
        self.every = count("every", every)
        self.keep_last = None if keep_last is None else count("keep_last", keep_last)
        self.snapshots = snapshots
        storage: Storage | None = None

        if isinstance(target, Storage):
            storage = target
        elif is_text(target):
            storage = JSONL(target)
        elif target is not None:
            storage = NPZ(target)

        if storage is not None:
            if snapshots and not storage._accepts_snapshots:
                raise ValueError(
                    "Snapshots need a binary (npz) file, cm.HDF5 or RAM only."
                )

            if declared.hooks and not storage._accepts_hooks:
                raise ValueError("csv cannot hold the events of hooks.")

        self.__storage = storage
        self.__entries: collections.deque[_Entry] = collections.deque(
            maxlen=self.keep_last
        )
        self.__trace: list[typing.Any] = []
        self.__events: list[tuple[str, int, float]] = []
        # What `ctx.record` wrote since the last boundary.
        self.__records: dict[str, float] = {}
        self.__space: BaseDecoder | None = None
        self.__m = 1
        # ``(max_pop, ndim)`` of the buffer.
        self.__shape = (0, 0)
        self.__values: dict[str, typing.Any] = {}
        self.__meta: Meta | None = None
        self.__front: Front | None = None
        # Held only while a run is being recorded.
        self.__buff: KernelBuffer | None = None
        self.__target: TargetFunction | None = None

    @property
    def file(self) -> typing.Any:
        """The file written to, or ``None``."""
        storage = self.__storage

        return storage.file if isinstance(storage, FileStorage) else None

    def to_pandas(self) -> typing.Any:
        """Return `data` as a ``pandas.DataFrame``; pandas is optional.

        Returns:
            One column per field, ``name_0``, ... for per-objective fields.

        Raises:
            ImportError: If pandas is not installed.
        """
        return to_frame(self.data)

    @property
    def data(self) -> NDArrayType:
        """The kept rows of the last run, as a structured array."""
        rows = [entry.row for entry in self.__entries]

        return np.array(rows, dtype=_data_dtype(self.__m, self.__declared))

    @property
    def trace(self) -> NDArrayType:
        """One ``(nfe, best)`` row per improvement of the last run.

        With several objectives, one ``(nfe, F)`` row per point that the Pareto
        archive admitted and kept through its capacity thinning. A vectorized
        block is offered whole, so a row that a later row of the same block
        dominates is not listed; a row-wise objective offers each row alone.
        """
        return np.array(self.__trace, dtype=trace_dtype(self.__m))

    @property
    def events(self) -> NDArrayType:
        """One ``(name, nfe, value)`` row per hook result; empty without hooks."""
        width = max((len(hook.name) for hook in self.__declared.hooks), default=1)

        return np.array(self.__events, dtype=events_dtype(width))

    @property
    def meta(self) -> Meta | None:
        """Data of the last run, or ``None`` before the first one.

        ``best_index`` is the buffer row of the best individual left in the
        population at the end, which need not hold ``best``.
        """
        return self.__meta

    @property
    def front(self) -> Front | None:
        """Final Pareto front; ``None`` with one objective."""
        return self.__front

    @property
    def X(self) -> typing.Any:
        """Solutions per kept row.

        A list of ``(pop, ndim)`` arrays with ``snapshots=True``, an array of
        shape ``(rows, max_pop, ndim)`` with ``"buffer"``, else empty.
        """
        values = [entry.X for entry in self.__entries if entry.X is not None]

        if self.snapshots != "buffer":
            return values

        return np.array(values).reshape(len(values), *self.__shape)

    @property
    def F(self) -> typing.Any:
        """Fitness per kept row, laid out as `X` (``m`` values per individual)."""
        values = [entry.F for entry in self.__entries if entry.F is not None]

        if self.snapshots != "buffer":
            return values

        shape = self.__shape[:1] if self.__m == 1 else (self.__shape[0], self.__m)

        return np.array(values).reshape(len(values), *shape)

    @property
    def mask(self) -> NDArrayType | None:
        """Active rows per kept row with ``snapshots="buffer"``, else ``None``."""
        if self.snapshots != "buffer":
            return None

        values = [entry.mask for entry in self.__entries]

        return np.array(values, dtype=bool).reshape(len(values), self.__shape[0])

    def _start(
        self,
        values: dict[str, typing.Any],
        buff: KernelBuffer,
        target: TargetFunction,
        trace: list[typing.Any],
        events: list[tuple[str, int, float]],
        space: BaseDecoder | None,
    ) -> None:
        """Drop the previous run and begin recording one.

        Args:
            values: The run data known before the run.
            buff: The population buffer of the run.
            target: The objective wrapper of the run.
            trace: The list the wrapper appends improvements to.
            events: The list hook results are appended to.
            space: Decoder of a combinatorial space, or ``None``.

        Raises:
            RuntimeError: If this tracker, or its metrics instance, is already
                recording a run, or its file already holds one or is not empty.
            ValueError: If its file is closed or not writable.
        """
        if self.__buff is not None:
            raise RuntimeError(
                "This tracker is already recording a run; give a nested or "
                "concurrent solve its own cm.Tracker."
            )

        if self.metrics is not None and id(self.metrics) in _RECORDING:
            raise RuntimeError(
                "This metrics instance is already recording another run; "
                "give each cm.Tracker its own instance."
            )

        meta = Meta(values)

        # Before anything changes: a refusal leaves the previous run in place.
        if self.__storage is not None:
            self.__storage.start(meta, _data_dtype(buff.m, self.__declared))

        if self.metrics is not None:
            _RECORDING.add(id(self.metrics))

        self.__entries.clear()
        self.__values = values
        self.__meta = meta
        self.__front = None
        self.__buff = buff
        self.__target = target
        self.__trace = trace
        self.__events = events
        self.__records = {}
        self.__space = space
        self.__m = buff.m
        self.__shape = (len(buff.raw), buff.raw.shape[1] - buff.m)

    def _initialize(self) -> None:
        """Run the ``initialize`` of the metrics, before any evaluation."""
        initialize = getattr(self.metrics, "initialize", None)

        if initialize is not None:
            initialize(self.__state(-1, 0, math.nan))

    def _record(self, values: dict[str, typing.Any]) -> None:
        """Store the values of ``ctx.record`` for the row of the next boundary.

        Without metrics every name is undeclared, so any name raises.

        Args:
            values: Value of each ``cm.Record`` field.

        Raises:
            ValueError: If a name is not a ``cm.Record`` field of the metrics.
        """
        unknown = [name for name in values if name not in self.__declared.records]

        if unknown:
            raise ValueError(f"Not cm.Record fields of the metrics: {unknown}.")

        for name, value in values.items():
            self.__records[name] = float(value)

    def _next(self) -> None:
        """Forget the recorded values: the run goes on past a boundary."""
        self.__records.clear()

    def __state(self, epoch: int, nfe: int, best: float) -> State:
        """Build the read-only view of the run handed to the metrics."""
        buff, target = self.__buff, self.__target
        assert buff is not None and target is not None

        archive = target.archive

        return State(
            epoch=epoch,
            nfe=nfe,
            best=best,
            bounds=target.bounds,
            space=self.__space,
            sense=buff.sense,
            _raw=read_only(buff.raw),
            _mask=np.array(buff.mask[:], dtype=bool),
            # The archive replaces its arrays and never edits them.
            _front=(
                None
                if archive is None
                else Front(read_only(archive._F), read_only(archive._X))
            ),
        )

    def __custom(
        self, record: EpochRecord, replaced: tuple[typing.Any, ...] | None
    ) -> tuple[typing.Any, ...]:
        """The record and metric columns of a kept row."""
        declared = self.__declared
        values: list[typing.Any] = [
            self.__records.get(
                name,
                math.nan if replaced is None else replaced[len(BUILTIN_COLUMNS) + i],
            )
            for i, name in enumerate(declared.records)
        ]

        if not declared.metrics:
            return tuple(values)

        # With several objectives `record.best` is already NaN.
        state = self.__state(record.epoch, record.nfe, record.best)

        for name, per_objective in declared.metrics:
            size = self.__m if per_objective else 1
            value = np.asarray(getattr(self.metrics, name)(state), dtype=float)

            if value.size != size:
                raise ValueError(
                    f"Metric '{name}' returned {value.size} values, not {size}."
                )

            values.append(value.reshape(()) if size == 1 else value.reshape(size))

        return tuple(values)

    def _behind(self, nfe: int) -> bool:
        """Whether evaluations were spent since the last kept row."""
        kept = self.__entries[-1].row[1] if self.__entries else 0

        return bool(nfe > kept)

    def _add(self, record: EpochRecord, final: bool) -> bool:
        """Keep the row of one boundary if the retention settings ask for it.

        Args:
            record: The record taken at the boundary.
            final: ``True`` for the record a run stops at, which is always kept.
                It replaces a kept row of the same epoch.

        Returns:
            ``True`` when the row was kept.
        """
        last = record.epoch == self.__values["epochs"] - 1

        if not (final or last or (record.epoch + 1) % self.every == 0):
            return False

        buff, target = self.__buff, self.__target
        assert buff is not None and target is not None

        m = self.__m
        mask = np.array(buff.mask[:], dtype=bool)
        archive = target.archive
        best: typing.Any = record.best
        mean: typing.Any = record.mean
        std: typing.Any = record.std
        best_index, front_size = -1, 0

        if archive is None:
            best_index = _best_row(buff)
        else:
            front_size = archive.size
            best = record.ideal
            scored = buff.raw[mask, :m]
            scored = scored[~np.isnan(scored).any(axis=1)]
            mean = std = (math.nan,) * m

            if len(scored):
                # Infinite scores give a nan or inf statistic, not a warning.
                with np.errstate(invalid="ignore"):
                    mean, std = scored.mean(axis=0), scored.std(axis=0)

        wall_time, stall = record.wall_time, record.stall
        replaced = None

        if final and self.__entries and self.__entries[-1].row[0] == record.epoch:
            replaced = self.__entries[-1].row
            # The epoch ran once: keep its time, and do not count it twice.
            wall_time = replaced[BUILTIN_COLUMNS.index("wall_time")]
            stall = min(stall, replaced[BUILTIN_COLUMNS.index("stall")])

        row = (
            record.epoch,
            record.nfe,
            best,
            mean,
            std,
            record.pop_size,
            best_index,
            front_size,
            wall_time,
            record.elapsed,
            stall,
            record.stall_time,
            *self.__custom(record, replaced),
        )

        if replaced is not None:
            self.__entries.pop()

        entry = _Entry(row)

        if self.snapshots:
            full = self.snapshots == "buffer"
            # A boolean index copies, as does `copy`.
            rows = buff.raw.copy() if full else buff.raw[mask]
            F = rows[:, 0] if m == 1 else rows[:, :m]
            entry = _Entry(row, rows[:, m:], F, mask if full else None)

        self.__entries.append(entry)

        if self.__storage is not None:
            written = np.array(row, dtype=_data_dtype(m, self.__declared))
            written.setflags(write=False)
            self.__storage._write(written, entry.X, entry.F, entry.mask)

        return True

    def _finish(self, reason: str | None) -> None:
        """Complete the run data and release the run.

        Args:
            reason: Why the run stopped, or ``None`` if it raised.
        """
        buff, target = self.__buff, self.__target
        assert buff is not None and target is not None

        _RECORDING.discard(id(self.metrics))
        archive = target.archive
        best, best_index = math.nan, -1

        if archive is None:
            found = target.best

            if found is not None:
                best = found[0]

            best_index = _best_row(buff)
        else:
            self.__front = Front(archive.F, archive.X)

        self.__meta = Meta(
            {
                **self.__values,
                "reason": reason,
                "nfe": target.nfe,
                "best": best,
                "best_index": best_index,
            }
        )
        self.__buff = self.__target = None

        # Last, so the tracker is free again even if the storage raises.
        if self.__storage is not None:
            self.__storage.finish(self)
