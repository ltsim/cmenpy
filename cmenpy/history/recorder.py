"""The recorder of a run (`cm.Tracker`)."""

import collections
import math
import typing

import numpy as np

from cmenpy.hints import NDArrayType
from cmenpy.history.meta import Meta
from cmenpy.kernel import KernelBuffer
from cmenpy.target import TargetFunction
from cmenpy.terminator import EpochRecord

_EVENTS = np.dtype([("name", "U64"), ("nfe", np.int64), ("value", np.float64)])


def _data_dtype(m: int) -> np.dtype[np.void]:
    """Layout of a data row; ``best``, ``mean`` and ``std`` hold ``m`` values."""
    shape = () if m == 1 else (m,)
    fields: list[tuple[typing.Any, ...]] = [
        ("epoch", np.int64),
        ("nfe", np.int64),
        ("best", np.float64, shape),
        ("mean", np.float64, shape),
        ("std", np.float64, shape),
        ("pop_size", np.int64),
        ("best_index", np.int64),
        ("front_size", np.int64),
        ("wall_time", np.float64),
        ("elapsed", np.float64),
        ("stall", np.int64),
        ("stall_time", np.float64),
    ]

    return np.dtype(fields)


def _trace_dtype(m: int) -> np.dtype[np.void]:
    """Layout of a trace row."""
    value = ("best", np.float64) if m == 1 else ("F", np.float64, (m,))

    return np.dtype([("nfe", np.int64), value])


def _count(name: str, value: typing.Any) -> int:
    """Return ``value`` as an ``int`` of 1 or more, rejecting anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an integer, not {value!r}.")

    if value < 1:
        raise ValueError(f"`{name}` must be at least 1, not {value}.")

    return int(value)


def _best_row(buff: KernelBuffer) -> int:
    """Buffer row of the best active, scored individual, or ``-1``."""
    scored = buff.mask[:] & ~np.isnan(buff.raw[:, 0])

    return int(buff.idx.best) if scored.any() else -1


class Front(typing.NamedTuple):
    """The final Pareto front of a multiobjective run.

    Attributes:
        F: Objectives, ``(k, m)``.
        X: The stored rows, ``(k, ndim)``; not decoded.
    """

    F: NDArrayType
    X: NDArrayType


class _Entry(typing.NamedTuple):
    """One kept boundary: its data row and, with snapshots, the population."""

    row: tuple[typing.Any, ...]
    X: NDArrayType | None = None
    F: NDArrayType | None = None
    mask: NDArrayType | None = None


class Tracker:
    """Records a run in RAM: pass it to `solve` as ``history=``.

    A data row is taken after initialization (``epoch == -1``) and after each
    epoch. Each `solve` starts afresh, so a `Tracker` can be reused.

    Args:
        storage: Destination of the rows. Only ``None``, RAM, for now.
        every: Keep every ``every``-th boundary; the one after initialization
            is the first. The last epoch, and the row at which a terminator,
            callback or budget stops the run, are always kept.
        keep_last: Keep only the last ``keep_last`` rows, or ``None`` for all.
        snapshots: ``True`` also keeps the active rows at each kept boundary,
            ``"buffer"`` every row of the buffer and the active mask.
        metrics: Reserved for custom metrics; only ``None`` for now.

    Attributes:
        metrics: Always ``None`` for now.
        every: Boundary interval of the kept rows.
        keep_last: Number of most recent rows kept, or ``None`` for all.
        snapshots: ``False``, ``True`` or ``"buffer"``.

    Raises:
        TypeError: If ``every`` or ``keep_last`` is not an integer.
        ValueError: If one of them is below 1, or ``snapshots`` is unknown.
        NotImplementedError: If ``storage`` or ``metrics`` is not ``None``.
    """

    def __init__(
        self,
        storage: None = None,
        *,
        every: int = 1,
        keep_last: int | None = None,
        snapshots: bool | typing.Literal["buffer"] = False,
        metrics: None = None,
    ) -> None:
        """Validate the retention settings."""
        if storage is not None:
            raise NotImplementedError("Only RAM storage is available for now.")

        if metrics is not None:
            raise NotImplementedError("Custom metrics are not available yet.")

        if not (isinstance(snapshots, bool) or snapshots == "buffer"):
            raise ValueError(
                f"`snapshots` must be False, True or 'buffer', not {snapshots!r}."
            )

        self.metrics = metrics
        self.every = _count("every", every)
        self.keep_last = None if keep_last is None else _count("keep_last", keep_last)
        self.snapshots = snapshots
        self.__entries: collections.deque[_Entry] = collections.deque(
            maxlen=self.keep_last
        )
        self.__trace: list[typing.Any] = []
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
    def data(self) -> NDArrayType:
        """The kept rows of the last run, as a structured array."""
        rows = [entry.row for entry in self.__entries]

        return np.array(rows, dtype=_data_dtype(self.__m))

    @property
    def trace(self) -> NDArrayType:
        """One ``(nfe, best)`` row per improvement of the last run.

        With several objectives, one ``(nfe, F)`` row per point that entered
        the Pareto archive.
        """
        return np.array(self.__trace, dtype=_trace_dtype(self.__m))

    @property
    def events(self) -> NDArrayType:
        """One ``(name, nfe, value)`` row per hook result; empty without hooks."""
        return np.empty(0, dtype=_EVENTS)

    @property
    def meta(self) -> Meta | None:
        """Data of the last run, or ``None`` before the first one."""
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
    ) -> None:
        """Drop the previous run and begin recording one.

        Args:
            values: The run data known before the run.
            buff: The population buffer of the run.
            target: The objective wrapper of the run.
            trace: The list the wrapper appends improvements to.
        """
        self.__entries.clear()
        self.__values = values
        self.__meta = Meta(values)
        self.__front = None
        self.__buff = buff
        self.__target = target
        self.__trace = trace
        self.__m = buff.m
        self.__shape = (len(buff.raw), buff.raw.shape[1] - buff.m)

    def _add(self, record: EpochRecord, final: bool) -> bool:
        """Keep the row of one boundary if the retention settings ask for it.

        Args:
            record: The record taken at the boundary.
            final: ``True`` for the record a run stops at, which is always kept.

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

        row = (
            record.epoch,
            record.nfe,
            best,
            mean,
            std,
            record.pop_size,
            best_index,
            front_size,
            record.wall_time,
            record.elapsed,
            record.stall,
            record.stall_time,
        )

        if not self.snapshots:
            self.__entries.append(_Entry(row))
            return True

        full = self.snapshots == "buffer"
        # A boolean index copies, as does `copy`.
        rows = buff.raw.copy() if full else buff.raw[mask]
        F = rows[:, 0] if m == 1 else rows[:, :m]
        self.__entries.append(_Entry(row, rows[:, m:], F, mask if full else None))

        return True

    def _finish(self, reason: str | None) -> None:
        """Complete the run data and release the run.

        Args:
            reason: Why the run stopped, or ``None`` if it raised.
        """
        buff, target = self.__buff, self.__target
        assert buff is not None and target is not None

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
