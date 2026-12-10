"""Per-run boundary monitor (`RunMonitor`): builds the `EpochRecord` and asks the user's hooks."""

import math
import time
import typing

import numpy as np

from cmenpy.hints.option import RunSense, SenseType
from cmenpy.history import Tracker
from cmenpy.kernel import KernelBuffer
from cmenpy.target import MultiObjectiveTargetFunction, TargetFunction
from cmenpy.terminator import BaseTerminator, EpochRecord

#: A callback receives every `EpochRecord`; a truthy return value stops the run.
RunCallback: typing.TypeAlias = typing.Callable[[EpochRecord], typing.Any]


class RunMonitor:
    """Watches one run at each epoch boundary and decides whether it stops.

    Built once per run by `MainContextManager`, which passes it to the epoch
    iterator only when a terminator, callback or history is given, so an
    unmonitored run never reaches this code.

    Args:
        terminator: The stopping criterion, or ``None``.
        callback: Called with every record; a truthy return stops the run.
        target: The run's objective wrapper (source of the best fitness).
        buff: The population buffer (source of the population statistics).
        sense: ``"min"`` or ``"max"``, or one per objective. With several,
            a record has NaN ``best``, ``mean`` and ``std``, and the stall
            counters restart whenever the Pareto archive changes.
        history: Records the run, or ``None``.

    Attributes:
        reason: Why the run stopped at a boundary, or ``None`` if it has not.
        elapsed: Seconds since `start`.
    """

    # Per-run state, set by `start`.
    __started: float
    __improved: float
    __best: float
    __stall: int
    __changes: int
    __reason: str | None

    def __init__(
        self,
        terminator: BaseTerminator | None,
        callback: RunCallback | None,
        target: TargetFunction,
        buff: KernelBuffer,
        sense: RunSense,
        history: Tracker | None = None,
    ) -> None:
        """Store the hooks and the resources the records are read from."""
        self.__terminator = terminator
        self.__callback = callback
        self.__target = target
        self.__buff = buff
        self.__sense = sense
        self.__history = history

    @property
    def reason(self) -> str | None:
        """Why the run stopped at a boundary, or ``None`` if it has not."""
        return self.__reason

    @property
    def elapsed(self) -> float:
        """Seconds since `start`."""
        return time.perf_counter() - self.__started

    def start(self) -> None:
        """Reset the per-run state and start the terminator."""
        self.__started = time.perf_counter()
        self.__improved = self.__started
        self.__best = math.nan
        self.__stall = 0
        self.__changes = 0
        self.__reason = None

        if self.__terminator is not None:
            self.__terminator.start()

    def finish(self) -> None:
        """Finish the terminator; called once after the run, even on error."""
        if self.__terminator is not None:
            self.__terminator.finish()

    def observe(self, epoch: int, wall_time: float) -> bool:
        """Take a record at a boundary and report whether the run must stop.

        The callback runs first and sees the record; the terminator is only
        asked when the callback did not stop the run.

        Args:
            epoch: The epoch just finished, or ``-1`` after initialization.
            wall_time: Seconds the epoch body took (``0.0`` for ``-1``).

        Returns:
            ``True`` when the run must stop; the reason is then in `reason`.
        """
        record = self.__record(epoch, wall_time)
        kept = self.__keep(record, final=False)

        reason = None

        if self.__callback is not None and self.__callback(record):
            reason = "callback"
        elif self.__terminator is not None:
            # A multiobjective run passes its tuple; terminators that compare
            # fitness were refused before it started.
            sense = typing.cast(SenseType, self.__sense)
            reason = self.__terminator.check(record, sense)

        if reason is None:
            if self.__history is not None:
                self.__history._next()

            return False

        self.__reason = reason

        # The stopping record is kept whatever the tracker's `every` says.
        if not kept:
            self.__keep(record, final=True)

        return True

    def last(self, epoch: int, wall_time: float) -> None:
        """Give the callback the record of a run cut short by its budget.

        The run is already stopping, so the return value is ignored.
        """
        record = self.close(epoch, wall_time)

        if self.__callback is not None:
            self.__callback(record)

    def close(self, epoch: int, wall_time: float) -> EpochRecord:
        """Take and keep the record of the final state, without the callback."""
        record = self.__record(epoch, wall_time)
        self.__keep(record, final=True)

        return record

    def __keep(self, record: EpochRecord, final: bool) -> bool:
        """Hand the record to the tracker; ``True`` when it kept it."""
        history = self.__history

        return history is not None and history._add(record, final)

    def __record(self, epoch: int, wall_time: float) -> EpochRecord:
        """Build the `EpochRecord` for the current state of the run."""
        now = time.perf_counter()
        found = self.__target.best

        if found is not None:
            value = found[0]
            held = self.__best
            improved = math.isnan(held) or (
                value < held if self.__sense == "min" else value > held
            )

            if improved:
                self.__best = value
                self.__stall = 0
                self.__improved = now
            else:
                self.__stall += 1

        mask = self.__buff.mask[:]
        archive = self.__target.archive
        ideal = None

        if isinstance(self.__target, MultiObjectiveTargetFunction):
            ideal = self.__target.ideal

        if archive is None:
            fitness = self.__buff.raw[:, 0][mask]
            scored = fitness[~np.isnan(fitness)]
        else:
            scored = np.empty(0)

            # Progress is a changed archive; `best` stays NaN.
            if archive.changes > self.__changes:
                self.__changes = archive.changes
                self.__stall = 0
                self.__improved = now
            elif self.__changes:
                self.__stall += 1

        if scored.size:
            # Infinite scores give a nan or inf statistic, not a warning.
            with np.errstate(invalid="ignore"):
                mean, std = float(scored.mean()), float(scored.std())
        else:
            mean = std = math.nan

        return EpochRecord(
            epoch=epoch,
            nfe=self.__target.nfe,
            best=self.__best,
            mean=mean,
            std=std,
            pop_size=int(np.count_nonzero(mask)),
            wall_time=wall_time,
            elapsed=now - self.__started,
            stall=self.__stall,
            stall_time=now - self.__improved,
            ideal=ideal,
        )
