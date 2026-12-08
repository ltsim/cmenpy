"""The epoch iterator (`EpochIteration`) driving a run."""

import time
import typing

from cmenpy.monitor import RunMonitor
from cmenpy.target import TargetFunction
from cmenpy.tracker import Tracker


class EpochIteration:
    """Epoch counter you iterate over; tracks per-epoch wall time and NFE.

    An ``EpochIteration`` is the ``epoch`` argument passed to a
    ``@cm.declare`` function (and the object behind ``ctx.epoch`` /
    ``ctx.epochs``). Iterating it yields ``0 .. epochs - 1`` and, when
    ``debug`` is enabled, records a `EpochHistory`
    snapshot after each epoch.

    When a ``monitor`` is given, iteration also takes a boundary record
    before the first epoch and after each body, and stops early when the
    monitor asks it to.

    Args:
        epochs: Total number of epochs; must be positive.
        tracker: Recorder populated each epoch when ``debug`` is true.
        target: Objective wrapper used to read the function-evaluation
            count (NFE).
        debug: Record a history snapshot per epoch. Default ``False``.
        monitor: Watches each boundary and may stop the run. Default ``None``.

    Attributes:
        current: Index of the epoch most recently yielded.
        max: Total number of epochs.
        completed: Epoch bodies that ran to the end.
        cpu_time: Wall-clock seconds spent in the most recent epoch body.
    """

    def __init__(
        self,
        epochs: int,
        tracker: Tracker,
        target: TargetFunction,
        debug: bool = False,
        monitor: RunMonitor | None = None,
    ):
        """Validate and store the epoch count and recording resources."""
        if epochs <= 0:
            raise ValueError("Epochs must be a positive integer.")

        self.__epochs: int = epochs
        self.__current_epoch: int = 0
        self.__completed: int = 0
        self.__cpu_time: float = 0
        self.__started: float | None = None
        self.__tracker: Tracker = tracker
        self.__target: TargetFunction = target
        self.__debug: bool = debug
        self.__monitor: RunMonitor | None = monitor

    def __iter__(self) -> typing.Iterator[int]:
        """Yield each epoch index, tracking wall time, history and stops."""
        monitor = self.__monitor

        if monitor is not None and monitor.observe(-1, 0.0):
            return

        for e in range(self.__epochs):
            self.__current_epoch = e

            self.__started = start = time.perf_counter()
            yield e
            self.__cpu_time = time.perf_counter() - start
            self.__started = None
            self.__completed = e + 1

            if self.__debug:
                self.__tracker.track(e, self.cpu_time, self.__target.nfe)

            if monitor is not None and monitor.observe(e, self.__cpu_time):
                return

    @property
    def current(self) -> int:
        """Index of the epoch most recently yielded."""
        return self.__current_epoch

    @property
    def max(self) -> int:
        """Total number of epochs."""
        return self.__epochs

    @property
    def completed(self) -> int:
        """Epoch bodies that ran to the end."""
        return self.__completed

    def unfinished(self) -> tuple[int, float]:
        """``(epoch, wall_time)`` of a run that stopped between two boundaries.

        Inside an epoch body this is that epoch and the time spent in it so
        far; otherwise the last finished epoch (``-1`` for initialization).
        """
        if self.__started is None:
            return self.__completed - 1, 0.0

        return self.__current_epoch, time.perf_counter() - self.__started

    @property
    def cpu_time(self) -> float:
        """Wall-clock seconds spent in the most recent epoch body."""
        return self.__cpu_time
