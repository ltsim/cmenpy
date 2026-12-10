"""Best/worst/sort row lookups over the buffer's fitness column."""

import typing

import numpy as np
import numpy.typing as npt

from cmenpy.hints import NDArrayType
from cmenpy.hints.option import RunSense
from cmenpy.kernel.mask import KernelMask


class BufferIndex:
    """Ranking and best/worst lookups over the buffer's fitness column.

    Args:
        buffer: The raw ``(pop, m + ndim)`` buffer (fitness first).
        mask: The active-row mask.
        sense: ``"min"`` or ``"max"``; selects the direction of "best".

    Attributes:
        sort: Row indices ordered best-first (respecting ``sense``).
        best: Row index of the best individual.
        worst: Row index of the worst individual.
    """

    def __init__(self, buffer: NDArrayType, mask: KernelMask, sense: RunSense):
        """Initialize the lookups over ``buffer`` and ``mask``."""
        self.__buffer = buffer
        self.__sense = sense
        self.__mask = mask

    def __iter__(self) -> typing.Iterator[int]:
        """Iterate over all row indices of the buffer."""
        pop_size, _ = self.__buffer.shape

        return iter(range(pop_size))

    def __invert__(self) -> npt.NDArray[np.intp]:
        """Return the indices of rows whose fitness is set (not NaN)."""
        return np.where(~np.isnan(self.__buffer[:, 0]))[0].astype(int)

    def __scored(self) -> npt.NDArray[np.bool_]:
        """Flag the rows that are active and hold a (non-NaN) fitness."""
        scored: npt.NDArray[np.bool_] = self.__mask[:] & ~np.isnan(self.__buffer[:, 0])

        return scored

    @property
    def sort(self) -> npt.NDArray[np.intp]:
        """Row indices ordered best-first (respecting ``sense``).

        Inactive and unscored rows come last. Ties keep the lower row first.
        """
        fitness = self.__buffer[:, 0]
        key = -fitness if self.__sense == "max" else fitness

        # lexsort is stable and treats its last key as the primary one.
        return np.lexsort((key, ~self.__scored()))

    @property
    def best(self) -> np.intp:
        """Row index of the best individual."""
        rows = self.__scored().nonzero()[0]

        if not len(rows):
            return typing.cast(np.intp, self.sort[0])

        # One pass instead of a full sort; ties go to the lower row, as in `sort`.
        fitness = self.__buffer[rows, 0]
        i = fitness.argmax() if self.__sense == "max" else fitness.argmin()

        return typing.cast(np.intp, rows[i])

    @property
    def worst(self) -> np.intp:
        """Row index of the worst active, scored individual."""
        last = max(int(np.count_nonzero(self.__scored())), 1) - 1

        return typing.cast(np.intp, self.sort[last])


class ParetoIndex(BufferIndex):
    """The lookups of a multiobjective buffer, where no single row is best.

    ``~`` returns the rows with every objective set. ``best``, ``worst`` and
    ``sort`` raise `ValueError`; rank with ``pop.front``, ``pop.crowding`` or
    `cmenpy.multiobjective`.

    Args:
        buffer: The raw ``(pop, m + ndim)`` buffer.
        mask: The active-row mask.
        sense: One direction per objective.
    """

    def __init__(self, buffer: NDArrayType, mask: KernelMask, sense: RunSense):
        """Initialize the lookups over the first ``len(sense)`` columns."""
        super().__init__(buffer, mask, sense)
        self.__fitness = buffer[:, : len(sense)]

    def __invert__(self) -> npt.NDArray[np.intp]:
        """Return the indices of rows with no NaN objective."""
        return np.flatnonzero(~np.isnan(self.__fitness).any(axis=1))

    def __undefined(self) -> ValueError:
        return ValueError(
            "best, worst and sort need a single fitness; in a multiobjective run "
            "use pop.front, pop.crowding or cmenpy.multiobjective."
        )

    @property
    def sort(self) -> npt.NDArray[np.intp]:
        """Always raises, as several objectives have no total order."""
        raise self.__undefined()

    @property
    def best(self) -> np.intp:
        """Always raises, as several objectives have no single best row."""
        raise self.__undefined()

    @property
    def worst(self) -> np.intp:
        """Always raises, as several objectives have no single worst row."""
        raise self.__undefined()
