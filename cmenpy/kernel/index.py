"""Best/worst/sort row lookups over the buffer's fitness column."""

import typing

import numpy as np
import numpy.typing as npt

from cmenpy.hints import NDArrayType
from cmenpy.hints.option import SenseType
from cmenpy.kernel.mask import KernelMask


class BufferIndex:
    """Ranking and best/worst lookups over the buffer's fitness column.

    Args:
        buffer: The raw ``(pop, ndim + 1)`` buffer (fitness in column 0).
        mask: The active-row mask.
        sense: ``"min"`` or ``"max"``; selects the direction of "best".

    Attributes:
        sort: Row indices ordered best-first (respecting ``sense``).
        best: Row index of the best individual.
        worst: Row index of the worst individual.
    """

    def __init__(self, buffer: NDArrayType, mask: KernelMask, sense: SenseType):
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
