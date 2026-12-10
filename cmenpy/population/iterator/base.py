"""Iteration and sense-aware ranking over the population's active rows."""

import typing

import numpy as np
import numpy.typing as npt

from cmenpy.hints import NDArrayType
from cmenpy.kernel import KernelBuffer
from cmenpy.multiobjective import crowding_distance, non_dominated


class BaseIterator:
    """Iteration over all row indices, and ranking over the active rows.

    Iterating a population yields every row index in row order; ``~`` yields
    the indices of rows with a scored fitness. ``best``/``worst``/``sort``
    expose the sense-aware ranking. In a multiobjective run those three raise
    `ValueError`; ``front`` and ``crowding`` rank instead.

    Args:
        buffer: The buffer to iterate.

    Attributes:
        best: Row index of the best individual.
        worst: Row index of the worst individual.
        sort: Row indices ordered best-first.
        front: Row indices of the non-dominated active rows.
        pareto: Alias of ``front``.
        crowding: Crowding distance of each active row.
    """

    def __init__(self, buffer: KernelBuffer):
        """Initialize the iterator over ``buffer``."""
        self.__buffer = buffer

    @property
    def best(self) -> np.intp:
        """Row index of the best individual."""
        return self.__buffer.idx.best

    @property
    def worst(self) -> np.intp:
        """Row index of the worst individual."""
        return self.__buffer.idx.worst

    @property
    def sort(self) -> npt.NDArray[np.intp]:
        """Row indices ordered best-first."""
        return self.__buffer.idx.sort

    def __active(self) -> tuple[npt.NDArray[np.intp], NDArrayType]:
        """The active row indices and their fitness as an ``(n, m)`` matrix."""
        rows = np.flatnonzero(self.__buffer.mask[:])

        return rows, self.__buffer.fitness[rows].reshape(len(rows), self.__buffer.m)

    @property
    def front(self) -> npt.NDArray[np.intp]:
        """Row indices of the active rows that no other active row dominates.

        Rows with a NaN objective are never part of it. With one objective
        these are the rows holding the best fitness.
        """
        rows, F = self.__active()

        return rows[non_dominated(F, self.__buffer.sense)]

    @property
    def pareto(self) -> npt.NDArray[np.intp]:
        """Alias of `front`."""
        return self.front

    @property
    def crowding(self) -> NDArrayType:
        """Crowding distance of each active row, in row order.

        The distance is measured over all scored active rows together, not
        front by front. A row with a NaN objective gets ``0``.
        """
        _, F = self.__active()
        scored = ~np.isnan(F).any(axis=1)
        distance = np.zeros(len(F))

        if scored.any():
            distance[scored] = crowding_distance(F[scored])

        return distance

    def __iter__(self) -> typing.Iterator[int]:
        """Iterate over all row indices of the buffer."""
        return iter(self.__buffer.idx)

    def __invert__(self) -> typing.Iterator[np.intp]:
        """Iterate over the indices of rows with a scored fitness."""
        return iter(~self.__buffer.idx)
