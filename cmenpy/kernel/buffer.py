"""Flat ``(pop_size, m + ndim)`` store backing a population."""

import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.casting import unwrap_array
from cmenpy.hints import NDArrayType
from cmenpy.hints.option import RunSense
from cmenpy.kernel.index import BufferIndex, ParetoIndex
from cmenpy.kernel.low import init_buffer
from cmenpy.kernel.mask import KernelMask
from cmenpy.kernel.size import KernelSize
from cmenpy.target import BudgetExhausted, TargetFunction

#: Everything `KernelBuffer.apply` accepts as a row selector: one row
#: (`int`/`np.intp`, as returned by ``pop.best``), several rows (slice, index
#: array, boolean mask), the roster itself (`KernelMask`, ``~pop``), or
#: ``None`` for the active rows.
RowSelection: typing.TypeAlias = (
    int
    | np.integer[typing.Any]
    | slice
    | list[int]
    | NDArrayType
    | KernelMask
    | typing.Iterator[int]
)


def _one_score(score: typing.Any) -> float:
    """The single fitness of a score that is not already a float."""
    return typing.cast(float, np.asarray(score, dtype=float).item())


def _objectives(score: typing.Any) -> NDArrayType:
    """The ``(m,)`` objectives of one row, already checked by the target."""
    return np.asarray(score, dtype=float)


class KernelBuffer:
    """Flat ``(pop_size, m + ndim)`` store backing a population.

    The first ``m`` columns hold the fitness (one column unless the run is
    multiobjective); the rest hold the solution vector. New solutions are written with `apply`, which scores them against the
    objective (whole-block when the target is vectorized, row-by-row
    otherwise).

    Args:
        size: Population size bounds.
        bounds: Search space (defines ``ndim``).
        target: The wrapped objective used to score solutions.
        sense: ``"min"`` or ``"max"``, or a tuple with one of them per
            objective.

    Attributes:
        shape: Shape of the raw buffer.
        mask: The active-row mask.
        raw: The underlying buffer array.
        idx: Best/worst/sort lookups over the fitness column.
        m: Number of objectives.
        fitness: View of the fitness, ``(pop,)``, or ``(pop, m)`` when
            ``m > 1``.
        solutions: View of the solutions, ``(pop, ndim)``.
        sense: The direction of the run.
        size: The population size bounds.
        snapshot: An empty buffer with the same configuration and a copy of
            the current active mask.
    """

    def __init__(
        self,
        size: KernelSize,
        bounds: Bounds,
        target: TargetFunction,
        sense: RunSense,
    ):
        """Initialize the buffer, mask and configuration. See class docstring."""
        self.__size = size
        self.__bounds = bounds
        self.__target = target
        self.__sense = sense

        # Everything that depends on the number of objectives is chosen here,
        # once, so scoring a single objective pays nothing for the others.
        single = isinstance(sense, str)
        self.__m = 1 if single else len(sense)
        self.__fcol: int | slice = 0 if single else slice(0, self.__m)
        self.__xcol = slice(self.__m, None)
        self.__cast = _one_score if single else _objectives
        self.__index = BufferIndex if single else ParetoIndex
        self.__ndim = bounds.ndim

        self.__buffer: NDArrayType = init_buffer(self.__size.max, bounds.ndim, self.__m)
        self.__mask = KernelMask(self.__size)

    def __selection(self, idx: RowSelection | None) -> tuple[typing.Any, bool]:
        """Normalize a row selector into ``(numpy index, is_single_row)``.

        ``None`` selects the active rows through the mask; a ``KernelMask``
        and any index iterator (``~pop``) are read as their row selection; a
        Python or NumPy integer — ``pop.best`` and friends are ``np.intp`` —
        selects one row, which is what keeps a single individual from being
        treated as a ``ndim``-long block.
        """
        if idx is None:
            return self.__mask[:], False

        if isinstance(idx, KernelMask):
            return idx[:], False

        if isinstance(idx, slice):
            return idx, False

        if isinstance(idx, (int, np.integer)):
            return int(idx), True

        if isinstance(idx, np.ndarray):
            if idx.ndim == 0 and np.issubdtype(idx.dtype, np.integer):
                return int(idx), True

            return idx, False

        if hasattr(idx, "__next__"):
            return [*idx], False

        return idx, False

    def apply(
        self,
        x: NDArrayType,
        idx: RowSelection | None = None,
    ) -> None:
        """Vectorizes the target function to evaluate and update the solutions matrix.

        The internal buffer stores the fitness in its first ``m`` columns and the
        solutions, or "x", in the others. Supports updating a single row, a slice, a
        list/array of indices, a boolean mask, or the entire active matrix if
        `idx` is None.

        Targets wrapped with `cmenpy.target.vectorized_target` score the whole
        block with a single call; the others fall back to a row-by-row
        evaluation. Either way the objective is charged exactly one evaluation
        per row scored: an individually selected row is dispatched as a
        one-row block, never as ``ndim`` separate entries, and a selection
        that picks no rows scores nothing at all.

        Each row ends up either fully updated or untouched. If the objective
        raises, a vectorized block is left as it was, while a row-by-row
        evaluation keeps the rows it had already scored. When a budget runs
        out part-way through a vectorized block, the rows that still fit are
        scored and written, the rest are left untouched, and `BudgetExhausted`
        is raised.

        In a combinatorial space the rows are repaired by the space's
        ``correct`` once, here, and the repaired rows are what gets stored and
        scored. The scoring call is told they are already repaired, so each
        row is corrected exactly once per write.

        Args:
            x: An array containing the new solution data to be inserted into
                the buffer.
            idx: The row index, slice, or index mask to update. If None,
                defaults to the internal mask.
        """
        rows, single = self.__selection(idx)
        x = unwrap_array(x)

        # Score copies first and write afterwards, so an objective that raises
        # never leaves a new solution next to an old fitness.
        if single:
            solution: NDArrayType = np.empty(self.__ndim)
            solution[:] = x
            solution = self.__target.correct(solution)
            score = self.__target.evaluate(solution.copy(), corrected=True)
            self.__write(rows, solution, score)

            return

        # Flat, so a (k, 1) index such as np.argwhere returns, selects k rows.
        indices = np.arange(len(self.__buffer))[rows].reshape(-1)
        selected: NDArrayType = np.empty((len(indices), self.__ndim))
        selected[...] = x

        if not len(selected):
            return

        selected = self.__target.correct(selected)

        if self.__target.vectorized:
            # Only the rows the remaining budget can pay for are scored; the rest
            # are left untouched and the budget stop is raised after writing.
            fits = min(len(selected), self.__target.remaining)

            if fits:
                head = selected[:fits]
                scores = self.__target.evaluate_matrix(head.copy(), corrected=True)
                self.__buffer[indices[:fits], self.__fcol] = scores
                self.__buffer[indices[:fits], self.__xcol] = head

            if fits < len(selected):
                raise BudgetExhausted(self.__target)

            return

        for i, solution in zip(indices, selected):
            score = self.__target.evaluate(solution.copy(), corrected=True)
            self.__write(i, solution, score)

    def __write(self, row: int, solution: NDArrayType, score: typing.Any) -> None:
        """Commit one scored solution to ``row``."""
        if not isinstance(score, float):
            score = self.__cast(score)

        self.__buffer[row, self.__fcol] = score
        self.__buffer[row, self.__xcol] = solution

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the raw buffer."""
        return self.__buffer.shape

    @property
    def mask(self) -> KernelMask:
        """The active-row mask."""
        return self.__mask

    @property
    def raw(self) -> NDArrayType:
        """The underlying buffer array."""
        return self.__buffer

    @property
    def idx(self) -> BufferIndex:
        """Best/worst/sort lookups over the fitness column."""
        return self.__index(self.__buffer, self.__mask, self.__sense)

    @property
    def m(self) -> int:
        """Number of objectives."""
        return self.__m

    @property
    def fitness(self) -> NDArrayType:
        """View of the fitness: ``(pop,)``, or ``(pop, m)`` when ``m > 1``."""
        return self.__buffer[:, self.__fcol]

    @property
    def solutions(self) -> NDArrayType:
        """View of the solutions, ``(pop, ndim)``."""
        return self.__buffer[:, self.__xcol]

    @property
    def sense(self) -> RunSense:
        """``"min"`` or ``"max"``, or a tuple with one of them per objective."""
        return self.__sense

    @property
    def size(self) -> KernelSize:
        """The population size bounds."""
        return self.__size

    @property
    def snapshot(self) -> "KernelBuffer":
        """An empty buffer with the same size, bounds, target and sense.

        Its active mask is an independent copy of the current mask, so the
        rows it scores are the rows active here; its fitness and solutions
        start empty.
        """
        snap = KernelBuffer(self.__size, self.__bounds, self.__target, self.__sense)
        snap.__mask[:] = self.__mask[:]
        return snap
