"""Objective wrappers: vectorized targets and the NFE-counting `TargetFunction`."""

import math
import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.casting import unwrap_array
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType
from cmenpy.hints.option import RunSense
from cmenpy.hints.protocol import Target as Target
from cmenpy.multiobjective import ParetoArchive


class MaxNumberOfCalls(Exception):
    """Raised when a target's evaluation budget (``max_nfe``) is exceeded."""


class BudgetExhausted(MaxNumberOfCalls):
    """A budget ran out; ``target`` names the `TargetFunction` that spent it.

    A run compares ``target`` with its own wrapper to tell its terminator's
    budget apart from a budget the caller wrapped around the objective.
    """

    def __init__(self, target: "TargetFunction") -> None:
        """Record the exhausted ``target`` and the usual message."""
        super().__init__("Max number of function calls exceeded.")
        self.target = target


class VectorizedTarget:
    """A target that maps a whole ``(pop, ndim)`` matrix to a ``(pop,)`` vector.

    Marking a target as vectorized lets ``KernelBuffer.apply`` score a whole
    population with a single call instead of one Python call per individual.
    """

    vectorized = True

    def __init__(self, target: Target) -> None:
        """Wrap ``target`` so it is dispatched as a whole-block evaluator."""
        self.__target = target

    def __call__(self, x: NDArrayType) -> NDArrayType | typing.Any:
        """Score the whole block ``x`` with one call to the wrapped target."""
        return self.__target(x)

    @property
    def wrapped(self) -> Target:
        """The objective this wrapper declares as vectorized."""
        return self.__target


def vectorized_target(target: Target) -> VectorizedTarget:
    """Declare ``target`` as able to evaluate a whole ``(pop, ndim)`` block.

    The wrapped callable receives a 2-D array and must return one value per
    row, so ``np.sum(x**2, axis=1)`` replaces a per-row comprehension. The
    result is identical to the row-by-row evaluation, only dispatched once.

    Examples:
        ::

            def sphere(x):           # x: (pop, ndim) -> (pop,)
                return np.sum(x**2, axis=1)

            model.solve(cm.vectorized_target(sphere), bounds, 100, 40)
    """
    return VectorizedTarget(target)


def _several_values(count: int) -> ValueError:
    """The error of a target returning several values in a single-objective run."""
    return ValueError(
        f"target returned {count} values; pass sense=(...) for multiobjective"
    )


class TargetFunction:
    """Wraps an objective, counting NFE and enforcing an optional budget.

    The wrapper scores solutions one individual at a time (``evaluate``) or a
    whole block at once (`evaluate_matrix`), increments the function-evaluation
    counter on every individual scored, and raises `MaxNumberOfCalls` once
    ``max_nfe`` is spent. A single individual always costs exactly one
    evaluation, whatever the shape of the objective underneath: a row written
    to a vectorized target is dispatched as a one-row block.

    Args:
        target: The raw objective callable.
        bounds: The search space.
        max_nfe: Evaluation budget; ``None`` means unlimited.
        sense: ``"min"`` (default) or ``"max"``; the direction of `best`. A
            multiobjective run uses `MultiObjectiveTargetFunction`.
        space: Decoder of a combinatorial space. Rows are corrected, then
            decoded, before the objective sees them.

    Attributes:
        nfe: Evaluations spent so far.
        max: The budget (``inf`` when unlimited).
        bounds: The search space.
        vectorized: Whether the target scores whole blocks.
        best: Best ``(fitness, solution)`` scored so far, or ``None``.
        archive: The Pareto archive of a multiobjective run, else ``None``.
    """

    def __init__(
        self,
        target: Target,
        bounds: Bounds,
        max_nfe: int | None = None,
        sense: RunSense = "min",
        space: BaseDecoder | None = None,
    ) -> None:
        """Wrap ``target``, counting evaluations against the ``max_nfe`` budget."""
        self.__raw = target
        self.__space = space
        self.__vectorized = getattr(target, "vectorized", False) is True
        self.__bounds = bounds
        self.__nfe = 0
        self.__max_nfe = np.inf if max_nfe is None else max_nfe
        self.__sense = sense
        self.__best: tuple[float, NDArrayType] | None = None

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Keep a copy of ``solution`` if its ``score`` beats the best so far.

        This runs on every evaluation, so a float score that does not improve
        costs a single comparison.
        """
        if not isinstance(score, float):
            values = np.asarray(score, dtype=float)

            if values.size != 1:
                if values.size > 1 and np.shape(solution) == (self.__bounds.ndim,):
                    raise _several_values(values.size)

                return

            score = values.item()

        if self.__best is not None:
            held = self.__best[0]

            # A NaN score never compares as better.
            if not (score < held if self.__sense == "min" else score > held):
                return

        # Ignore NaN, and calls that did not score one solution vector.
        if math.isnan(score) or np.shape(solution) != (self.__bounds.ndim,):
            return

        self.__best = float(score), np.array(solution, dtype=float)

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Offer the best of a freshly scored block to `_offer`."""
        values = np.asarray(scores, dtype=float).reshape(-1)

        if len(values) != len(rows) or not len(values):
            if len(rows) and len(values) > len(rows) and not len(values) % len(rows):
                raise _several_values(len(values) // len(rows))

            return

        i = values.argmin() if self.__sense == "min" else values.argmax()

        # argmin and argmax stop at a NaN, so only then pay for the NaN-aware pass.
        # nanargmin/nanargmax would tie a NaN with a same-signed inf.
        if math.isnan(values[i]):
            valid = np.flatnonzero(~np.isnan(values))

            if not valid.size:
                return

            kept = values[valid]
            i = valid[kept.argmin() if self.__sense == "min" else kept.argmax()]

        self._offer(rows[i], values[i])

    def __spend(self, calls: int) -> None:
        if self.__nfe + calls > self.__max_nfe:
            raise BudgetExhausted(self)

        self.__nfe += calls

    def __decode(self, x: NDArrayType) -> NDArrayType:
        """Turn corrected rows into what the raw objective expects."""
        return x if self.__space is None else self.__space.decode(x)

    def __refund(self, exc: BudgetExhausted, calls: int) -> None:
        """Give back ``calls`` refused by an objective that is a `TargetFunction`.

        It raised for lack of budget, so nothing was evaluated.
        """
        wrapped: typing.Any = self.__raw

        while wrapped is not None:
            if wrapped is exc.target:
                self.__nfe -= calls
                break

            wrapped = getattr(wrapped, "wrapped", None)

    def correct(self, x: NDArrayType) -> NDArrayType:
        """Return ``x`` repaired for the run's space (``x`` itself without one)."""
        return x if self.__space is None else self.__space.correct(x)

    def __call__(self, x: NDArrayType) -> NDArrayType | typing.Any:
        """Score one individual, spending a single evaluation."""
        return self.evaluate(x)

    def evaluate(
        self, x: NDArrayType, *, corrected: bool = False
    ) -> NDArrayType | typing.Any:
        """Score a single individual, spending exactly one evaluation.

        A plain target receives the solution vector as it is; a vectorized
        target receives it as a ``(1, ndim)`` block and the single score is
        unwrapped again, so one individual never costs ``ndim``.

        Args:
            x: The solution vector, or a one-row ``(1, ndim)`` block.
            corrected: Set when ``x`` already went through `correct` (the
                buffer does this before scoring), so it is not repaired again.
                The objective still receives it decoded.

        Returns:
            The fitness of that individual.
        """
        solution = unwrap_array(x)

        if not corrected:
            solution = self.correct(solution)

        if self.__vectorized:
            rows = np.atleast_2d(solution)

            self.__spend(len(rows))

            try:
                scores = self.__raw(self.__decode(rows))
            except BudgetExhausted as exc:
                self.__refund(exc, len(rows))
                raise

            # A nested TargetFunction returns a bare scalar for a single row.
            scores = np.atleast_1d(scores)
            self._offer_block(rows, scores)

            return scores[0] if len(rows) == 1 else scores

        self.__spend(1)

        try:
            score = self.__raw(self.__decode(solution))
        except BudgetExhausted as exc:
            self.__refund(exc, 1)
            raise

        self._offer(solution, score)

        return score

    def evaluate_matrix(
        self, x: NDArrayType, *, corrected: bool = False
    ) -> NDArrayType:
        """Score a whole ``(pop, ndim)`` block and return a ``(pop,)`` vector.

        Spending is one evaluation per row of the block, so masked and
        index-selected blocks cost only what they actually score.

        Args:
            x: The ``(pop, ndim)`` block.
            corrected: Set when the rows already went through `correct`, so
                they are not repaired again. The objective still receives them
                decoded.
        """
        if not self.__vectorized:
            raise TypeError(
                "Target is not vectorized; wrap it with `vectorized_target`."
            )

        block = unwrap_array(x)

        if np.ndim(block) != 2:
            raise TypeError(
                "`evaluate_matrix` expects a (pop, ndim) block; score a single "
                "solution with `evaluate`."
            )

        if not corrected:
            block = self.correct(block)

        self.__spend(len(block))

        try:
            scores = typing.cast(NDArrayType, self.__raw(self.__decode(block)))
        except BudgetExhausted as exc:
            self.__refund(exc, len(block))
            raise

        self._offer_block(block, scores)

        return scores

    @property
    def wrapped(self) -> Target:
        """The raw objective."""
        return self.__raw

    @property
    def _held(self) -> tuple[float, NDArrayType] | None:
        """The stored best, not copied; a new tuple at every improvement."""
        return self.__best

    @property
    def best(self) -> tuple[float, NDArrayType] | None:
        """Best ``(fitness, solution)`` scored so far, or ``None``."""
        if self.__best is None:
            return None

        return self.__best[0], self.__best[1].copy()

    @property
    def archive(self) -> ParetoArchive | None:
        """The Pareto archive of a multiobjective run, else ``None``."""
        return None

    @property
    def nfe(self) -> int:
        """Evaluations spent so far."""
        return self.__nfe

    @property
    def max(self) -> float | int:
        """The budget (``inf`` when unlimited)."""
        return self.__max_nfe

    @property
    def remaining(self) -> float | int:
        """Evaluations left in the budget (``inf`` when unlimited)."""
        return self.__max_nfe - self.__nfe

    @property
    def bounds(self) -> Bounds:
        """The search space."""
        return self.__bounds

    @property
    def vectorized(self) -> bool:
        """Whether the target scores whole blocks."""
        return self.__vectorized


class MultiObjectiveTargetFunction(TargetFunction):
    """A `TargetFunction` whose objective returns one value per entry of ``sense``.

    Instead of a single `best` (always ``None`` here), every scored row is
    offered to a `ParetoArchive`. A row must score as ``(m,)`` and a
    vectorized block of ``k`` rows as ``(k, m)``.

    Args:
        target: The raw objective callable.
        bounds: The search space.
        max_nfe: Evaluation budget; ``None`` means unlimited.
        sense: One ``"min"`` or ``"max"`` per objective.
        space: Decoder of a combinatorial space.
        capacity: Largest number of points the archive keeps.

    Raises:
        ValueError: If a score does not have one value per objective.
    """

    def __init__(
        self,
        target: Target,
        bounds: Bounds,
        max_nfe: int | None,
        sense: RunSense,
        space: BaseDecoder | None,
        capacity: int,
    ) -> None:
        """Wrap ``target`` and create the empty archive."""
        super().__init__(target, bounds, max_nfe, sense, space)
        self.__m = len(sense)
        self.__minimize = np.array([direction == "min" for direction in sense])
        self.__ideal = np.full(self.__m, np.nan)
        self.__archive = ParetoArchive(
            self.__m, bounds.ndim, capacity=capacity, sense=sense
        )

    def __check(self, scores: typing.Any, shape: tuple[int, ...]) -> NDArrayType:
        """Return ``scores`` as an array of exactly ``shape``."""
        values = np.asarray(scores, dtype=float)

        if values.shape != shape:
            raise ValueError(
                f"target returned shape {values.shape}, expected {shape}: sense "
                f"declares {self.__m} objectives."
            )

        return values

    def evaluate(
        self, x: NDArrayType, *, corrected: bool = False
    ) -> NDArrayType | typing.Any:
        """Score one individual; see `TargetFunction.evaluate`.

        A plain target receives a one-row ``(1, ndim)`` block as its row, so
        the objectives are checked and archived like any other.
        """
        solution = unwrap_array(x)

        if not self.vectorized and np.shape(solution) == (1, self.bounds.ndim):
            solution = solution[0]

        return super().evaluate(solution, corrected=corrected)

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Check the objectives of one row and offer it to the archive."""
        # Calls that did not score one solution vector are ignored.
        if np.shape(solution) != (self.bounds.ndim,):
            return

        values = self.__check(score, (self.__m,))
        self.__improve(values[None])
        self.__archive.offer(values[None], np.asarray(solution)[None])

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Check the ``(k, m)`` objectives of a block and offer it."""
        values = self.__check(scores, (len(rows), self.__m))
        self.__improve(values)
        self.__archive.offer(values, rows)

    def __improve(self, values: NDArrayType) -> None:
        """Fold the ``(k, m)`` objectives into the ideal point; NaN rows are ignored."""
        values = values[~np.isnan(values).any(axis=1)]

        if not len(values):
            return

        low = np.fmin(self.__ideal, values.min(axis=0))
        high = np.fmax(self.__ideal, values.max(axis=0))
        self.__ideal = np.where(self.__minimize, low, high)

    @property
    def archive(self) -> ParetoArchive:
        """The non-dominated points scored so far."""
        return self.__archive

    @property
    def ideal(self) -> tuple[float, ...]:
        """The best value of each objective scored so far, in the caller's units.

        ``nan`` for an objective nothing has been scored for yet. Rows with a
        NaN objective are not counted.
        """
        return tuple(float(value) for value in self.__ideal)
