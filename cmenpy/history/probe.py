"""Objective wrappers of a tracked run: they note every improvement.

A run without a `Tracker` uses the plain wrappers, so it pays nothing for this.
"""

import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType
from cmenpy.hints.option import RunSense
from cmenpy.hints.protocol import Target
from cmenpy.target import MultiObjectiveTargetFunction, TargetFunction


class TraceTarget(TargetFunction):
    """A `TargetFunction` that notes ``(nfe, best)`` at every improvement.

    Args:
        target: The raw objective callable.
        bounds: The search space.
        max_nfe: Evaluation budget; ``None`` means unlimited.
        sense: ``"min"`` or ``"max"``.
        space: Decoder of a combinatorial space.

    Attributes:
        entries: ``(nfe, best)`` pairs, oldest first.
    """

    def __init__(
        self,
        target: Target,
        bounds: Bounds,
        max_nfe: int | None,
        sense: RunSense,
        space: BaseDecoder | None,
    ) -> None:
        """Wrap ``target`` with an empty trace."""
        super().__init__(target, bounds, max_nfe, sense, space)
        self.entries: list[tuple[int, float]] = []
        self.__sign = 1.0 if sense == "min" else -1.0
        self.__in_block = False

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Offer one row and note it if it is a new best."""
        held = self._held
        super()._offer(solution, score)
        found = self._held

        # The best of a block is offered here too; `_offer_block` notes it.
        if found is not None and found is not held and not self.__in_block:
            self.entries.append((self.nfe, found[0]))

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Offer a block and note every row that improved on those before it."""
        held = self._held
        self.__in_block = True

        try:
            super()._offer_block(rows, scores)
        finally:
            self.__in_block = False

        if self._held is held:
            return

        values = np.asarray(scores, dtype=float).reshape(-1)
        valid = np.flatnonzero(~np.isnan(values))
        signed = values[valid] * self.__sign

        if held is None:
            running = np.minimum.accumulate(signed)
            # The first score counts even when it is infinitely bad.
            new = np.concatenate(([True], running[1:] < running[:-1]))
        else:
            running = np.minimum.accumulate(
                np.concatenate(([held[0] * self.__sign], signed))
            )
            new = running[1:] < running[:-1]

        before = self.nfe - len(rows)

        for i in valid[new].tolist():
            self.entries.append((before + i + 1, float(values[i])))


class TraceMultiTarget(MultiObjectiveTargetFunction):
    """Notes ``(nfe, F)`` of every row that enters the Pareto archive.

    Args:
        target: The raw objective callable.
        bounds: The search space.
        max_nfe: Evaluation budget; ``None`` means unlimited.
        sense: One ``"min"`` or ``"max"`` per objective.
        space: Decoder of a combinatorial space.
        capacity: Largest number of points the archive keeps.

    Attributes:
        entries: ``(nfe, F)`` pairs, oldest first.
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
        """Wrap ``target`` with an empty trace."""
        super().__init__(target, bounds, max_nfe, sense, space, capacity)
        self.entries: list[tuple[int, tuple[float, ...]]] = []

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Offer one row and note it if it entered."""
        changes = self.archive.changes
        super()._offer(solution, score)

        if self.archive.changes != changes:
            self.__note([score], 1)

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Offer a block and note the rows that entered."""
        changes = self.archive.changes
        super()._offer_block(rows, scores)

        if self.archive.changes != changes:
            self.__note(scores, len(rows))

    def __note(self, scores: typing.Any, count: int) -> None:
        """Append the entered rows of the last ``count`` evaluations."""
        values = np.asarray(scores, dtype=float)
        before = self.nfe - count

        # A single row that changed the archive is itself the one that entered.
        entered = [0] if count == 1 else self.archive._entered.tolist()

        for i in entered:
            self.entries.append((before + i + 1, tuple(values[i].tolist())))
