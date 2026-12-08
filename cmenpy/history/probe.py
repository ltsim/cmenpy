"""Objective wrappers of a tracked run: they note every improvement.

A run without a `Tracker` uses the plain wrappers, so it pays nothing for this.
With hooks, the wrappers and the buffer also fire them after each evaluated block.
"""

import contextlib
import math
import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType
from cmenpy.hints.option import RunSense
from cmenpy.hints.protocol import Target
from cmenpy.history.declare import Hook
from cmenpy.history.views import Event, Front, read_only
from cmenpy.kernel import KernelBuffer, RowSelection
from cmenpy.target import (
    BudgetExhausted,
    MultiObjectiveTargetFunction,
    TargetFunction,
)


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
    """Notes ``(nfe, F)`` of every row that adds to the front, row by row.

    A row is noted when no archive member from before its block, and no earlier
    row of the block, is at least as good in every objective. The archive's
    capacity is not taken into account.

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
        self.__signs = np.array([1.0 if word == "min" else -1.0 for word in sense])

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Offer one row and note it if it adds to the front."""
        # The archive replaces its arrays and never edits them.
        members = self.archive._F
        super()._offer(solution, score)

        if np.shape(solution) == (self.bounds.ndim,):
            self.__note(members, [score], 1)

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Offer a block and note the rows that add to the front."""
        members = self.archive._F
        super()._offer_block(rows, scores)
        self.__note(members, scores, len(rows))

    def __note(self, members: NDArrayType, scores: typing.Any, count: int) -> None:
        """Append the new rows of the last ``count`` evaluations."""
        values = np.asarray(scores, dtype=float).reshape(count, len(self.__signs))
        # The members, then the block, all turned into minimization.
        seen = np.concatenate((members, values)) * self.__signs
        before = self.nfe - count

        for i in np.flatnonzero(~np.isnan(values).any(axis=1)).tolist():
            at = len(members) + i

            # A NaN row compares as false, so it never hides a later one.
            if not (seen[:at] <= seen[at]).all(axis=1).any():
                self.entries.append((before + i + 1, tuple(values[i].tolist())))


class HookRunner:
    """Collects the hook events of one run and fires them block by block.

    Args:
        metrics: The metrics instance whose methods are the hooks.
        hooks: Its declared hooks, in declaration order.
        sense: ``"min"`` or ``"max"``, or one per objective.

    Attributes:
        events: ``(name, nfe, value)`` of every hook result.
        epoch: Returns the epoch being run; set once the run has an iterator.

    Raises:
        ValueError: If a target does not have one value per objective.
    """

    def __init__(
        self, metrics: typing.Any, hooks: tuple[Hook, ...], sense: RunSense
    ) -> None:
        """Check the targets and bind the hook methods."""
        words = (sense,) if isinstance(sense, str) else sense
        self.__signs = np.array([1.0 if word == "min" else -1.0 for word in words])
        self.__hooks = hooks
        self.__calls = [getattr(metrics, hook.name) for hook in hooks]
        # Targets not reached yet, turned into minimization.
        self.__goals: dict[int, NDArrayType] = {}
        self.__pending: list[tuple[int, int, float]] = []
        self.events: list[tuple[str, int, float]] = []
        self.epoch: typing.Callable[[], int] = lambda: -1

        for order, hook in enumerate(hooks):
            if hook.kind != "target":
                continue

            if len(hook.args) != len(words):
                raise ValueError(
                    f"Hook '{hook.name}' has {len(hook.args)} target values for "
                    f"{len(words)} objectives."
                )

            self.__goals[order] = np.array(hook.args) * self.__signs

    def reach(self, first: typing.Sequence[int], scores: typing.Any) -> None:
        """Queue the targets reached by these rows.

        Args:
            first: Evaluation count of each row.
            scores: Their objectives, one row each.
        """
        if not self.__goals or not len(first):
            return

        signed = np.asarray(scores, dtype=float).reshape(len(first), -1)
        signed = signed * self.__signs

        for order, goal in list(self.__goals.items()):
            hit = (signed <= goal).all(axis=1)

            if not hit.any():
                continue

            i = int(hit.argmax())
            best = math.nan

            # The first row to reach a single target is also the best so far.
            if len(self.__signs) == 1:
                best = float(signed[i, 0] * self.__signs[0])

            self.__pending.append((first[i], order, best))
            del self.__goals[order]

    def fire(
        self,
        before: int,
        nfe: int,
        entries: list[typing.Any],
        new: int,
        front: Front | None,
        changed: bool,
    ) -> None:
        """Run the hooks of the block that took the count from ``before`` to ``nfe``.

        Args:
            before: Evaluations spent before the block.
            nfe: Evaluations spent after it.
            entries: The trace of the run.
            new: Index of the first trace entry added by the block.
            front: The archive arrays after the block, ``None`` with one objective.
            changed: Whether the block changed the archive; ``True`` without one.
        """
        single = front is None
        added = entries[new:]

        if single:
            self.reach([at for at, _ in added], [value for _, value in added])

        for order, hook in enumerate(self.__hooks):
            if hook.kind == "improve" and added and changed:
                at, value = added[-1]
                self.__pending.append((at, order, value if single else math.nan))
            elif hook.kind == "nfe" and before < hook.args[0] <= nfe:
                at, best = hook.args[0], math.nan

                if single:
                    best = next((v for n, v in reversed(entries) if n <= at), math.nan)

                self.__pending.append((at, order, best))

        pending, self.__pending = sorted(self.__pending), []
        epoch = self.epoch()

        for at, order, best in pending:
            value = self.__calls[order](Event(epoch, at, best, front))

            if value is not None:
                self.events.append((self.__hooks[order].name, at, float(value)))


class _Blocks(TargetFunction):
    """Marks the evaluated blocks of a tracked wrapper and fires their hooks."""

    runner: HookRunner
    entries: list[typing.Any]
    __depth = 0

    @contextlib.contextmanager
    def block(self) -> typing.Iterator[None]:
        """One evaluated block; blocks opened inside it are part of it.

        The hooks fire when the block ends normally or is cut by the run's
        budget, not when it raises anything else.
        """
        before, new = self.nfe, len(self.entries)
        archive = self.archive
        changes = 0 if archive is None else archive.changes
        self.__depth += 1

        try:
            yield
        except BudgetExhausted as exc:
            # A block cut by the budget has still scored rows.
            if exc.target is self and self.__depth == 1:
                self.__fire(before, new, changes)

            raise
        else:
            if self.__depth == 1:
                self.__fire(before, new, changes)
        finally:
            self.__depth -= 1

    def __fire(self, before: int, new: int, changes: int) -> None:
        """Fire the hooks of the block that started at ``before`` evaluations."""
        archive = self.archive
        front, changed = None, True

        if archive is not None:
            front = Front(read_only(archive._F), read_only(archive._X))
            # A full archive can drop every row that the trace noted.
            changed = archive.changes != changes

        self.runner.fire(before, self.nfe, self.entries, new, front, changed)

    def evaluate(
        self, x: NDArrayType, *, corrected: bool = False
    ) -> NDArrayType | typing.Any:
        """Score one individual, then fire the hooks unless inside a block."""
        with self.block():
            return super().evaluate(x, corrected=corrected)

    def evaluate_matrix(
        self, x: NDArrayType, *, corrected: bool = False
    ) -> NDArrayType:
        """Score a block, then fire the hooks unless inside a larger one."""
        with self.block():
            return super().evaluate_matrix(x, corrected=corrected)


class HookedTarget(_Blocks, TraceTarget):
    """A `TraceTarget` that fires hooks; set `runner` before the first call."""


class HookedMultiTarget(_Blocks, TraceMultiTarget):
    """A `TraceMultiTarget` that fires hooks; set `runner` before the first call."""

    def _offer(self, solution: NDArrayType, score: typing.Any) -> None:
        """Offer one row and check it against the targets."""
        super()._offer(solution, score)

        if np.shape(solution) == (self.bounds.ndim,):
            self.runner.reach((self.nfe,), score)

    def _offer_block(self, rows: NDArrayType, scores: typing.Any) -> None:
        """Offer a block and check every row against the targets."""
        super()._offer_block(rows, scores)
        self.runner.reach(range(self.nfe - len(rows) + 1, self.nfe + 1), scores)


class HookedBuffer(KernelBuffer):
    """A buffer whose every write is one block, however the target scores it."""

    def __init__(self, *args: typing.Any) -> None:
        """Keep the hooked target, the third argument of `KernelBuffer`."""
        super().__init__(*args)
        self.__target: _Blocks = args[2]

    def apply(self, x: NDArrayType, idx: RowSelection | None = None) -> None:
        """Write and score as `KernelBuffer.apply`, then fire the hooks."""
        with self.__target.block():
            super().apply(x, idx)
