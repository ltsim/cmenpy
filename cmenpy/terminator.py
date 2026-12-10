"""Stopping criteria for a run: terminators, the epoch record they read, and Ctrl-C."""

import abc
import dataclasses
import numbers
import signal
import threading
import typing

from cmenpy.hints.option import SenseType


@dataclasses.dataclass(frozen=True)
class EpochRecord:
    """Statistics of the run at one epoch boundary.

    A record is taken after initialization (``epoch == -1``) and after every
    epoch body. Terminators and callbacks read it; nothing else is kept.

    Attributes:
        epoch: Epoch just finished; ``-1`` after initialization.
        nfe: Evaluations spent so far.
        best: Best fitness scored so far in the run, ``nan`` if none.
        mean: Mean fitness of the active, scored rows, ``nan`` if none.
        std: Standard deviation of the same rows, ``nan`` if none.
        pop_size: Number of active rows.
        wall_time: Seconds spent in the epoch body (``0.0`` after initialization).
        elapsed: Seconds since the run started.
        stall: Boundaries since the best fitness last improved.
        stall_time: Seconds since the best fitness last improved.
        ideal: For a multiobjective run, the best value of each objective so
            far, in the run's units; ``None`` for a single objective.
    """

    epoch: int
    nfe: int
    best: float
    mean: float
    std: float
    pop_size: int
    wall_time: float
    elapsed: float
    stall: int
    stall_time: float
    ideal: tuple[float, ...] | None = None


@dataclasses.dataclass(frozen=True)
class RunReport:
    """How a run ended. Read it from ``model.report`` after ``solve``.

    Attributes:
        reason: ``"epochs"`` when all epochs ran, ``"returned"`` when a
            ``@cm.declare`` function left its loop early, ``"callback"`` when
            a callback stopped the run, or the ``repr`` of the terminator
            that stopped it.
        epochs: Epoch bodies completed; ``0`` when the run stopped during
            initialization.
        nfe: Evaluations spent.
        elapsed: Seconds from the start to the end of the run.
        best: Best fitness found, ``nan`` if nothing was scored.
    """

    reason: str
    epochs: int
    nfe: int
    elapsed: float
    best: float


class BaseTerminator(abc.ABC):
    """Abstract stopping criterion.

    `check` returns a reason at every epoch boundary to stop the run, or
    ``None`` to keep going. Terminators are stateless between runs: anything
    a run needs to remember comes from the `EpochRecord`. Combine them with
    ``|`` (stop when any stops) and ``&`` (stop when all stop).
    """

    @abc.abstractmethod
    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Return the reason to stop after ``rec``, or ``None`` to continue.

        Args:
            rec: The record taken at the boundary.
            sense: ``"min"`` or ``"max"`` of the run.

        Returns:
            The stop reason, or ``None``.
        """

    def start(self) -> None:
        """Prepare for a run; called once before initialization."""

    def finish(self) -> None:
        """Release what `start` acquired; called after the run, even on error.

        It is also called when a `start` of the run failed, possibly before
        this one ran.
        """

    def _cap(self) -> tuple[int, "BaseTerminator"] | None:
        """Hard evaluation cap this terminator implies, with the terminator that set it.

        Only budgets outside an ``&`` can cap a run: ``MaxEvaluation(6) &
        MaxEpoch(1)`` does not stop a scoring call, because the epoch may still
        have to finish.
        """
        return None

    def __and__(self, other: "BaseTerminator") -> "AllOf":
        """Stop when both ``self`` and ``other`` stop."""
        return AllOf(self, other)

    def __or__(self, other: "BaseTerminator") -> "AnyOf":
        """Stop when either ``self`` or ``other`` stops."""
        return AnyOf(self, other)


class _Combined(BaseTerminator):
    """Holds child terminators and runs their lifecycle."""

    #: The operator that combines the children.
    _symbol: typing.ClassVar[str]

    def __repr__(self) -> str:
        """Write the composition with its operators, as it would be typed."""
        parts = [
            (
                f"({child!r})"
                if isinstance(child, _Combined)
                and child._symbol != self._symbol
                and len(child.children) > 1
                else repr(child)
            )
            for child in self.children
        ]

        # One child or none has no operator to show.
        if len(parts) < 2:
            return f"{type(self).__name__}({', '.join(parts)})"

        return f" {self._symbol} ".join(parts)

    def __init__(self, *children: BaseTerminator) -> None:
        """Store the child terminators."""
        self.children = children

    def start(self) -> None:
        """Start every child."""
        for child in self.children:
            child.start()

    def finish(self) -> None:
        """Finish every child, in the reverse order of `start`."""
        for child in reversed(self.children):
            child.finish()


class AnyOf(_Combined):
    """Stops as soon as one child stops; the reason is the first child's.

    Args:
        *children: The terminators to combine.
    """

    _symbol = "|"

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Return the first child's reason, or ``None``."""
        for child in self.children:
            reason = child.check(rec, sense)

            if reason is not None:
                return reason

        return None

    def _cap(self) -> tuple[int, BaseTerminator] | None:
        """The smallest cap among the children, if any child has one."""
        caps = [cap for cap in (c._cap() for c in self.children) if cap is not None]

        return min(caps, key=lambda cap: cap[0]) if caps else None


class AllOf(_Combined):
    """Stops only when every child stops; the reason joins the children's.

    Args:
        *children: The terminators to combine.
    """

    _symbol = "&"

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Return the children's reasons joined by `` & ``, or ``None``."""
        reasons = [child.check(rec, sense) for child in self.children]

        if any(reason is None for reason in reasons):
            return None

        return " & ".join(typing.cast(list[str], reasons))


@dataclasses.dataclass(frozen=True)
class MaxEvaluation(BaseTerminator):
    """Stops once ``nfe`` evaluations are spent.

    The budget is also a hard cap: a scoring call never goes past ``nfe``,
    so a run stops mid-epoch at exactly ``nfe`` evaluations. A direct
    ``ctx.target.evaluate_matrix`` block that would overshoot is rejected
    whole, so the run then ends below ``nfe``.

    Args:
        nfe: The evaluation budget; a whole number, at least 1.

    Raises:
        ValueError: If ``nfe`` is less than 1 or not a whole number.
    """

    nfe: int

    def __post_init__(self) -> None:
        """Reject a budget that cannot score anything and store it as an int."""
        if not (self.nfe >= 1 and self.nfe % 1 == 0):
            raise ValueError("MaxEvaluation needs a whole nfe >= 1.")

        object.__setattr__(self, "nfe", int(self.nfe))

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the record shows ``nfe`` evaluations spent."""
        return repr(self) if rec.nfe >= self.nfe else None

    def _cap(self) -> tuple[int, BaseTerminator]:
        """The budget itself is the cap."""
        return self.nfe, self


#: Name used by the issue tracker: ``cm.Terminator(nfe=...)``.
Terminator = MaxEvaluation


@dataclasses.dataclass(frozen=True)
class MaxEpoch(BaseTerminator):
    """Stops after ``limit`` epochs have run.

    Args:
        limit: The number of epochs.
    """

    limit: int

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once ``limit`` epochs have finished."""
        return repr(self) if rec.epoch + 1 >= self.limit else None


@dataclasses.dataclass(frozen=True)
class MaxTime(BaseTerminator):
    """Stops once ``seconds`` of wall time have passed since the run started.

    Args:
        seconds: The time limit.
    """

    seconds: float

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the run has lasted ``seconds``."""
        return repr(self) if rec.elapsed >= self.seconds else None


@dataclasses.dataclass(frozen=True)
class MaxPatience(BaseTerminator):
    """Stops after the best fitness has not improved for ``ms`` milliseconds.

    Args:
        ms: The patience, in milliseconds.
    """

    ms: float

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the best has stood still for ``ms`` milliseconds."""
        return repr(self) if rec.stall_time * 1000 >= self.ms else None


@dataclasses.dataclass(frozen=True)
class EpochStagnation(BaseTerminator):
    """Stops after ``generations`` epoch boundaries without an improved best.

    Args:
        generations: Boundaries without improvement that end the run.
    """

    generations: int

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the best has stalled for ``generations`` boundaries."""
        return repr(self) if rec.stall >= self.generations else None


@dataclasses.dataclass(frozen=True, repr=False)
class TargetFitness(BaseTerminator):
    """Stops once the best fitness reaches ``value``.

    Reaching means ``<=`` ``value`` when minimizing and ``>=`` when maximizing.
    In a multiobjective run it watches one objective, its best value so far.

    Args:
        value: The goal fitness.
        objective: Index of the objective to watch; ``0`` for a single objective.

    Raises:
        TypeError: If ``objective`` is not an integer.
    """

    value: float
    objective: int = 0

    def __post_init__(self) -> None:
        """Reject an objective that cannot be an index and store it as an int."""
        index = self.objective

        if isinstance(index, bool) or not isinstance(index, numbers.Integral):
            raise TypeError(
                f"TargetFitness objective must be an integer index, not {index!r}."
            )

        object.__setattr__(self, "objective", int(index))

    def __repr__(self) -> str:
        """Show the objective only when it is not the first."""
        extra = f", objective={self.objective}" if self.objective else ""

        return f"TargetFitness(value={self.value!r}{extra})"

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the watched fitness has reached the goal."""
        if isinstance(sense, str):
            fitness, direction = rec.best, sense
        else:
            # A multiobjective record always carries its ideal point.
            assert rec.ideal is not None
            fitness, direction = rec.ideal[self.objective], sense[self.objective]

        reached = fitness <= self.value if direction == "min" else fitness >= self.value

        return repr(self) if reached else None


@dataclasses.dataclass(frozen=True)
class SpreadFitness(BaseTerminator):
    """Stops once the active population's fitness standard deviation is small.

    Args:
        tolerance: The largest standard deviation that still stops the run.
    """

    tolerance: float

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once the population has converged to within ``tolerance``."""
        return repr(self) if rec.std <= self.tolerance else None


def reject_fitness_terminators(
    terminator: BaseTerminator | None, objectives: int
) -> None:
    """Check that the fitness terminators of a run name an existing objective.

    Args:
        terminator: The terminator of the run, possibly a composition.
        objectives: Number of objectives of the run; ``1`` for a single one.

    Raises:
        ValueError: If a `TargetFitness` names an objective the run does not
            have, or, with several objectives, if it contains `SpreadFitness`.
    """
    if isinstance(terminator, _Combined):
        for child in terminator.children:
            reject_fitness_terminators(child, objectives)
    elif isinstance(terminator, TargetFitness):
        if not 0 <= terminator.objective < objectives:
            raise ValueError(
                f"TargetFitness objective {terminator.objective} is out of range "
                f"for a run with {objectives} objective(s)."
            )
    elif isinstance(terminator, SpreadFitness) and objectives > 1:
        raise ValueError(
            "SpreadFitness needs a single fitness; it cannot stop a "
            "multiobjective run."
        )


class UserInterrupt(BaseTerminator):
    """Stops the run at the next boundary after a Ctrl-C (SIGINT).

    The first Ctrl-C only requests the stop, so the current epoch finishes and
    the best solution is still returned. A second Ctrl-C is passed to the
    handler that was installed before the run, so it can still abort.

    The handler is installed only from the main thread, and not when SIGINT is
    ignored; otherwise the terminator never stops the run.
    """

    def __init__(self) -> None:
        """Create the terminator with no interrupt requested."""
        self.__requested = False
        self.__previous: typing.Any = None
        self.__installed = False

    def __repr__(self) -> str:
        """Return ``UserInterrupt()``."""
        return "UserInterrupt()"

    def start(self) -> None:
        """Clear any earlier request and install the SIGINT handler."""
        self.__requested = False

        # The same instance may appear twice in a composition.
        if self.__installed:
            return

        if threading.current_thread() is not threading.main_thread():
            return

        previous = signal.getsignal(signal.SIGINT)

        if previous == signal.SIG_IGN:
            return

        self.__previous = previous
        signal.signal(signal.SIGINT, self.__handle)
        self.__installed = True

    def finish(self) -> None:
        """Restore the handler that was installed before the run."""
        if self.__installed:
            signal.signal(signal.SIGINT, self.__previous)
            self.__installed = False

    def check(self, rec: EpochRecord, sense: SenseType) -> str | None:
        """Stop once a Ctrl-C has been received."""
        return repr(self) if self.__requested else None

    def __handle(self, signum: int, frame: typing.Any) -> None:
        """Request the stop, or pass a repeated Ctrl-C to the previous handler."""
        if not self.__requested:
            self.__requested = True

            return

        previous = self.__previous

        if callable(previous):
            previous(signum, frame)
        elif previous is signal.SIG_DFL:
            raise KeyboardInterrupt
