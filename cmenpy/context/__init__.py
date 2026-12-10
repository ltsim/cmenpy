"""Per-epoch run context (`Context`) and its owner (`MainContextManager`)."""

import math
import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.decoder import BaseDecoder
from cmenpy.epoch import EpochIteration
from cmenpy.generator import DefaultGenerator
from cmenpy.hints.option import RunSense
from cmenpy.history import SCHEMA, Meta, Tracker
from cmenpy.history.declare import declaration_of
from cmenpy.history.meta import objective_name, plain
from cmenpy.history.probe import (
    HookedBuffer,
    HookedMultiTarget,
    HookedTarget,
    HookRunner,
    TraceMultiTarget,
    TraceTarget,
)
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.monitor import RunCallback, RunMonitor
from cmenpy.target import (
    BudgetExhausted,
    MultiObjectiveTargetFunction,
    Target,
    TargetFunction,
)
from cmenpy.terminator import (
    BaseTerminator,
    RunReport,
    reject_fitness_terminators,
)
from cmenpy.tracker import Tracker as DebugTracker


class RunResult(typing.NamedTuple):
    """What `solve` returns; unpacks as ``fitness, solution``.

    A single-objective run holds the best fitness (a float) and the best
    solution. A multiobjective run holds the Pareto front: ``fitness`` is the
    ``(k, m)`` objectives and ``solution`` the matching ``k`` solutions,
    decoded when the run has a ``space``.

    With a `cm.Space` the decoded solution is not one array but a tuple with
    one array per part, in the order the parts were declared. In a
    multiobjective run each of those arrays has ``k`` rows, so the ``i``-th
    point of the front is ``tuple(part[i] for part in front)``.
    """

    fitness: typing.Any
    solution: typing.Any

    @property
    def front(self) -> typing.Any:
        """The solutions of the Pareto front; the same object as ``solution``."""
        return self.solution


class Context:
    """Read-only view of the run handed to ``initialize``/``evolve``.

    A fresh ``Context`` is built for every epoch. It exposes the search
    space, the population buffer, the random generator, the optimization
    sense, and the current/total epoch counters.

    Attributes:
        target: The wrapped objective (counts NFE, enforces any budget).
        bounds: The search space (``lows``, ``ups``, ``sample``, ``clip``).
        space: Decoder of a combinatorial space, or ``None``.
        buff: The buffer backing the population.
        rng: Seeded random generator.
        sense: ``"min"`` or ``"max"``; a tuple of them in a multiobjective run.
        epoch: Current epoch index.
        epochs: Total number of epochs.
        recording: Whether a `cm.Tracker` records the run.
    """

    def __init__(
        self,
        target: TargetFunction,
        bounds: Bounds,
        buffer: KernelBuffer,
        generator: DefaultGenerator,
        sense: RunSense,
        epoch_it: EpochIteration,
        space: BaseDecoder | None = None,
        history: Tracker | None = None,
    ):
        """Wrap the run resources into a per-epoch view."""
        self.__history = history
        self.__space = space
        self.__target = target
        self.__bounds = bounds
        self.__buff = buffer
        self.__generator = generator
        self.__sense = sense
        self.__epoch_it = epoch_it

    @property
    def target(self) -> TargetFunction:
        """The wrapped objective (counts NFE, enforces any budget)."""
        return self.__target

    @property
    def bounds(self) -> Bounds:
        """The search space (``lows``, ``ups``, ``ndim``, ``sample``, ``clip``)."""
        return self.__bounds

    @property
    def space(self) -> BaseDecoder | None:
        """Decoder of a combinatorial space, or ``None``."""
        return self.__space

    @property
    def buff(self) -> KernelBuffer:
        """The buffer backing the population."""
        return self.__buff

    @property
    def rng(self) -> np.random.Generator:
        """Seeded random generator."""
        return self.__generator.rng

    @property
    def sense(self) -> typing.Any:
        """``"min"`` or ``"max"``; a tuple of them in a multiobjective run."""
        return self.__sense

    @property
    def epoch(self) -> int:
        """Current epoch index."""
        return self.__epoch_it.current

    @property
    def epochs(self) -> int:
        """Total number of epochs."""
        return self.__epoch_it.max

    @property
    def recording(self) -> bool:
        """Whether a `cm.Tracker` records the run."""
        return self.__history is not None

    def record(self, **values: float) -> None:
        """Fill ``cm.Record`` fields in the row of the next boundary.

        Does nothing without a tracker. Guard with ``ctx.recording`` to skip
        building the values.

        Args:
            **values: Value of each ``cm.Record`` field.

        Raises:
            ValueError: If a tracker is attached and a name is not a ``cm.Record``
                field of its metrics (any name, when it has none).
        """
        if self.__history is not None:
            self.__history._record(values)


class MainContextManager:
    """Owns every per-run resource and builds the per-epoch ``Context``.

    This is the internal orchestrator created by ``solve``. It wires the
    objective, bounds, buffer, generator, tracker and epoch iterator
    together and hands out `Context` views.

    Args:
        f: The objective callable.
        bounds: The search space.
        epochs: Total number of epochs.
        size: Population size (current, min, max).
        seed: Random seed forwarded to the generator.
        debug: Record per-epoch history. Default ``False``.
        sense: ``"min"`` (default) or ``"max"``, or a tuple with one of them
            per objective.
        space: Decoder of a combinatorial space; ``bounds`` are then its
            row limits.
        terminator: Stopping criterion of the run. A budget it implies caps
            the objective's evaluations. Default ``None``.
        callback: Called with each `EpochRecord`; a truthy return stops the
            run. Default ``None``.
        alias: Model name, stored in the run data.
        history: Records the run. Default ``None``.
        arguments: Returns the bound model arguments; only called with a
            ``history``.
        compile_options: Compile options of the model.

    Attributes:
        epoch_it: The epoch iterator driving the run.
        buffer: The population buffer.
        tracker: The recorder of ``debug=True``.
        target: The objective wrapper; spends the run's budget.
    """

    def __init__(
        self,
        f: Target,
        bounds: Bounds,
        epochs: int,
        size: KernelSize,
        seed: int | None = None,
        debug: bool = False,
        sense: RunSense = "min",
        space: BaseDecoder | None = None,
        terminator: BaseTerminator | None = None,
        callback: RunCallback | None = None,
        alias: str = "",
        history: Tracker | None = None,
        arguments: typing.Callable[[], typing.Mapping[str, typing.Any]] | None = None,
        compile_options: typing.Mapping[str, typing.Any] | None = None,
    ):
        """Wire the objective, buffer, generator, tracker and epoch iterator."""
        cap = None if terminator is None else terminator._cap()

        self.__space = space
        max_nfe = None if cap is None else cap[0]
        self.__target: TargetFunction

        objectives = 1 if isinstance(sense, str) else len(sense)
        reject_fitness_terminators(terminator, objectives)

        # What a tracked wrapper appends improvements to.
        self.__trace: list[typing.Any] = []
        runner = None

        if history is not None:
            declared = declaration_of(history.metrics)

            # Raises on a wrong target before anything is evaluated.
            if declared is not None and declared.hooks:
                runner = HookRunner(history.metrics, declared.hooks, sense)

        self.__events = [] if runner is None else runner.events

        if isinstance(sense, str):
            if history is None:
                self.__target = TargetFunction(f, bounds, max_nfe, sense, space)
            else:
                single = TraceTarget if runner is None else HookedTarget
                probe = single(f, bounds, max_nfe, sense, space)
                self.__target, self.__trace = probe, probe.entries
        elif history is None:
            self.__target = MultiObjectiveTargetFunction(
                f, bounds, max_nfe, sense, space, capacity=size.max
            )
        else:
            several = TraceMultiTarget if runner is None else HookedMultiTarget
            multi = several(f, bounds, max_nfe, sense, space, capacity=size.max)
            self.__target, self.__trace = multi, multi.entries

        if isinstance(self.__target, (HookedTarget, HookedMultiTarget)):
            assert runner is not None
            self.__target.runner = runner

        self.__budget_reason = None if cap is None else repr(cap[1])
        buffer_class = KernelBuffer if runner is None else HookedBuffer
        self.__k_buff = buffer_class(size, bounds, self.__target, sense)
        self.__generator = DefaultGenerator(seed=seed)
        self.__tracker = DebugTracker(self.__k_buff)
        self.__history = history
        self.__recording = False
        self.__monitor = RunMonitor(
            terminator, callback, self.__target, self.__k_buff, sense, history
        )
        monitored = (
            terminator is not None or callback is not None or history is not None
        )
        self.__epoch_it = EpochIteration(
            epochs,
            self.__tracker,
            self.__target,
            debug,
            self.__monitor if monitored else None,
        )

        if runner is not None:
            epoch_it = self.__epoch_it
            runner.epoch = lambda: epoch_it.unfinished()[0]

        self.__bounds = bounds
        self.__sense = sense
        self.__report: RunReport | None = None
        self.__run_data: dict[str, typing.Any] = {}

        if history is None:
            return

        # Imported here: the package imports this module while it is being built.
        import cmenpy

        entropy = None

        if seed is None:
            seed_seq = self.__generator.rng.bit_generator.seed_seq
            entropy = getattr(seed_seq, "entropy", None)

        bound = {} if arguments is None else arguments()
        self.__run_data = {
            "schema": SCHEMA,
            "version": cmenpy.__version__,
            "alias": alias,
            "seed": plain(seed),
            "entropy": entropy,
            "objective": objective_name(f),
            "sense": sense,
            "bounds": tuple(zip(bounds.lows.tolist(), bounds.ups.tolist())),
            "epochs": int(epochs),
            "pop_size": int(size.size),
            "pop_range": (int(size.min), int(size.max)),
            "arguments": Meta({name: plain(value) for name, value in bound.items()}),
            "compile_options": Meta(
                {
                    "numba": None,
                    "parallel": False,
                    "fastmath": False,
                    "cache": False,
                    **(compile_options or {}),
                }
            ),
            "terminator": None if terminator is None else repr(terminator),
            # Known when the run ends.
            "reason": None,
            "nfe": None,
            "best": None,
            "best_index": None,
        }

    def context(self) -> Context:
        """Build the per-epoch `Context` view over the run's resources."""
        return Context(
            target=self.__target,
            bounds=self.__bounds,
            buffer=self.__k_buff,
            generator=self.__generator,
            sense=self.__sense,
            epoch_it=self.__epoch_it,
            space=self.__space,
            history=self.__history,
        )

    def start(self) -> None:
        """Begin a run: clear the previous report, start the monitor and the recording."""
        self.__report = None
        self.__monitor.start()

        # Last, so a failing terminator leaves the previous recording alone.
        if self.__history is not None:
            self.__history._start(
                self.__run_data,
                self.__k_buff,
                self.__target,
                self.__trace,
                self.__events,
                self.__space,
            )
            self.__recording = True
            self.__history._initialize()

    def stop(self, reason: str | None = None) -> None:
        """End the run and build its `RunReport`.

        Args:
            reason: Why the run ended, for a budget stop. ``None`` takes the
                monitor's reason, or ``"epochs"``/``"returned"`` when the
                epochs ran out or the loop was left early.
        """
        if reason is None:
            reason = self.__monitor.reason

        if reason is None:
            done = self.__epoch_it.completed == self.__epoch_it.max
            reason = "epochs" if done else "returned"

        history = self.__history

        # A loop left early, or work after it, has no boundary of its own.
        if history is not None and history._behind(self.__target.nfe):
            self.__monitor.close(*self.__epoch_it.unfinished())

        found = self.__target.best
        best = math.nan if found is None else found[0]

        self.__report = RunReport(
            reason=reason,
            epochs=self.__epoch_it.completed,
            nfe=self.__target.nfe,
            elapsed=self.__monitor.elapsed,
            best=best,
        )

    def finish(self) -> None:
        """Release what the run acquired; called even when `start` or the run raised."""
        try:
            self.__monitor.finish()
        finally:
            if self.__history is not None and self.__recording:
                self.__recording = False
                report = self.__report
                self.__history._finish(None if report is None else report.reason)

    def stop_on_budget(self, exc: BudgetExhausted) -> bool:
        """Turn a budget stop of this run into a clean stop.

        Args:
            exc: The budget exception raised during the run.

        Returns:
            ``True`` when the budget is this run's own and the run stopped
            cleanly, ``False`` when the caller must re-raise ``exc``.
        """
        if exc.target is not self.__target:
            return False

        # A loop that already stopped has its final record and keeps its reason.
        if self.__monitor.reason is None:
            self.__monitor.last(*self.__epoch_it.unfinished())
            self.stop(self.__budget_reason)
        else:
            self.stop()

        return True

    @property
    def report(self) -> RunReport | None:
        """How the last run ended, or ``None`` if it has not ended cleanly."""
        return self.__report

    @property
    def history(self) -> Tracker | None:
        """The tracker of this run, or ``None`` without one."""
        return self.__history

    def result(self) -> RunResult:
        """Return the best ``(fitness, solution)`` scored during the run.

        Falls back to the best row of the buffer when the run scored nothing.
        A multiobjective run returns its Pareto archive, empty when nothing but
        NaN was scored. In a combinatorial space solutions are returned decoded.
        """
        archive = self.__target.archive

        if archive is not None:
            X = archive.X

            if self.__space is not None:
                X = self.__space.decode(X)

            return RunResult(archive.F, X)

        found = self.__target.best

        if found is None:
            row = self.__k_buff.raw[self.__k_buff.idx.best]
            found = float(row[0]), self.__target.correct(row[1:].copy())

        if self.__space is None:
            return RunResult(*found)

        return RunResult(found[0], self.__space.decode(found[1]))

    @property
    def epoch_it(self) -> EpochIteration:
        """The epoch iterator driving the run."""
        return self.__epoch_it

    @property
    def buffer(self) -> KernelBuffer:
        """The population buffer."""
        return self.__k_buff

    @property
    def tracker(self) -> DebugTracker:
        """The recorder of ``debug=True``."""
        return self.__tracker
