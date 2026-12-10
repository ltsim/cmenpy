"""The function-style model (`FunctionOptimizerModel`) built by ``@cm.declare``."""

import functools
import typing

from cmenpy.bounds import Bounds, SequenceStructure
from cmenpy.context import MainContextManager, RunResult
from cmenpy.decoder import BaseDecoder
from cmenpy.fields import field_default
from cmenpy.hints import ScalarType
from cmenpy.hints.option import SenseSpec
from cmenpy.history import Tracker
from cmenpy.model.optimizer.base import (
    BaseOptimizer,
    build_context_manager,
    run_monitored,
    split_seed,
    warn_debug,
    warn_tracker,
)
from cmenpy.model.optimizer.functions.params import (
    ExceptionTypeParams,
    ExceptionValueParams,
    FunctionParamsArguments,
)
from cmenpy.model.optimizer.functions.protocols import (
    AlgorithmFunction,
    CallableFunction,
)
from cmenpy.monitor import RunCallback
from cmenpy.target import Target
from cmenpy.terminator import BaseTerminator, RunReport
from cmenpy.tracker import EpochHistory


class FunctionOptimizerModel(BaseOptimizer):
    """Model built by ``@cm.declare`` from a function.

    The wrapped function receives ``(args, epoch, ctx)`` and drives the
    whole run. Bind parameters by calling the model, then `solve`.

    Args:
        alias: Display name; overwritten by the function name on ``define``.
        seed: Random seed forwarded to the run.
        **kwargs: ``name=cm.Argument[...]`` field declarations.

    Attributes:
        alias: The model name.
        tracker: Deprecated; the snapshots of ``debug=True``.
    """

    def __init__(
        self,
        alias: str = "Optimizer",
        seed: int | None = None,
        **kwargs: typing.Any,
    ):
        """Initialize the model state (alias, arguments, seed, debug, sense)."""
        self.__alias = alias
        self.__func: AlgorithmFunction | None = None
        self.__inner: CallableFunction | None = None
        self.__resource: MainContextManager | None = None
        self.__fields: dict[str, typing.Any] = kwargs
        self.__arguments: FunctionParamsArguments = FunctionParamsArguments(kwargs)
        self.__seed: int | None = seed
        self.__debug = False

    @property
    def alias(self) -> str:
        """The model name."""
        return self.__alias

    @property
    def tracker(self) -> list[EpochHistory]:
        """Deprecated: the snapshots of ``debug=True``."""
        warn_tracker()

        if self.__resource is None:
            return []

        return self.__resource.tracker.history

    @property
    def report(self) -> RunReport | None:
        """How the last ``solve`` ended, or ``None`` before the first run."""
        if self.__resource is None:
            return None

        return self.__resource.report

    @property
    def history(self) -> Tracker | None:
        """The `Tracker` of the last ``solve``, or ``None`` without ``history=``."""
        if self.__resource is None:
            return None

        return self.__resource.history

    def __bound_arguments(self) -> dict[str, typing.Any]:
        """The value each declared argument has in the next run."""
        bound = vars(self.__arguments)
        values = {
            name: bound[name] if name in bound else field_default(field_type)
            for name, field_type in self.__fields.items()
        }

        return {name: value for name, value in values.items() if value is not None}

    def define(self, func: AlgorithmFunction) -> "FunctionOptimizerModel":
        """Bind ``func`` as the run driver, building the solve closure.

        Args:
            func: The ``(args, epoch, ctx) -> None`` algorithm function.

        Returns:
            The model itself, for chaining.
        """

        @functools.wraps(func)
        def wrapper(
            f: Target,
            bounds: Bounds | SequenceStructure[ScalarType] | None = None,
            epochs: int | None = None,
            pop_size: int | None = None,
            pop_range: tuple[int, int] | None = None,
            sense: SenseSpec = "min",
            space: BaseDecoder | None = None,
            *,
            terminator: BaseTerminator | None = None,
            callback: RunCallback | None = None,
            history: Tracker | bool | None = False,
        ) -> RunResult:
            self.__resource = build_context_manager(
                f,
                bounds,
                epochs,
                pop_size,
                pop_range,
                self.__seed,
                self.__debug,
                sense,
                space,
                terminator,
                callback,
                alias=self.__alias,
                history=history,
                arguments=self.__bound_arguments,
            )
            resource = self.__resource

            # Each run reads fresh copies of the declared defaults.
            self.__arguments._defaults.clear()

            def body() -> None:
                func(
                    args=self.__arguments,
                    epoch=resource.epoch_it,
                    ctx=resource.context(),
                )

            return run_monitored(resource, body)

        self.__func = func
        self.__alias = func.__name__
        self.__inner = typing.cast(CallableFunction, wrapper)

        return self

    def solve(
        self,
        f: Target,
        bounds: Bounds | SequenceStructure[ScalarType] | None = None,
        epochs: int | None = None,
        pop_size: int | None = None,
        pop_range: tuple[int, int] | None = None,
        debug: bool = False,
        sense: SenseSpec = "min",
        *,
        space: BaseDecoder | None = None,
        terminator: BaseTerminator | None = None,
        callback: RunCallback | None = None,
        history: Tracker | bool | None = False,
    ) -> RunResult:
        """Run the optimization and return the best ``(fitness, solution)``.

        Args:
            f: The objective callable.
            bounds: The search space (or bounds sequence).
            epochs: Total number of epochs.
            pop_size: Population size.
            pop_range: ``(min, max)`` allowed population sizes.
            debug: Deprecated; fills `model.tracker`.
            sense: ``"min"`` (default) or ``"max"``. A sequence with one of them
                per objective makes the run multiobjective.
            space: Decoder of a combinatorial space, instead of ``bounds``.
            terminator: Stops the run early, e.g. ``cm.MaxEvaluation(nfe=...)``.
                A budget in it caps the evaluations exactly.
            callback: Called with each `EpochRecord`; a truthy return stops
                the run.
            history: A `cm.Tracker` that records the run, or ``True`` for a
                new one; read it from `model.history`. Default ``False``,
                which records nothing.

        Returns:
            A `RunResult`: the best fitness and the best solution found, or in a
            multiobjective run the Pareto front (decoded when ``space`` is
            given).

        Raises:
            NotImplementedError: If no function was bound via ``define``.
        """
        if debug:
            warn_debug()

        self.__debug = debug

        if self.__inner is not None:
            return self.__inner(
                f=f,
                bounds=bounds,
                epochs=epochs,
                pop_size=pop_size,
                pop_range=pop_range,
                sense=sense,
                space=space,
                terminator=terminator,
                callback=callback,
                history=history,
            )

        raise NotImplementedError()

    def __call__(
        self, *args: typing.Any, seed: int | None = None, **kwargs: typing.Any
    ) -> "FunctionOptimizerModel":
        """Return a new model bound to these argument values and seed.

        This model is left unchanged, so several configurations can coexist.
        The new model gets its own closure over itself, so it does not share
        arguments, seed, tracker or history with this one. A positional seed
        is deprecated; any further positional values are ignored, as before.

        Args:
            *args: Deprecated leading seed; other positional values are ignored.
            seed: Random seed forwarded to the run.
            **kwargs: ``cm.Argument`` values to bind.

        Returns:
            A new `FunctionOptimizerModel` bound to the given values.

        Raises:
            ValueError: If an argument value is invalid.
            TypeError: If an argument type is invalid, or the seed is given
                both positionally and as a keyword.
            NotImplementedError: If no function was bound via ``define``.
        """
        seed, _ = split_seed(args, seed)

        if self.__func is None:
            raise NotImplementedError()

        bound = FunctionOptimizerModel(seed=seed, **self.__fields)
        bound.define(self.__func)

        try:
            # Values already bound here carry over to the new model.
            inherited = {
                k: v
                for k, v in vars(self.__arguments).items()
                if k not in ("_fields", "_defaults")
            }
            bound.__arguments.load({**inherited, **kwargs})
        except ExceptionValueParams as e:
            raise ValueError(f"Invalid value in arguments: {e!s}")
        except ExceptionTypeParams as e:
            raise TypeError(f"Invalid type in arguments: {e!s}")

        return bound


__all__ = [
    "AlgorithmFunction",
    "CallableFunction",
    "ExceptionTypeParams",
    "ExceptionValueParams",
    "FunctionOptimizerModel",
    "FunctionParamsArguments",
]
