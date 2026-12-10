"""Abstract optimizer base (`BaseOptimizer`) and the context-builder helper."""

import abc
import typing
import warnings

from cmenpy.bounds import Bounds, SequenceStructure, create_bounds
from cmenpy.context import MainContextManager, RunResult
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import ScalarType
from cmenpy.hints.option import RunSense, SenseSpec
from cmenpy.history import Tracker
from cmenpy.kernel import KernelSize
from cmenpy.monitor import RunCallback
from cmenpy.target import BudgetExhausted, Target
from cmenpy.terminator import BaseTerminator, RunReport
from cmenpy.tracker import EpochHistory


class BaseOptimizer(abc.ABC):
    """Abstract base every optimizer model satisfies.

    Defines the `solve` contract, the ``__call__`` configuration
    hook, the `alias` name, and the `history` of a run.
    """

    @abc.abstractmethod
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
        """Run the optimization and return the best ``(fitness, solution)``."""

    @abc.abstractmethod
    def __call__(self, *args: typing.Any, **kwargs: typing.Any) -> "BaseOptimizer":
        """Bind the model parameters and return the configured model."""

    @property
    @abc.abstractmethod
    def alias(self) -> str:
        """The model name."""

    def __repr__(self) -> str:
        """Return a ``Model(alias=...)`` representation."""
        return f"{self.__class__.__name__}(alias={self.alias})"

    @property
    @abc.abstractmethod
    def tracker(self) -> list[EpochHistory]:
        """Deprecated: the snapshots of ``debug=True``."""

    @property
    @abc.abstractmethod
    def history(self) -> Tracker | None:
        """The `Tracker` of the last ``solve``, or ``None`` without ``history=``."""

    @property
    @abc.abstractmethod
    def report(self) -> RunReport | None:
        """How the last ``solve`` ended, or ``None`` before the first run."""


def run_monitored(
    resource: MainContextManager, body: typing.Callable[[], None]
) -> RunResult:
    """Run ``body`` as one monitored run and return its best ``(fitness, solution)``.

    ``body`` covers initialization and the epochs. A `BudgetExhausted` raised
    by the run's own budget ends the run cleanly; one raised by a budget the
    caller wrapped around the objective propagates. The terminator is finished
    even when its start or the objective raises.

    Args:
        resource: The run's `MainContextManager`.
        body: Runs the model's initialization and epoch loop.

    Returns:
        The best fitness and the best solution found.
    """
    try:
        resource.start()
        body()
    except BudgetExhausted as exc:
        if not resource.stop_on_budget(exc):
            raise
    else:
        resource.stop()
    finally:
        resource.finish()

    return resource.result()


def split_seed(
    args: tuple[typing.Any, ...], seed: int | None
) -> tuple[int | None, tuple[typing.Any, ...]]:
    """Resolve the seed of a model call that may still pass it positionally.

    ``seed`` is keyword-only. A leading positional value is still taken as
    the seed for one release, with a `DeprecationWarning` pointing at the
    caller's line; the remaining positional values are returned as fields.

    Args:
        args: The positional arguments of the model call.
        seed: The keyword ``seed`` of the call.

    Returns:
        The resolved seed and the positional values that are field values.

    Raises:
        TypeError: If the seed is given both positionally and as a keyword.
    """
    if not args:
        return seed, ()

    if seed is not None:
        raise TypeError("seed was given both positionally and as a keyword")

    warnings.warn(
        "Passing the seed positionally is deprecated; use the keyword "
        "argument `seed=` instead.",
        DeprecationWarning,
        stacklevel=3,
    )

    return args[0], args[1:]


def warn_debug() -> None:
    """Warn the caller of ``solve`` that ``debug=True`` is deprecated."""
    warnings.warn(
        "`debug=True` is deprecated; use `history=cm.Tracker(snapshots='buffer')`.",
        DeprecationWarning,
        stacklevel=3,
    )


def warn_tracker() -> None:
    """Warn the reader of ``model.tracker`` that it is deprecated."""
    warnings.warn(
        "`model.tracker` is deprecated; use `model.history` with "
        "`history=cm.Tracker(snapshots='buffer')`.",
        DeprecationWarning,
        stacklevel=3,
    )


def resolve_history(history: Tracker | bool | None) -> Tracker | None:
    """Turn the ``history`` argument of `solve` into a `Tracker`, or ``None``.

    Args:
        history: ``False``/``None`` for none, ``True`` for a new `Tracker`, or
            the `Tracker` to use.

    Returns:
        The tracker of the run, or ``None``.

    Raises:
        TypeError: If ``history`` is anything else, such as a path.
    """
    if history is None or history is False:
        return None

    if history is True:
        return Tracker()

    if isinstance(history, Tracker):
        return history

    raise TypeError(f"`history` takes True or a cm.Tracker, not {history!r}.")


def normalize_sense(sense: SenseSpec) -> RunSense:
    """Turn the ``sense`` argument of `solve` into the sense of the run.

    Args:
        sense: ``"min"``, ``"max"``, or a sequence with one of them per
            objective.

    Returns:
        The string for one objective, else a tuple with one entry each.

    Raises:
        ValueError: If a word is not ``"min"`` or ``"max"``, or a sequence
            is empty.
    """
    words = (sense,) if isinstance(sense, str) else tuple(sense)

    if not words:
        raise ValueError("`sense` needs at least one 'min' or 'max'.")

    for word in words:
        if word not in ("min", "max"):
            raise ValueError(f"`sense` must be 'min' or 'max', not {word!r}.")

    return words[0] if len(words) == 1 else words


def build_context_manager(
    f: Target,
    bounds: Bounds | SequenceStructure[ScalarType] | None,
    epochs: int | None,
    pop_size: int | None,
    pop_range: tuple[int, int] | None,
    seed: int | None,
    debug: bool,
    sense: SenseSpec,
    space: BaseDecoder | None = None,
    terminator: BaseTerminator | None = None,
    callback: RunCallback | None = None,
    *,
    alias: str = "",
    history: Tracker | bool | None = False,
    arguments: typing.Callable[[], typing.Mapping[str, typing.Any]] | None = None,
    compile_options: typing.Mapping[str, typing.Any] | None = None,
) -> MainContextManager:
    """Validate the arguments of ``solve`` and build a `MainContextManager`.

    Args:
        f: The objective callable.
        bounds: The search space (or bounds sequence).
        epochs: Total number of epochs.
        pop_size: Initial population size.
        pop_range: ``(min, max)`` allowed population sizes.
        seed: Random seed.
        debug: Record per-epoch history.
        sense: ``"min"`` (default) or ``"max"``, or one of them per objective.
        space: Decoder of a combinatorial space, instead of ``bounds``.
        terminator: Stopping criterion of the run.
        callback: Called with each epoch record; a truthy return stops the run.
        alias: Model name, stored in the run data.
        history: What records the run; see `solve`.
        arguments: Returns the bound model arguments, for the run data.
        compile_options: Compile options of the model, for the run data.

    Returns:
        The wired per-run resource holder.

    Raises:
        TypeError: If ``epochs`` or ``pop_size`` is missing, not exactly one
            of ``bounds`` and ``space`` is given, or ``history`` is not a
            `Tracker`, ``bool`` or ``None``.
        IndexError: If ``pop_size`` falls outside ``pop_range``.
        ValueError: If ``sense`` is invalid, or ``terminator`` needs a single
            fitness in a multiobjective run.
    """
    if epochs is None or pop_size is None:
        raise TypeError("`solve` requires `epochs` and `pop_size`.")

    if isinstance(bounds, BaseDecoder):
        raise TypeError("Pass a decoder as `space=`, not as `bounds`.")

    if space is not None:
        if bounds is not None:
            raise TypeError("Pass either `bounds` or `space`, not both.")

        bounds = space.bounds
    elif bounds is None:
        raise TypeError("`solve` requires `bounds` or `space`.")

    if pop_range is None:
        pop_range = pop_size, pop_size

    min_pop, max_pop = pop_range

    if min_pop > max_pop or pop_size < min_pop:
        raise IndexError("Population size is too small.")
    elif pop_size > max_pop:
        raise IndexError("Population size is too large.")

    size = KernelSize(pop_size, min_size=min_pop, max_size=max_pop)

    return MainContextManager(
        f,
        create_bounds(bounds),
        epochs,
        size,
        seed,
        debug,
        normalize_sense(sense),
        space,
        terminator,
        callback,
        alias=alias,
        history=resolve_history(history),
        arguments=arguments,
        compile_options=compile_options,
    )
