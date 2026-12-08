"""Abstract optimizer base (`BaseOptimizer`) and the context-builder helper."""

import abc
import typing
import warnings

from cmenpy.bounds import Bounds, SequenceStructure, create_bounds
from cmenpy.context import MainContextManager
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType, ScalarType
from cmenpy.hints.option import SenseType
from cmenpy.kernel import KernelSize
from cmenpy.target import Target
from cmenpy.tracker import EpochHistory


class BaseOptimizer(abc.ABC):
    """Abstract base every optimizer model satisfies.

    Defines the `solve` contract, the ``__call__`` configuration
    hook, the `alias` name, and the `tracker` history.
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
        sense: SenseType = "min",
        *,
        space: BaseDecoder | None = None,
    ) -> tuple[float, NDArrayType]:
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
        """Per-epoch history (empty before the first ``solve``)."""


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


# REVIEW(cmenlab): no public way to drive or hook the loop. This helper plus
# model_class() works but is internal -> add solve(..., callback=fn) called from
# EpochIteration, which covers both styles, passing epoch, nfe and best; a true return
# stops the run.
def build_context_manager(
    f: Target,
    bounds: Bounds | SequenceStructure[ScalarType] | None,
    epochs: int | None,
    pop_size: int | None,
    pop_range: tuple[int, int] | None,
    seed: int | None,
    debug: bool,
    sense: SenseType,
    space: BaseDecoder | None = None,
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
        sense: ``"min"`` (default) or ``"max"``.
        space: Decoder of a combinatorial space, instead of ``bounds``.

    Returns:
        The wired per-run resource holder.

    Raises:
        TypeError: If ``epochs`` or ``pop_size`` is missing, or not exactly
            one of ``bounds`` and ``space`` is given.
        IndexError: If ``pop_size`` falls outside ``pop_range``.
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
        f, create_bounds(bounds), epochs, size, seed, debug, sense, space
    )
