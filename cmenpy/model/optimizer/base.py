"""Abstract optimizer base (`BaseOptimizer`) and the context-builder helper."""

import abc
import typing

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
