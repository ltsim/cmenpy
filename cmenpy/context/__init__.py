"""Per-epoch run context (`Context`) and its owner (`MainContextManager`)."""

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.decoder import BaseDecoder
from cmenpy.epoch import EpochIteration
from cmenpy.generator import DefaultGenerator
from cmenpy.hints import NDArrayType
from cmenpy.hints.option import SenseType
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.target import Target, TargetFunction
from cmenpy.tracker import Tracker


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
        sense: ``"min"`` or ``"max"``.
        epoch: Current epoch index.
        epochs: Total number of epochs.
    """

    def __init__(
        self,
        target: TargetFunction,
        bounds: Bounds,
        buffer: KernelBuffer,
        generator: DefaultGenerator,
        sense: SenseType,
        epoch_it: EpochIteration,
        space: BaseDecoder | None = None,
    ):
        """Wrap the run resources into a per-epoch view."""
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
    def sense(self) -> SenseType:
        """``"min"`` or ``"max"``."""
        return self.__sense

    @property
    def epoch(self) -> int:
        """Current epoch index."""
        return self.__epoch_it.current

    @property
    def epochs(self) -> int:
        """Total number of epochs."""
        return self.__epoch_it.max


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
        sense: ``"min"`` (default) or ``"max"``.
        space: Decoder of a combinatorial space; ``bounds`` are then its
            row limits.

    Attributes:
        epoch_it: The epoch iterator driving the run.
        buffer: The population buffer.
        tracker: The per-epoch history recorder.
    """

    def __init__(
        self,
        f: Target,
        bounds: Bounds,
        epochs: int,
        size: KernelSize,
        seed: int | None = None,
        debug: bool = False,
        sense: SenseType = "min",
        space: BaseDecoder | None = None,
    ):
        """Wire the objective, buffer, generator, tracker and epoch iterator."""
        self.__space = space
        self.__target = TargetFunction(f, bounds, sense=sense, space=space)
        self.__k_buff = KernelBuffer(size, bounds, self.__target, sense)
        self.__generator = DefaultGenerator(seed=seed)
        self.__tracker = Tracker(self.__k_buff)
        self.__epoch_it = EpochIteration(epochs, self.__tracker, self.__target, debug)
        self.__bounds = bounds
        self.__sense = sense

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
        )

    def result(self) -> tuple[float, NDArrayType]:
        """Return the best ``(fitness, solution)`` scored during the run.

        Falls back to the best row of the buffer when the run scored nothing.
        In a combinatorial space the solution is returned decoded.
        """
        found = self.__target.best

        if found is None:
            row = self.__k_buff.raw[self.__k_buff.idx.best]
            found = float(row[0]), self.__target.correct(row[1:].copy())

        if self.__space is None:
            return found

        return found[0], self.__space.decode(found[1])

    @property
    def epoch_it(self) -> EpochIteration:
        """The epoch iterator driving the run."""
        return self.__epoch_it

    @property
    def buffer(self) -> KernelBuffer:
        """The population buffer."""
        return self.__k_buff

    @property
    def tracker(self) -> Tracker:
        """The per-epoch history recorder."""
        return self.__tracker
