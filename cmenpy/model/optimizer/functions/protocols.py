"""Function-model protocols (`AlgorithmFunction`, `CallableFunction`)."""

import typing

from cmenpy.bounds import Bounds, SequenceStructure
from cmenpy.context import Context
from cmenpy.decoder import BaseDecoder
from cmenpy.epoch import EpochIteration
from cmenpy.hints import NDArrayType, ScalarType
from cmenpy.hints.option import SenseType
from cmenpy.history import HistorySpec
from cmenpy.model.optimizer.functions import FunctionParamsArguments
from cmenpy.monitor import RunCallback
from cmenpy.target import Target
from cmenpy.terminator import BaseTerminator


class AlgorithmFunction(typing.Protocol):
    """Signature of a ``@cm.declare`` function: ``(args, epoch, ctx) -> None``."""

    __name__: str

    def __call__(
        self,
        args: FunctionParamsArguments,
        epoch: EpochIteration,
        ctx: Context,
    ) -> None:
        """Run the algorithm body for the bound arguments and context."""


class CallableFunction(typing.Protocol):
    """Signature of a bound ``solve``-style callable over a run."""

    def __call__(
        self,
        f: Target,
        bounds: Bounds | SequenceStructure[ScalarType] | None = None,
        epochs: int | None = None,
        pop_size: int | None = None,
        pop_range: tuple[int, int] | None = None,
        sense: SenseType = "min",
        space: BaseDecoder | None = None,
        *,
        terminator: BaseTerminator | None = None,
        callback: RunCallback | None = None,
        history: HistorySpec = False,
    ) -> tuple[float, NDArrayType]:
        """Run the optimization and return the best ``(fitness, solution)``."""
