"""Compute Metaheuristic Engine for Python (cmenpy)."""

__version__ = "2026b2"

import typing

from cmenpy import history, multiobjective
from cmenpy.bounds import Bounds
from cmenpy.casting import cast
from cmenpy.compile import (
    Array,
    Contract,
    Scalar,
    jit,
    precompile,
    prepare,
    reduce,
    vectorize,
)
from cmenpy.compile import backend as _backend
from cmenpy.context import RunResult
from cmenpy.decoder import (
    BaseDecoder,
    Binaries,
    Booleans,
    Categories,
    Floats,
    Integers,
    Permutations,
    binaries,
    booleans,
    categories,
    floats,
    integers,
    permutations,
    strings,
)
from cmenpy.decoder.problems import Choose, Knapsack, Tours, choose, knapsack, tours
from cmenpy.decoder.space import Space
from cmenpy.epoch import EpochIteration
from cmenpy.fields import Record
from cmenpy.functools import best_index, is_best, is_worst, worst_index
from cmenpy.history import (
    CSV,
    HDF5,
    DiversityMetrics,
    Storage,
    Tracker,
    metric,
    metrics,
    on_improve,
    on_nfe,
    on_target,
)
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.mixin import module
from cmenpy.model import declare, template
from cmenpy.model.optimizer import FunctionOptimizerModel, TemplateOptimizerModel
from cmenpy.model.optimizer.variables import Argument, Constant, Variable
from cmenpy.population.swarm import PopulationSwarm
from cmenpy.target import VectorizedTarget, vectorized_target
from cmenpy.terminator import (
    BaseTerminator,
    EpochRecord,
    EpochStagnation,
    MaxEpoch,
    MaxEvaluation,
    MaxPatience,
    MaxTime,
    RunReport,
    SpreadFitness,
    TargetFitness,
    Terminator,
    UserInterrupt,
)

__all__ = [
    "CSV",
    "HAS_NUMBA",
    "HDF5",
    "Argument",
    "Array",
    "BaseDecoder",
    "BaseTerminator",
    "Binaries",
    "Booleans",
    "Bounds",
    "Categories",
    "Choose",
    "Constant",
    "Contract",
    "DiversityMetrics",
    "EpochIteration",
    "EpochRecord",
    "EpochStagnation",
    "Floats",
    "FunctionOptimizerModel",
    "Integers",
    "KernelBuffer",
    "KernelSize",
    "Knapsack",
    "MaxEpoch",
    "MaxEvaluation",
    "MaxPatience",
    "MaxTime",
    "Permutations",
    "PopulationSwarm",
    "Record",
    "RunReport",
    "RunResult",
    "Scalar",
    "Space",
    "SpreadFitness",
    "Storage",
    "TargetFitness",
    "TemplateOptimizerModel",
    "Terminator",
    "Tours",
    "Tracker",
    "UserInterrupt",
    "Variable",
    "VectorizedTarget",
    "best_index",
    "binaries",
    "booleans",
    "cast",
    "categories",
    "choose",
    "declare",
    "floats",
    "history",
    "integers",
    "is_best",
    "is_worst",
    "jit",
    "knapsack",
    "metric",
    "metrics",
    "module",
    "multiobjective",
    "on_improve",
    "on_nfe",
    "on_target",
    "permutations",
    "prange",
    "precompile",
    "prepare",
    "reduce",
    "strings",
    "template",
    "tours",
    "vectorize",
    "vectorized_target",
    "worst_index",
]


def __getattr__(name: str) -> typing.Any:
    """Expose ``prange``/``HAS_NUMBA`` lazily from the optional-numba backend.

    ``from cmenpy import prange`` binds numba's ``prange`` when numba is
    installed and the builtin ``range`` otherwise, so kernels written with it
    work in both modes.
    """
    try:
        return _backend.lazy(name)
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
