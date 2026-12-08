"""Sense-aware fitness comparators (`is_best`, `is_worst`, `best_index`, ...)."""

import typing

import numpy as np
import numpy.typing as npt

from cmenpy.casting import unwrap_array
from cmenpy.hints.option import SenseType
from cmenpy.hints.primitives import AB


def _fitness(values: typing.Any) -> npt.NDArray[typing.Any]:
    """``values`` as an array, refusing a matrix of several objectives."""
    array: npt.NDArray[typing.Any] = np.asarray(unwrap_array(values))

    if array.ndim > 1:
        # An (n, 1) column is still one fitness per entry.
        if array.ndim == 2 and array.shape[1] == 1:
            return array.ravel()

        raise ValueError(
            "These comparators take one fitness per entry; for multiobjective "
            "fitness use cmenpy.multiobjective."
        )

    return array


def _check_sense(sense: object) -> None:
    """Refuse the per-objective ``sense`` of a multiobjective run."""
    if not isinstance(sense, str):
        raise ValueError(  # noqa: TRY004 - the same error as any other bad sense
            f"sense must be 'min' or 'max', not {sense!r}; for multiobjective "
            "fitness use cmenpy.multiobjective."
        )


def _compare(
    ab: AB[typing.Any, typing.Any], sense: SenseType, better: bool
) -> npt.NDArray[np.intp]:
    _check_sense(sense)
    a, b = _fitness(ab[0]), _fitness(ab[1])

    if (sense == "min") == better:
        mask = a < b
    else:
        mask = a > b

    return np.flatnonzero(mask)


def is_best(
    ab: AB[typing.Any, typing.Any], sense: SenseType = "min"
) -> npt.NDArray[np.intp]:
    """Indices where the first element of the pair beats the second.

    Args:
        ab: A ``(new, old)`` pair of fitness arrays (or scalars) to compare.
        sense: ``"min"`` (default) or ``"max"``; selects the direction of
            "better".

    Returns:
        Integer indices where ``new`` is better than ``old``.

    Raises:
        ValueError: If ``sense`` is not a string, or the fitness has several
            columns.
    """
    return _compare(ab, sense, better=True)


def is_worst(
    ab: AB[typing.Any, typing.Any], sense: SenseType = "min"
) -> npt.NDArray[np.intp]:
    """Indices where the first element of the pair is worse than the second.

    Args:
        ab: A ``(new, old)`` pair of fitness arrays (or scalars) to compare.
        sense: ``"min"`` (default) or ``"max"``; selects the direction of
            "worse".

    Returns:
        Integer indices where ``new`` is worse than ``old``.

    Raises:
        ValueError: If ``sense`` is not a string, or the fitness has several
            columns.
    """
    return _compare(ab, sense, better=False)


def best_index(values: npt.ArrayLike, sense: SenseType = "min") -> int:
    """Index of the best value in ``values``.

    Args:
        values: Fitness values to scan.
        sense: ``"min"`` (default) or ``"max"``.

    Returns:
        Index of the minimum (``"min"``) or maximum (``"max"``) value.

    Raises:
        ValueError: If ``sense`` is not a string, or ``values`` has several
            columns.
    """
    _check_sense(sense)
    _values = _fitness(values)

    return int(np.argmin(_values)) if sense == "min" else int(np.argmax(_values))


def worst_index(values: npt.ArrayLike, sense: SenseType = "min") -> int:
    """Index of the worst value in ``values``.

    Args:
        values: Fitness values to scan.
        sense: ``"min"`` (default) or ``"max"``.

    Returns:
        Index of the maximum (``"min"``) or minimum (``"max"``) value.

    Raises:
        ValueError: If ``sense`` is not a string, or ``values`` has several
            columns.
    """
    _check_sense(sense)
    _values = _fitness(values)

    return int(np.argmax(_values)) if sense == "min" else int(np.argmin(_values))


__all__ = ["best_index", "is_best", "is_worst", "worst_index"]
