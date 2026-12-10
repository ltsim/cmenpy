"""What metrics and hooks see of a run: `State` and `Event`, both read-only."""

import dataclasses
import functools
import typing

from cmenpy.bounds import Bounds
from cmenpy.decoder import BaseDecoder
from cmenpy.hints import NDArrayType


class Front(typing.NamedTuple):
    """A Pareto front.

    Attributes:
        F: Objectives, ``(k, m)``.
        X: The stored rows, ``(k, ndim)``; not decoded.
    """

    F: NDArrayType
    X: NDArrayType


def _frozen(array: NDArrayType) -> NDArrayType:
    """Mark ``array``, a fresh copy, as read-only."""
    array.setflags(write=False)

    return array


def read_only(array: NDArrayType) -> NDArrayType:
    """A read-only view of an array the run still owns."""
    return _frozen(array.view())


def _front_copy(front: Front | None) -> Front | None:
    """Read-only copy of a front, or ``None``."""
    if front is None:
        return None

    return Front(_frozen(front.F.copy()), _frozen(front.X.copy()))


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class State:
    """The run at one epoch boundary, as a metric sees it.

    ``X``, ``F`` and ``archive`` are copied when first read, so read them
    during the call; the state of an earlier boundary is not kept up to date.

    Attributes:
        epoch: The epoch just finished, ``-1`` after initialization.
        nfe: Evaluations spent so far.
        best: Best fitness scored so far; NaN with several objectives.
        bounds: Limits of the rows.
        space: Decoder of a combinatorial space, or ``None``.
        sense: ``"min"`` or ``"max"``, or a tuple with one per objective.
    """

    epoch: int
    nfe: int
    best: float
    bounds: Bounds
    space: BaseDecoder | None
    sense: typing.Any
    _raw: NDArrayType
    _mask: NDArrayType
    _front: Front | None

    @functools.cached_property
    def X(self) -> NDArrayType:
        """Stored rows of the active individuals, ``(pop, ndim)``."""
        return _frozen(self._raw[self._mask, -self.bounds.ndim :])

    @functools.cached_property
    def F(self) -> NDArrayType:
        """Fitness of the active individuals, ``(pop,)`` or ``(pop, m)``."""
        fitness = self._raw[self._mask, : -self.bounds.ndim]

        return _frozen(fitness[:, 0] if isinstance(self.sense, str) else fitness)

    @functools.cached_property
    def archive(self) -> Front | None:
        """The Pareto archive, or ``None`` with one objective."""
        return _front_copy(self._front)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class Event:
    """What a hook receives.

    Attributes:
        epoch: Epoch of the evaluated block, ``-1`` during initialization.
        nfe: Evaluation count of the event.
        best: Best fitness up to ``nfe``; NaN with several objectives.
    """

    epoch: int
    nfe: int
    best: float
    # The archive arrays at the end of the block; it replaces, never edits, them.
    _front: Front | None

    @functools.cached_property
    def archive(self) -> Front | None:
        """The Pareto archive at the end of the block, ``None`` with one objective."""
        return _front_copy(self._front)
