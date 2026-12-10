"""Search-space bounds: one ``(low, up)`` pair per dimension."""

import functools
import typing

import numpy as np
import numpy.typing as npt

from cmenpy.casting import unwrap_array
from cmenpy.hints import ScalarType

InnerSequence = tuple[ScalarType, ...] | list[ScalarType]
SequenceStructure = list[InnerSequence[ScalarType]]


class Bounds:
    """Search-space bounds: one ``(low, up)`` pair per dimension.

    Args:
        bounds: A sequence of ``(low, up)`` pairs, one per dimension. The
            number of pairs defines `ndim`.

    Attributes:
        ndim: Number of dimensions (length of the bounds sequence).
        lows: Lower bound of every dimension, a read-only ``(ndim,)`` array.
        ups: Upper bound of every dimension, a read-only ``(ndim,)`` array.
        low: Lower bound of the first dimension only. Use `lows` when the
            dimensions have different intervals.
        up: Upper bound of the first dimension only. Use `ups` when the
            dimensions have different intervals.

    Examples:
        ::

            bounds = cm.Bounds([(-1, 1), (0, 10), (-5, 5)])
            bounds.ndim             # 3
            bounds.lows             # array([-1.,  0., -5.])
            bounds.ups              # array([ 1., 10.,  5.])
            pop.compute << bounds.sample(ctx.rng, pop.size)
            clipped = bounds.clip(candidates)
    """

    def __init__(self, bounds: SequenceStructure[ScalarType]):
        """Store the ``(low, up)`` pairs; the count defines `ndim`."""
        self.__bounds: SequenceStructure[typing.Any] = bounds

    @functools.cached_property
    def ndim(self) -> int:
        """Number of dimensions (length of the bounds sequence)."""
        return len(self.__bounds)

    @functools.cached_property
    def lows(self) -> npt.NDArray[np.float64]:
        """Lower bound of every dimension, as a read-only ``(ndim,)`` array."""
        return self.__column(0)

    @functools.cached_property
    def ups(self) -> npt.NDArray[np.float64]:
        """Upper bound of every dimension, as a read-only ``(ndim,)`` array."""
        return self.__column(1)

    @property
    def low(self) -> typing.Any:
        """Lower bound of the first dimension only."""
        return self.__bounds[0][0]

    @property
    def up(self) -> typing.Any:
        """Upper bound of the first dimension only."""
        return self.__bounds[0][1]

    def sample(
        self,
        rng: np.random.Generator,
        size: int | tuple[int, ...] = (),
    ) -> npt.NDArray[np.float64]:
        """Draw uniform points, each dimension within its own interval.

        Args:
            rng: The generator to draw from (``ctx.rng``).
            size: Leading shape of the draw. An int ``n`` gives ``n`` points;
                the result always ends with the `ndim` axis.

        Returns:
            An array of shape ``(*size, ndim)``.

        Examples:
            ::

                pop.compute << bounds.sample(ctx.rng, pop.size)
        """
        shape = (int(size),) if isinstance(size, (int, np.integer)) else tuple(size)

        return rng.uniform(self.lows, self.ups, (*shape, self.ndim))

    def clip(self, x: typing.Any) -> npt.NDArray[np.float64]:
        """Clip the last axis of ``x`` to each dimension's interval.

        Args:
            x: Points with ``ndim`` values on the last axis. Buffer views
                (``pop.X``) are accepted.

        Returns:
            A new array; ``x`` is not modified.
        """
        clipped: npt.NDArray[np.float64] = np.clip(unwrap_array(x), self.lows, self.ups)

        return clipped

    def __column(self, index: int) -> npt.NDArray[np.float64]:
        """Return one column of the ``(low, up)`` pairs as a read-only array."""
        column = np.array([pair[index] for pair in self.__bounds], dtype=np.float64)
        column.setflags(write=False)

        return column

    def __iter__(self) -> typing.Iterator[InnerSequence[typing.Any]]:
        """Iterate over the ``(low, up)`` pairs."""
        return iter(self.__bounds)

    def __len__(self) -> int:
        """Return the number of dimensions."""
        return len(self.__bounds)

    def __class_getitem__(cls, params: typing.Any) -> "Bounds":
        """Build `Bounds` from subscription, e.g. ``Bounds[((-1, 1),)]``."""
        return create_bounds(params)


def create_bounds(bounds: SequenceStructure[ScalarType] | Bounds) -> Bounds:
    """Coerce ``bounds`` into a `Bounds`, passing instances through.

    Args:
        bounds: Either an already-built `Bounds` or a sequence of
            ``(low, up)`` pairs.

    Returns:
        A `Bounds` instance wrapping the input.
    """
    if isinstance(bounds, Bounds):
        return bounds

    return Bounds(bounds)
