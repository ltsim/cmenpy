"""Ready-made combinatorial spaces: tours, knapsacks and choices of k items.

Each class is a decoder (see `cmenpy.decoder`) and works in both modes. Pass it
as ``solve(space=...)``. ``correct`` repairs a row so that it decodes to a
valid solution, and it is idempotent.
"""

import operator
import typing

import numpy as np

from cmenpy.decoder import Binaries, ModeType, Permutations, _tie_order
from cmenpy.decoder.tour import _check_distances, improve_all, neighbours
from cmenpy.hints import NDArrayType


class Tours(Permutations):
    """Tours of the cities of a distance matrix, improved before they are scored.

    `correct` runs the 2-opt and Or-opt local search of
    `cmenpy.decoder.tour.improve_tours` until no move shortens the tour. The
    stored tour starts at city 0. Correcting a corrected row changes nothing.

    Args:
        dist: ``(n, n)`` distance matrix, symmetric or not.
        mode: ``"keys"`` (default) or ``"native"``.

    Attributes:
        dist: The distance matrix, as a float array.

    Raises:
        ValueError: If ``dist`` is not square or holds NaN, or ``mode`` is
            unknown.
    """

    name = "tours"

    def __init__(self, dist: typing.Any, mode: ModeType = "keys") -> None:
        """Declare the tours of the cities of ``dist``."""
        dist = np.asarray(dist, dtype=float)

        _check_distances(dist)

        super().__init__(len(dist), mode)

        self.dist = dist
        self.__near = neighbours(dist)
        self.__symmetric = int(np.array_equal(dist, dist.T))

    def correct(self, x: NDArrayType) -> NDArrayType:
        """Return ``x`` with every tour locally optimal, as keys or as tours."""
        keys = super().correct(x)

        if not keys.size:
            return keys

        tours = self.decode(np.atleast_2d(keys))

        # Repeat until nothing changes, so that correcting twice is the same
        # as correcting once.
        while True:
            # Decoded rows are permutations, so the checks of `improve_tours`
            # are not repeated here.
            better = improve_all(
                tours.astype(float), self.dist, self.__near, self.__symmetric
            ).astype(np.intp)
            if np.array_equal(better, tours):
                break
            tours = better

        tours = np.array([np.roll(t, -int(np.argmin(t))) for t in tours])

        return self.encode(tours).reshape(keys.shape)


class Knapsack(Binaries):
    """Items that fit in a knapsack.

    `correct` keeps the items with the best value per unit of weight for as long
    as they fit. An item heavier than the capacity is never taken. A dropped
    item becomes ``0.5`` in ``"keys"`` mode (not taken)
    and ``0.0`` in ``"native"`` mode.

    Args:
        weights: Weight of each item.
        values: Value of each item, the same length as ``weights``.
        capacity: Largest total weight allowed.
        mode: ``"keys"`` (default) or ``"native"``.

    Raises:
        ValueError: If ``weights`` and ``values`` are not vectors of the same
            length of finite numbers that are zero or more, ``capacity`` is
            NaN, or ``mode`` is unknown.
    """

    name = "knapsack"

    def __init__(
        self,
        weights: typing.Any,
        values: typing.Any,
        capacity: float,
        mode: ModeType = "keys",
    ) -> None:
        """Declare the subsets of the items that fit within ``capacity``."""
        weights = np.asarray(weights, dtype=float)
        values = np.asarray(values, dtype=float)

        if weights.ndim != 1 or weights.shape != values.shape:
            raise ValueError("weights and values must be vectors of one length.")

        numbers = np.concatenate([weights, values])

        if not np.all(np.isfinite(numbers) & (numbers >= 0)) or np.isnan(capacity):
            raise ValueError(
                "weights and values must be finite and >= 0, and capacity not NaN."
            )

        super().__init__(len(weights), mode)

        self.weights = weights
        self.values = values
        self.capacity = capacity
        # Weight per value; an item without value comes last.
        cost = np.divide(
            weights, values, out=np.full(len(weights), np.inf), where=values > 0
        )
        self.__order = np.argsort(cost, kind="stable")

    def correct(self, x: NDArrayType) -> NDArrayType:
        """Return ``x`` with the taken items fitting the capacity."""
        bits = super().correct(x)
        rows = np.atleast_2d(bits)
        drop = 0.0 if self.mode == "native" else 0.5

        # Items are considered best value per weight first.
        weights = self.weights[self.__order]
        taken = (rows > 0.5)[:, self.__order] & (weights <= self.capacity)
        taken &= np.cumsum(taken * weights, axis=1) <= self.capacity
        fits = np.zeros(rows.shape, dtype=bool)
        fits[:, self.__order] = taken

        return np.where(fits | (rows <= 0.5), rows, drop).reshape(bits.shape)

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the bit vector ``solution``.

        Raises:
            ValueError: If ``solution`` is not ``n`` bits, or its items do not
                fit the capacity.
        """
        row = super().encode(solution)

        # Exactly what `correct` leaves alone, rounding included.
        if not np.array_equal(self.decode(Knapsack.correct(self, row)), row):
            raise ValueError("The items do not fit the capacity.")

        return row


class Choose(Binaries):
    """Exactly ``k`` ones out of ``n`` bits.

    A row decodes to the positions of its ``k`` largest entries. Equal entries
    are ordered by the same fixed ranking as `cm.permutations`, so the choice
    does not favour a position.

    Args:
        n: Number of bits.
        k: Number of ones, from 1 to ``n``.
        mode: ``"keys"`` (default) or ``"native"``.

    Raises:
        ValueError: If ``k`` is not between 1 and ``n``, or ``mode`` is unknown.
    """

    name = "choose"

    def __init__(self, n: int, k: int, mode: ModeType = "keys") -> None:
        """Declare the bit vectors of ``n`` bits with ``k`` ones."""
        n, k = operator.index(n), operator.index(k)

        if not 1 <= k <= n:
            raise ValueError(f"k must be between 1 and n = {n}, got {k}.")

        super().__init__(n, mode)

        self.k = k
        self.__ties = _tie_order(n)

    def decode(self, x: NDArrayType) -> NDArrayType:
        """Return the bits with ones at the ``k`` largest entries of ``x``."""
        keys = np.asarray(x)
        order = np.lexsort((np.broadcast_to(self.__ties, keys.shape), keys), axis=-1)
        bits = np.zeros(keys.shape, dtype=np.intp)
        np.put_along_axis(bits, order[..., -self.k :], 1, axis=-1)

        return bits

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the bit vector ``solution``.

        Raises:
            ValueError: If ``solution`` is not ``n`` bits with exactly ``k`` ones.
        """
        bits = np.asarray(solution)

        if (
            bits.shape[-1] != self.n_vars
            or not np.all((bits == 0) | (bits == 1))
            or np.any(bits.sum(-1) != self.k)
        ):
            raise ValueError(f"Need {self.n_vars} bits with exactly {self.k} ones.")

        return bits.astype(float)

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        return self.decode(rng.random((size, self.n_vars))).astype(float)

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        return self.decode(rows).astype(float)


def tours(dist: typing.Any, mode: ModeType = "keys") -> Tours:
    """Declare the tours of the cities of ``dist``. See `Tours`.

    Examples:
        ::

            space = cm.tours(dist)
            best, tour = model.solve(length, space=space, epochs=200, pop_size=40)
    """
    return Tours(dist, mode)


def knapsack(
    weights: typing.Any,
    values: typing.Any,
    capacity: float,
    mode: ModeType = "keys",
) -> Knapsack:
    """Declare the subsets of items that fit within ``capacity``. See `Knapsack`."""
    return Knapsack(weights, values, capacity, mode)


def choose(n: int, k: int, mode: ModeType = "keys") -> Choose:
    """Declare the choices of ``k`` items out of ``n``. See `Choose`."""
    return Choose(n, k, mode)


__all__ = [
    "Choose",
    "Knapsack",
    "Tours",
    "choose",
    "knapsack",
    "tours",
]
