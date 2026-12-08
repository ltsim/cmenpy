"""Spaces that let a continuous optimizer, left unchanged, work on discrete problems.

Each one keeps continuous rows in ``[0, 1]`` (``mode="keys"``), so an optimizer
that only knows ``ctx.bounds`` needs no edit: the problem knowledge lives here
and is passed as ``solve(space=...)``.

Permutations and integer vectors need nothing special: use ``cm.permutations``
and ``cm.integers``.
"""

import numpy as np
from local_search import improve_all, neighbours

import cmenpy as cm


class TourSpace(cm.Permutations):
    """Tours that a local search improves before they are scored.

    The improved tour is written back as keys, starting at city 0.
    """

    def __init__(self, dist):
        super().__init__(len(dist))
        self.dist = np.asarray(dist, dtype=float)
        self.near = neighbours(self.dist)
        self.sym = int(np.array_equal(self.dist, self.dist.T))

    def correct(self, x):
        keys = super().correct(x)
        tours = self.decode(np.atleast_2d(keys))

        # Repeat until nothing changes, so that correcting twice is the same
        # as correcting once.
        while True:
            rows = tours.astype(float)
            better = improve_all(rows, self.dist, self.near, self.sym).astype(int)
            if np.array_equal(better, tours):
                break
            tours = better

        tours = np.array([np.roll(t, -int(np.argmin(t))) for t in tours])

        return self.encode(tours).reshape(keys.shape)


class CapacitySpace(cm.Binaries):
    """Items that fit in a knapsack: the least valuable per weight are dropped."""

    def __init__(self, weights, values, capacity):
        super().__init__(len(weights))
        self.weights = np.asarray(weights)
        self.capacity = capacity
        self.order = np.argsort(self.weights / np.asarray(values), kind="stable")

    def correct(self, x):
        keys = super().correct(x)
        rows = np.atleast_2d(keys)

        taken = (rows > 0.5)[:, self.order]
        taken &= np.cumsum(taken * self.weights[self.order], axis=1) <= self.capacity
        fits = np.zeros(rows.shape, dtype=bool)
        fits[:, self.order] = taken

        return np.where(fits | (rows <= 0.5), rows, 0.5).reshape(keys.shape)


class ChooseSpace(cm.Binaries):
    """Exactly ``k`` ones: the positions of the ``k`` largest keys."""

    def __init__(self, n, k):
        super().__init__(n)
        self.k = k
        # Optimizers that clip to the bounds create many equal keys. A fixed
        # random order breaks those ties, not the position of the item.
        self.ties = np.random.default_rng(0).permutation(n)

    def decode(self, x):
        x = np.asarray(x)
        order = np.lexsort((np.broadcast_to(self.ties, x.shape), x), axis=-1)
        bits = np.zeros(x.shape, dtype=np.intp)
        np.put_along_axis(bits, order[..., -self.k :], 1, axis=-1)

        return bits

    def encode(self, solution):
        bits = super().encode(solution)

        if np.any(bits.sum(-1) != self.k):
            raise ValueError(f"Need exactly {self.k} ones.")

        return bits
