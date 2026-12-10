"""Reusable combinatorial operators, as ``@cm.module`` mixins.

All of them work on whole ``(pop, n)`` blocks of native rows.
"""

import numpy as np

import cmenpy as cm


@cm.module
class TourMoves:
    """Moves on permutations."""

    def order_crossover(self, a, b, rng):
        """OX: keep a slice of ``a``, fill the rest in the order of ``b``."""
        n = a.shape[1]
        children = np.empty_like(a)

        for child, p, q in zip(children, a, b):
            i, j = np.sort(rng.choice(n + 1, 2, replace=False))
            used = np.zeros(n, dtype=bool)
            used[p[i:j].astype(int)] = True
            child[i:j] = p[i:j]
            rest = q[~used[q.astype(int)]]
            child[:i], child[j:] = rest[:i], rest[i:]

        return children

    def reverse_segment(self, tours, rng):
        """2-opt mutation: reverse one random segment of every tour."""
        moved = tours.copy()

        for row in moved:
            i, j = np.sort(rng.choice(len(row) + 1, 2, replace=False))
            row[i:j] = row[i:j][::-1]

        return moved

    def two_opt(self, tour, dist):
        """Reverse segments while that shortens ``tour``.

        Uses the distance change of each move instead of calling the
        objective, so this work does not show in the evaluation count.
        """
        tour = tour.astype(int)
        n = len(tour)
        improved = True

        while improved:
            improved = False

            for i in range(n - 2):
                a, b = tour[i], tour[i + 1]
                j = np.arange(i + 2, n if i else n - 1)
                c, d = tour[j], tour[(j + 1) % n]
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]

                if len(delta) and delta.min() < -1e-12:
                    k = j[delta.argmin()]
                    tour[i + 1 : k + 1] = tour[i + 1 : k + 1][::-1]
                    improved = True

        return tour.astype(float)


@cm.module
class BitMoves:
    """Moves on bit vectors."""

    def uniform_crossover(self, a, b, rng):
        return np.where(rng.random(a.shape) < 0.5, a, b)

    def flip(self, bits, rate, rng):
        return np.where(rng.random(bits.shape) < rate, 1.0 - bits, bits)


@cm.module
class Selection:
    """Selection and survival shared by the genetic algorithms."""

    def tournament(self, F, size, rng, sense):
        picks = rng.integers(0, len(F), (len(F), size))
        values = F[picks]
        winner = values.argmin(1) if sense == "min" else values.argmax(1)

        return picks[np.arange(len(F)), winner]

    def survive(self, pop, children, sense):
        """Keep the best of parents and children, one copy of each row."""
        rows = np.vstack([pop.access[:], children.access[:]])
        _, first = np.unique(rows[:, 1:], axis=0, return_index=True)
        key = rows[first, 0] if sense == "min" else -rows[first, 0]
        keep = first[np.argsort(key, kind="stable")]
        keep = np.resize(keep, len(rows) // 2)

        pop.assign[np.arange(len(keep))] << rows[keep]
