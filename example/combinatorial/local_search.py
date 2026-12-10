"""Iterated local search for tours, one thread per tour.

The 2-opt and Or-opt local search is `cmenpy.decoder.tour.improve_tours`. This
file keeps the parts that are specific to the example: the starting tours, the
perturbation and the loop that runs them.
"""

import time

import numpy as np

import cmenpy as cm
from cmenpy.decoder.tour import improve_tours, neighbours


def nearest_neighbour(D, start):
    """Build a tour by always going to the closest city not yet visited."""
    left = np.ones(len(D), dtype=bool)
    tour = np.empty(len(D))
    city = start

    for i in range(len(D)):
        tour[i] = city
        left[city] = False
        city = int(np.argmin(np.where(left, D[city], np.inf)))

    return tour


def double_bridge(tours, rng, span=50):
    """Swap two neighbouring segments of each tour, to escape a local optimum."""
    n = tours.shape[1]
    width = max(2, min(span, n // 3))
    out = np.empty_like(tours)

    for i, tour in enumerate(tours):
        a, b = rng.integers(1, width, 2)
        row = np.roll(tour, rng.integers(n))
        row[1 : 1 + a + b] = np.concatenate([row[1 + a : 1 + a + b], row[1 : 1 + a]])
        out[i] = row

    return out


def solve_tsp(dist, *, seed=1, epochs=200, pop_size=16, seconds=None):
    """Iterated local search over ``pop_size`` independent tours.

    Args:
        dist: ``(n, n)`` distance matrix, symmetric or not.
        seed: Seed of the run.
        epochs: Maximum number of perturb-and-improve rounds.
        pop_size: Number of tours searched in parallel.
        seconds: Optional wall-clock budget.

    Returns:
        The best length and tour found.
    """
    D = np.asarray(dist, dtype=float)
    near = neighbours(D)
    symmetric = np.array_equal(D, D.T)
    deadline = None if seconds is None else time.perf_counter() + seconds

    @cm.vectorized_target
    def lengths(tours):
        return D[tours, np.roll(tours, -1, 1)].sum(1)

    # Function style, because only it can stop the run on a time budget.
    @cm.declare()
    def iterated_local_search(args, epoch, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        starts = ctx.rng.integers(0, len(D), pop.size)
        tours = np.array([nearest_neighbour(D, int(s)) for s in starts])
        pop.compute << improve_tours(tours, D, near, symmetric=symmetric)

        for _ in epoch:
            if deadline is not None and time.perf_counter() > deadline:
                break

            kicked = double_bridge(pop.X[:], ctx.rng)
            trial.compute << improve_tours(kicked, D, near, symmetric=symmetric)

            better = cm.is_best((trial.F, pop.F), ctx.sense)
            pop.assign[better] << trial.access[better]

    return iterated_local_search(seed=seed).solve(
        lengths,
        space=cm.permutations(len(D), mode="native"),
        epochs=epochs,
        pop_size=pop_size,
    )


if __name__ == "__main__":
    cities = np.random.default_rng(0).random((200, 2))
    dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)
    start = nearest_neighbour(dist, 0).astype(int)

    print(f"nearest neighbour    : {dist[start, np.roll(start, -1)].sum():.4f}")
    print(f"iterated local search: {solve_tsp(dist)[0]:.4f}")
