"""NSGA-II built with ``cm.template``, solving ZDT1.

One generation:

* binary tournament on ``(front rank, crowding distance)`` picks the parents,
* simulated binary crossover and polynomial mutation make the offspring,
* the offspring are scored in a snapshot buffer,
* parents and offspring together are ranked, and the best whole rows
  (objectives and solution) are written back with ``pop.assign``.

Nothing is scored twice: an epoch costs one evaluation per individual. The
population size is fixed, so run it without a wider ``pop_range``.
"""

import numpy as np

import cmenpy as cm
from cmenpy.multiobjective import crowding_distance, non_dominated_sort


def rank_and_crowd(F, sense):
    """Front rank of every row and its crowding distance within that front."""
    rank = non_dominated_sort(F, sense)
    crowd = np.empty(len(F))

    for front in np.unique(rank):
        members = rank == front
        crowd[members] = crowding_distance(F[members])

    return rank, crowd


@cm.template
class NSGA2:
    p_cross: cm.Argument[float, (0.0, 1.0), 0.9]
    eta_cross: cm.Argument[float, (0.0, 100.0), 15.0]
    eta_mutate: cm.Argument[float, (0.0, 100.0), 20.0]

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)

        parents = ~pop.access
        m = ctx.buff.m
        rank, crowd = rank_and_crowd(parents[:, :m], ctx.sense)

        chosen = self.tournament(rank, crowd, ctx.rng)
        children = self.crossover(parents[chosen, m:], ctx.rng)
        children = self.mutate(children[: pop.size], ctx.bounds, ctx.rng)
        trial.compute << ctx.bounds.clip(children)

        rows = np.vstack([parents, ~trial.access])
        rank, crowd = rank_and_crowd(rows[:, :m], ctx.sense)
        # Best front first, then the least crowded.
        pop.assign << rows[np.lexsort((-crowd, rank))[: pop.size]]

    def tournament(self, rank, crowd, rng):
        """One parent per individual, rounded up to whole pairs."""
        n = len(rank) + len(rank) % 2
        a, b = rng.integers(0, len(rank), (2, n))
        a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))

        return np.where(a_wins, a, b)

    def crossover(self, parents, rng):
        """Simulated binary crossover of consecutive pairs of parents."""
        first, second = parents[0::2], parents[1::2]
        u = rng.random(first.shape)
        power = 1.0 / (self.eta_cross + 1.0)
        beta = np.where(u <= 0.5, (2.0 * u) ** power, (0.5 / (1.0 - u)) ** power)

        # beta == 1 copies the parents: untouched pairs and half of the genes.
        crossed = (rng.random((len(first), 1)) < self.p_cross) & (
            rng.random(first.shape) < 0.5
        )
        beta = np.where(crossed, beta, 1.0)

        mean, half = 0.5 * (first + second), 0.5 * beta * (first - second)

        return np.vstack([mean + half, mean - half])

    def mutate(self, children, bounds, rng):
        """Polynomial mutation, on average one gene per child."""
        u = rng.random(children.shape)
        power = 1.0 / (self.eta_mutate + 1.0)
        delta = np.where(
            u < 0.5, (2.0 * u) ** power - 1.0, 1.0 - (2.0 * (1.0 - u)) ** power
        )
        mutated = rng.random(children.shape) < 1.0 / bounds.ndim

        return children + np.where(mutated, delta, 0.0) * (bounds.ups - bounds.lows)


@cm.vectorized_target
def zdt1(x):
    """ZDT1: two objectives to minimize; the front is ``f2 = 1 - sqrt(f1)``."""
    f1 = x[:, 0]
    g = 1.0 + 9.0 * x[:, 1:].mean(axis=1)

    return np.stack([f1, g * (1.0 - np.sqrt(f1 / g))], axis=1)


if __name__ == "__main__":
    model = NSGA2(seed=1)
    result = model.solve(
        zdt1, [(0.0, 1.0)] * 10, epochs=200, pop_size=100, sense=("min", "min")
    )
    f1, f2 = result.fitness.T
    print("Front size:", len(f1))
    print("f1 range:", f1.min(), f1.max())
    print("Median distance to the true front:", np.median(f2 - (1.0 - np.sqrt(f1))))
    print("Evaluations:", model.report.nfe)
