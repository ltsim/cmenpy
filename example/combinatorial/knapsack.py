"""0/1 knapsack with a genetic algorithm and a repairing space.

``Knapsack.correct`` drops the least valuable items per unit of weight until
the load fits, so every row that is scored or stored is feasible. The greedy
solution and the exact optimum (dynamic programming) are printed to compare.
"""

import numpy as np
from moves import BitMoves, Selection

import cmenpy as cm

_rng = np.random.default_rng(0)
WEIGHTS = _rng.integers(10, 100, 60)
VALUES = WEIGHTS + _rng.integers(1, 30, 60)
CAPACITY = int(WEIGHTS.sum()) // 3


class Knapsack(cm.Binaries):
    """Bit vectors whose total weight fits the capacity."""

    def correct(self, x):
        bits = super().correct(x)
        rows = np.atleast_2d(bits)
        order = np.argsort(-VALUES / WEIGHTS)  # best ratio first

        # Keep items, best ratio first, for as long as they fit.
        ranked = rows[:, order]
        fits = np.cumsum(ranked * WEIGHTS[order], axis=1) <= CAPACITY
        rows[:, order] = ranked * fits

        return rows.reshape(bits.shape)


@cm.vectorized_target
def total_value(bits):
    return bits @ VALUES


def greedy():
    load, value = 0, 0

    for item in np.argsort(-VALUES / WEIGHTS):
        if load + WEIGHTS[item] <= CAPACITY:
            load, value = load + WEIGHTS[item], value + VALUES[item]

    return int(value)


def optimum():
    best = np.zeros(CAPACITY + 1, dtype=int)

    for weight, value in zip(WEIGHTS, VALUES):
        best[weight:] = np.maximum(best[weight:], best[:-weight] + value)

    return int(best[-1])


@cm.template
class BinaryGA(BitMoves, Selection):
    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        children = cm.PopulationSwarm(ctx.buff.snapshot)
        X, F = pop.X[:], pop.F[:]

        a = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        b = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        kids = self.uniform_crossover(a, b, ctx.rng)

        children.compute << self.flip(kids, 2 / X.shape[1], ctx.rng)
        self.survive(pop, children, ctx.sense)


if __name__ == "__main__":
    space = Knapsack(len(WEIGHTS), mode="native")
    value, bits = BinaryGA(seed=1).solve(
        total_value, space=space, epochs=400, pop_size=80, sense="max"
    )

    print(f"greedy : {greedy()}")
    print(f"GA     : {int(value)}  (load {WEIGHTS @ bits}/{CAPACITY})")
    print(f"optimum: {optimum()}")
