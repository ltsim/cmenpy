"""Capacitated vehicle routing with a giant tour and a greedy split.

A row orders the customers. ``GiantTour.decode`` cuts that order into routes:
a truck returns to the depot before a customer that would overflow it. The
objective is the length of the closed walk through the depot, so the padding
zeros cost nothing. A genetic algorithm (``TourMoves`` and ``Selection``) and
the random-keys Differential Evolution search the same space.
"""

import pathlib
import sys

import numpy as np
from moves import Selection, TourMoves

import cmenpy as cm


class GiantTour(cm.Permutations):
    """Customer orders ``1 .. n`` (depot ``0``) split into capacity-feasible routes."""

    def __init__(self, demand, capacity, mode="keys"):
        """Declare the customers' ``demand`` and the truck ``capacity``."""
        demand = np.asarray(demand, dtype=float)

        if demand.max() > capacity:
            raise ValueError("A customer's demand exceeds the vehicle capacity.")

        super().__init__(len(demand), mode)
        self.demand = np.concatenate([[0.0], demand])
        self.capacity = float(capacity)

    def decode(self, x):
        """Return ``(..., 2n)`` depot-delimited routes, padded with depot visits.

        The walk starts at the depot, so a closed walk is ``dist[s, roll(s)]``.
        """
        customers = super().decode(x) + 1
        shape = customers.shape[:-1]
        rows = customers.reshape(-1, self.n_vars)

        out = np.zeros((len(rows), 2 * self.n_vars), dtype=np.intp)
        idx = np.arange(len(rows))
        pos = np.ones(len(rows), dtype=np.intp)  # out[:, 0] is the start depot
        load = np.zeros(len(rows))

        for k in range(self.n_vars):
            c = rows[:, k]
            d = self.demand[c]
            over = load + d > self.capacity
            load = np.where(over, 0.0, load) + d
            pos += over  # leave a depot visit before an overflowing customer
            out[idx, pos] = c
            pos += 1

        return out.reshape(shape + (2 * self.n_vars,))

    def encode(self, solution):
        """Return the row whose decoding visits the customer order ``solution``."""
        return super().encode(np.asarray(solution) - 1)


rng = np.random.default_rng(0)
POINTS = rng.random((21, 2))  # depot first, then 20 customers
DIST = np.linalg.norm(POINTS[:, None] - POINTS[None], axis=2)
DEMAND = rng.integers(1, 10, 20)
CAPACITY = 25


@cm.vectorized_target
def route_length(routes):
    return DIST[routes, np.roll(routes, -1, 1)].sum(1)


def trips(routes):
    """The customers of each truck, in visiting order."""
    cuts = np.split(routes, np.flatnonzero(routes == 0))
    return [t[t != 0].tolist() for t in cuts if (t != 0).any()]


@cm.template
class RoutingGA(TourMoves, Selection):
    pm: cm.Argument[float, (0.0, 1.0), 0.2]

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        children = cm.PopulationSwarm(ctx.buff.snapshot)
        X, F = pop.X[:], pop.F[:]

        a = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        b = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        kids = self.order_crossover(a, b, ctx.rng)

        mutate = ctx.rng.random(len(kids)) < self.pm
        kids[mutate] = self.reverse_segment(kids[mutate], ctx.rng)

        children.compute << kids
        self.survive(pop, children, ctx.sense)


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "optimizers" / "de"))

    from de_algorithm import DifferentialEvolution

    runs = {
        "native (GA)": (RoutingGA(seed=1), GiantTour(DEMAND, CAPACITY, "native")),
        "keys (DE)": (DifferentialEvolution(seed=1), GiantTour(DEMAND, CAPACITY)),
    }

    for name, (model, space) in runs.items():
        length, routes = model.solve(route_length, space=space, epochs=300, pop_size=60)
        print(f"{name:12}: {length:.4f}  trucks={len(trips(routes))}  {trips(routes)}")
