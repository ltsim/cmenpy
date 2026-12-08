"""Travelling salesman, two ways, on the same cities.

* ``keys``   -> the continuous Differential Evolution example, unchanged,
  searching random keys.
* ``native`` -> a genetic algorithm on the tours themselves (OX crossover,
  2-opt), built from the ``TourMoves`` module.

The nearest-neighbour tour is printed as a baseline.
"""

import pathlib
import sys

import numpy as np
from moves import Selection, TourMoves

import cmenpy as cm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "optimizers" / "de"))

from de_algorithm import DifferentialEvolution

CITIES = np.random.default_rng(0).random((30, 2))
DIST = np.linalg.norm(CITIES[:, None] - CITIES[None], axis=2)


@cm.vectorized_target
def tour_length(tours):
    return DIST[tours, np.roll(tours, -1, 1)].sum(1)


def nearest_neighbour(start=0):
    tour, left = [start], set(range(len(CITIES))) - {start}

    while left:
        tour.append(min(left, key=lambda city: DIST[tour[-1], city]))
        left.remove(tour[-1])

    return np.array(tour)


@cm.template
class MemeticGA(TourMoves, Selection):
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

        # Polish one child per generation with local search.
        kids[0] = self.two_opt(kids[0], DIST)

        children.compute << kids
        self.survive(pop, children, ctx.sense)


if __name__ == "__main__":
    start = nearest_neighbour()
    print(f"nearest neighbour : {DIST[start, np.roll(start, -1)].sum():.4f}")

    runs = {
        "keys (DE)": (DifferentialEvolution(seed=1), "keys", 1500),
        "native (GA+2-opt)": (MemeticGA(seed=1), "native", 200),
    }

    for name, (model, mode, epochs) in runs.items():
        space = cm.permutations(len(CITIES), mode=mode)
        length, tour = model.solve(tour_length, space=space, epochs=epochs, pop_size=60)
        print(f"{name:18}: {length:.4f}  tour={tour.tolist()}")
