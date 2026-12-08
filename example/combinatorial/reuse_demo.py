"""PSO and GWO from ``example/optimizers``, unchanged, on discrete problems.

Only ``solve(space=...)`` and PSO's own parameters differ from a continuous
run. Needs Numba and the ``benchmarks`` extra, which those two files import.
"""

import pathlib
import sys

import numpy as np
from reuse_spaces import CapacitySpace, ChooseSpace, TourSpace

import cmenpy as cm

OPTIMIZERS = pathlib.Path(__file__).resolve().parents[1] / "optimizers"
sys.path[:0] = [str(OPTIMIZERS / "pso"), str(OPTIMIZERS / "gwo")]

from gwo_algorithm_vectorized import GreyWolfOptimizer
from pso_algorithm import ParticleSwarmOptimization

# Tuned for discrete problems: trust each particle's own best more than the
# swarm's best. Tours are the exception, see the documentation.
DISCRETE = {"w": 0.72, "c1": 2.5, "c2": 0.5}


def problems(seed=0):
    """Name, objective, space, sense and budget of one instance of each kind."""
    rng = np.random.default_rng(seed)

    cities = rng.random((100, 2))
    dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)

    @cm.vectorized_target
    def tour_length(tours):
        return dist[tours, np.roll(tours, -1, 1)].sum(1)

    times = rng.integers(1, 100, (20, 5))

    def makespan(order):
        done = np.zeros(times.shape[1])
        for job in order:
            finish = 0
            for machine, duration in enumerate(times[job]):
                finish = max(finish, done[machine]) + duration
                done[machine] = finish
        return done[-1]

    weights = rng.integers(1, 100, 100)
    values = weights + rng.integers(1, 30, 100)
    capacity = int(weights.sum() // 2)

    sites, customers = rng.random((100, 2)), rng.random((300, 2))
    reach = np.linalg.norm(customers[:, None] - sites[None], axis=2)

    goal = rng.integers(0, 11, 30)

    return [
        ("tour", tour_length, TourSpace(dist), "min", 50, 20),
        ("flow shop", makespan, cm.permutations(20), "min", 300, 40),
        (
            "knapsack",
            lambda bits: values @ bits,
            CapacitySpace(weights, values, capacity),
            "max",
            300,
            40,
        ),
        (
            "choose 8 of 100",
            lambda bits: reach[:, bits == 1].min(1).sum(),
            ChooseSpace(100, 8),
            "min",
            300,
            40,
        ),
        (
            "integers",
            lambda x: np.abs(x - goal).sum(),
            cm.integers(0, 10, 30),
            "min",
            300,
            40,
        ),
    ]


if __name__ == "__main__":
    print(f"{'problem':16}{'PSO default':>13}{'PSO tuned':>13}{'GWO':>13}")

    for name, objective, space, sense, epochs, pop_size in problems():
        # Build each model right before its run: calling a model rebinds it.
        builders = (
            lambda: ParticleSwarmOptimization(seed=1, w=0.72, c1=1.49, c2=1.49),
            lambda: ParticleSwarmOptimization(seed=1, **DISCRETE),
            lambda: GreyWolfOptimizer(seed=1),
        )
        results = [
            build().solve(
                objective,
                space=space,
                epochs=epochs,
                pop_size=pop_size,
                sense=sense,
            )[0]
            for build in builders
        ]
        print(f"{name:16}" + "".join(f"{value:13.2f}" for value in results))
