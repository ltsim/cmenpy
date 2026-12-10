"""The tour local search of ``example/combinatorial``."""

import pathlib
import sys
from itertools import permutations

import numpy as np
import pytest

from cmenpy.decoder.tour import improve_tours

# solve_tsp is example code; the local search it runs is in the package.
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/combinatorial"))

from local_search import solve_tsp


def cities(n, seed=0, symmetric=True):
    rng = np.random.default_rng(seed)

    if symmetric:
        points = rng.random((n, 2))
        return np.linalg.norm(points[:, None] - points[None], axis=2)

    dist = rng.random((n, n))
    np.fill_diagonal(dist, 0.0)
    return dist


def length(dist, tour):
    tour = np.asarray(tour, dtype=int)
    return dist[tour, np.roll(tour, -1)].sum()


def optimum(dist):
    return min(length(dist, (0, *rest)) for rest in permutations(range(1, len(dist))))


def random_tours(n, size, seed=1):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n) for _ in range(size)], dtype=float)


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("n", [3, 4, 5, 30])
def test_improve_keeps_valid_tours_and_never_lengthens(n, symmetric):
    dist = cities(n, symmetric=symmetric)
    tours = random_tours(n, 6)

    better = improve_tours(tours, dist)

    for before, after in zip(tours, better):
        assert sorted(after) == list(range(n))
        assert length(dist, after) <= length(dist, before) + 1e-9


@pytest.mark.parametrize("symmetric", [True, False])
def test_solve_tsp_finds_the_optimum_of_a_small_instance(symmetric):
    dist = cities(8, symmetric=symmetric)

    best, tour = solve_tsp(dist, epochs=30, pop_size=8)

    assert sorted(tour) == list(range(8))
    assert best == pytest.approx(length(dist, tour))
    assert best == pytest.approx(optimum(dist))
