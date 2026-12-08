"""The vehicle routing and job shop examples of ``example/combinatorial``.

Each optimum is computed here by brute force over the same decoder. Every run
is checked twice: with the ``@cm.template`` genetic algorithm and with a
``@cm.declare`` random search.
"""

import itertools
import pathlib
import sys

import numpy as np
import pytest

import cmenpy as cm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/combinatorial"))

from cvrp import GiantTour, RoutingGA
from jobshop import JobShop, ShopGA

MACHINES = [[0, 1], [1, 0], [0, 1]]
TIMES = [[3, 2], [2, 4], [4, 1]]


@cm.declare()
def random_search(args, epoch, ctx):
    pop = cm.PopulationSwarm(ctx.buff)

    for _ in epoch:
        pop.compute << ctx.space.generate(ctx.rng, pop.size)


def cvrp_instance(n=6, seed=2):
    rng = np.random.default_rng(seed)
    points = rng.random((n + 1, 2))
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)

    return dist, rng.integers(1, 6, n), 8


def walk(dist, route):
    route = np.asarray(route, dtype=int)

    return dist[route, np.roll(route, -1)].sum()


def walk_block(dist, routes):
    return dist[routes, np.roll(routes, -1, 1)].sum(1)


def cvrp_optimum(space, dist):
    return min(
        walk(dist, space.decode(space.encode(order)))
        for order in itertools.permutations(range(1, space.n_vars + 1))
    )


def job_sequences():
    sequences = set(itertools.permutations([0, 0, 1, 1, 2, 2]))
    assert len(sequences) == 90

    return sorted(sequences)


# --- vehicle routing --------------------------------------------------------


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_every_route_visits_each_customer_once_within_capacity(mode):
    _, demand, capacity = cvrp_instance()
    space = GiantTour(demand, capacity, mode=mode)

    routes = space.decode(space.correct(space.generate(np.random.default_rng(3), 50)))
    full = np.concatenate([[0], demand])

    for row in routes:
        assert sorted(row[row != 0]) == list(range(1, len(demand) + 1))

        for trip in np.split(row, np.flatnonzero(row == 0)):
            assert full[trip].sum() <= capacity


def test_a_customer_above_capacity_is_rejected():
    with pytest.raises(ValueError):
        GiantTour([3, 9], 8)


@pytest.mark.parametrize(
    ("model", "mode"),
    [(RoutingGA, "native"), (random_search, "native"), (random_search, "keys")],
    ids=["template-native", "declare-native", "declare-keys"],
)
def test_cvrp_run_finds_the_brute_force_optimum(model, mode):
    dist, demand, capacity = cvrp_instance()
    space = GiantTour(demand, capacity, mode=mode)
    objective = cm.vectorized_target(lambda routes: walk_block(dist, routes))

    best, routes = model(seed=1).solve(objective, space=space, epochs=200, pop_size=60)

    assert best == pytest.approx(cvrp_optimum(space, dist))
    assert walk(dist, routes) == pytest.approx(best)


# --- job shop ---------------------------------------------------------------


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_every_schedule_respects_precedence_and_machines(mode):
    shop = JobShop(MACHINES, TIMES, mode)

    for seq in shop.decode(shop.generate(np.random.default_rng(4), 30)):
        start = shop.schedule(seq)
        end = start + shop.times

        assert np.all(start[:, 1:] >= end[:, :-1])

        for machine in range(2):
            spans = sorted(
                (start[j, k], end[j, k])
                for j, k in zip(*np.where(shop.machines == machine))
            )
            for (_, first_end), (second_start, _) in itertools.pairwise(spans):
                assert second_start >= first_end


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_encode_then_decode_round_trips(mode):
    shop = JobShop(MACHINES, TIMES, mode)

    for seq in job_sequences():
        assert np.array_equal(shop.decode(shop.encode(seq)), seq)


@pytest.mark.parametrize(
    ("model", "mode"),
    [(ShopGA, "native"), (random_search, "native"), (random_search, "keys")],
    ids=["template-native", "declare-native", "declare-keys"],
)
def test_job_shop_run_finds_the_brute_force_optimum(model, mode):
    shop = JobShop(MACHINES, TIMES, mode)
    optimum = min(shop.makespan(seq) for seq in job_sequences())
    objective = cm.vectorized_target(
        lambda seqs: np.array([shop.makespan(seq) for seq in seqs])
    )

    best, seq = model(seed=1).solve(objective, space=shop, epochs=100, pop_size=30)

    assert best == pytest.approx(optimum)
    assert shop.makespan(seq) == pytest.approx(best)
