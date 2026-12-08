"""The spaces that adapt continuous optimizers, in ``example/combinatorial``."""

import pathlib
import sys

import numpy as np
import pytest

import cmenpy as cm

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/combinatorial"))

from reuse_spaces import CapacitySpace, ChooseSpace, TourSpace

RNG = np.random.default_rng(0)
CITIES = RNG.random((25, 2))
DIST = np.linalg.norm(CITIES[:, None] - CITIES[None], axis=2)
WEIGHTS = RNG.integers(1, 20, 15)
VALUES = WEIGHTS + RNG.integers(1, 10, 15)


@cm.template
class Drift:
    """A continuous optimizer that knows nothing but ``ctx.bounds``."""

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        low, up = ctx.bounds.low, ctx.bounds.up
        pop.compute << ctx.rng.uniform(low, up, (pop.size, ctx.bounds.ndim))

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        step = ctx.rng.normal(0, 0.5, (pop.size, ctx.bounds.ndim))
        pop.compute << np.clip(pop.X[:] + step, ctx.bounds.low, ctx.bounds.up)


SPACES = {
    "tour": TourSpace(DIST),
    "capacity": CapacitySpace(WEIGHTS, VALUES, 60),
    "choose": ChooseSpace(12, 4),
}


def valid(name, solution):
    if name == "tour":
        return sorted(solution) == list(range(25))
    if name == "capacity":
        return set(solution) <= {0, 1} and WEIGHTS @ solution <= 60
    return set(solution) <= {0, 1} and solution.sum() == 4


@pytest.mark.parametrize("name", SPACES)
def test_clipped_keys_give_valid_solutions_and_correct_is_idempotent(name):
    space = SPACES[name]
    # Half of the entries sit exactly on a bound, as after clipping.
    rows = np.clip(RNG.uniform(-1, 2, (20, space.n_vars)), 0, 1)

    once = space.correct(rows)

    assert np.array_equal(space.correct(once), once)
    assert np.all((once >= 0) & (once <= 1))
    assert all(valid(name, solution) for solution in space.decode(once))
    assert np.array_equal(space.correct(rows[0]), once[0])


@pytest.mark.parametrize("name", SPACES)
def test_an_unaware_optimizer_returns_a_valid_solution(name):
    _, solution = Drift(seed=1).solve(
        lambda x: float(np.arange(len(x)) @ x),
        space=SPACES[name],
        epochs=5,
        pop_size=6,
    )

    assert valid(name, solution)


def test_choose_space_breaks_ties_without_favouring_a_position():
    space = ChooseSpace(100, 10)

    chosen = np.flatnonzero(space.decode(np.ones(100)))

    assert not np.array_equal(chosen, np.arange(90, 100))
    assert not np.array_equal(chosen, np.arange(10))
