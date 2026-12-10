"""Combinatorial spaces: decoders and ``solve(space=...)``."""

import itertools
import typing

import numpy as np
import pytest

import cmenpy as cm

N = 8
ANGLES = 2 * np.pi * np.random.default_rng(0).permutation(N) / N
CITIES = np.c_[np.cos(ANGLES), np.sin(ANGLES)]
DIST = np.linalg.norm(CITIES[:, None] - CITIES[None], axis=2)
#: Points on a circle: following the angles is optimal.
OPTIMUM = 2 * N * np.sin(np.pi / N)

VALUES = np.array([10, 13, 7, 11, 4, 9, 6, 12])
WEIGHTS = np.array([5, 8, 3, 6, 2, 5, 4, 7])
CAPACITY = 18
BEST_VALUE = max(
    int(VALUES @ bits)
    for bits in map(np.array, itertools.product((0, 1), repeat=len(VALUES)))
    if WEIGHTS @ bits <= CAPACITY
)


def tour_length(tour: typing.Any) -> float:
    return float(DIST[tour, np.roll(tour, -1)].sum())


@cm.vectorized_target
def tour_lengths(tours: typing.Any) -> typing.Any:
    return DIST[tours, np.roll(tours, -1, 1)].sum(1)


class Knapsack(cm.Binaries):
    """Drops the worst value/weight items until the load fits."""

    def correct(self, x: typing.Any) -> typing.Any:
        bits = super().correct(x)
        rows = (np.atleast_2d(bits) > 0.5).astype(float)
        order = np.argsort(VALUES / WEIGHTS)

        for row in rows:
            for item in order:
                if row @ WEIGHTS <= CAPACITY:
                    break
                row[item] = 0.0

        return rows.reshape(bits.shape)


def search(ctx: typing.Any) -> None:
    """One step of a space-agnostic search: resample, keep what improves."""
    assert ctx.space is not None

    pop = cm.PopulationSwarm(ctx.buff)
    trial = cm.PopulationSwarm(ctx.buff.snapshot)
    trial.compute << ctx.space.generate(ctx.rng, pop.size)

    better = cm.is_best((trial.F, pop.F), ctx.sense)
    pop.assign[better] << trial.access[better]


@cm.declare()
def function_search(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
    pop = cm.PopulationSwarm(ctx.buff)
    pop.compute << ctx.space.generate(ctx.rng, pop.size)

    for _ in epoch:
        search(ctx)


@cm.template
class ClassSearch:
    def initialize(self, ctx: typing.Any) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e: int, ctx: typing.Any) -> None:
        search(ctx)


MODELS = [lambda: function_search(seed=1), lambda: ClassSearch(seed=1)]
SPACES = [
    cm.permutations(6),
    cm.permutations(6, mode="native"),
    cm.binaries(6),
    cm.binaries(6, mode="native"),
    cm.integers(-2, 3, 6),
    cm.integers([0, 0, 0, 5, 5, 5], 9, mode="native"),
]


@pytest.mark.parametrize("space", SPACES)
def test_encode_inverts_decode(space: cm.BaseDecoder) -> None:
    rows = space.generate(np.random.default_rng(3), 50)
    solutions = space.decode(space.correct(rows))

    assert rows.shape == (50, space.n_vars)
    assert np.array_equal(space.decode(space.encode(solutions)), solutions)


@pytest.mark.parametrize("space", SPACES)
def test_correct_is_valid_and_idempotent(space: cm.BaseDecoder) -> None:
    wild = np.random.default_rng(4).normal(0, 5, (50, space.n_vars))
    wild[0] = np.nan
    fixed = space.correct(wild)

    assert np.array_equal(space.correct(fixed), fixed, equal_nan=True)
    space.encode(space.decode(fixed))  # raises if outside the space

    if space.mode == "native":
        assert not np.isnan(fixed).any()


@pytest.mark.parametrize(
    "build",
    [
        lambda: cm.permutations(0),
        lambda: cm.binaries(3, mode="bits"),  # type: ignore[arg-type]
        lambda: cm.integers(2, 1),
        lambda: cm.integers(0.5, 3),
        lambda: cm.permutations(3).encode([0, 0, 1]),
        lambda: cm.binaries(3).encode([0, 1, 2]),
    ],
)
def test_invalid_declarations_raise(build: typing.Callable[[], typing.Any]) -> None:
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mode", ["keys", "native"])
@pytest.mark.parametrize("target", [tour_length, tour_lengths])
def test_solve_finds_the_circle_tour(
    model: typing.Any, mode: cm.decoder.ModeType, target: typing.Any
) -> None:
    space = cm.permutations(N, mode=mode)
    fitness, tour = model().solve(target, space=space, epochs=300, pop_size=60)

    assert sorted(tour) == list(range(N))
    assert fitness == pytest.approx(tour_length(tour))
    assert fitness == pytest.approx(OPTIMUM)


@pytest.mark.filterwarnings(
    "ignore:`debug=True`:DeprecationWarning",
    "ignore:`model.tracker`:DeprecationWarning",
)
@pytest.mark.parametrize("model", MODELS)
def test_repair_keeps_every_stored_row_feasible(model: typing.Any) -> None:
    seen = []

    def value(bits: typing.Any) -> float:
        seen.append(int(WEIGHTS @ bits))
        return float(VALUES @ bits)

    space = Knapsack(len(VALUES), mode="native")
    runner = model()
    fitness, bits = runner.solve(
        value, space=space, epochs=100, pop_size=30, sense="max", debug=True
    )

    assert fitness == BEST_VALUE
    assert WEIGHTS @ bits <= CAPACITY
    assert max(seen) <= CAPACITY
    assert len(seen) == 30 * 101  # one evaluation per individual

    stored = runner.tracker[-1].all[:, 1:]
    assert np.array_equal(space.correct(stored), stored)


def test_direct_target_calls_are_repaired_too() -> None:
    received = []

    @cm.declare()
    def probe(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        ctx.target(np.array([3.0, 3.0, -1.0]))

    def target(tour: typing.Any) -> float:
        received.append(tour.tolist())
        return 1.0

    space = cm.permutations(3, mode="native")
    _, tour = probe().solve(target, space=space, epochs=1, pop_size=2)

    assert received == [[1, 2, 0]]
    assert tour.tolist() == [1, 2, 0]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    "arguments",
    [
        {"bounds": [(0, 1)], "space": cm.binaries(1), "epochs": 1, "pop_size": 2},
        {"epochs": 1, "pop_size": 2},
        {"space": cm.binaries(1)},
        {"bounds": cm.binaries(1), "epochs": 1, "pop_size": 2},
    ],
)
def test_solve_rejects_bad_arguments(
    model: typing.Any, arguments: dict[str, typing.Any]
) -> None:
    with pytest.raises(TypeError):
        model().solve(tour_length, **arguments)
