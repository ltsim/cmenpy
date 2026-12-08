"""The tour, capacity and choose-k spaces and the local search in the package (#56).

These run with and without numba.
"""

import importlib
import os
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np
import pytest

import cmenpy as cm

REPO_ROOT = Path(__file__).resolve().parents[1]

N_CITIES = 25
WEIGHTS = np.random.default_rng(1).integers(1, 20, 15)
VALUES = WEIGHTS + np.random.default_rng(2).integers(1, 10, 15)
CAPACITY = 60

MODES = pytest.mark.parametrize("mode", ["keys", "native"])
SYMMETRY = pytest.mark.parametrize("symmetric", [True, False], ids=["sym", "asym"])
SPACES = pytest.mark.parametrize("name", ["tours", "knapsack", "choose"])


def distances(n: int, symmetric: bool = True) -> typing.Any:
    rng = np.random.default_rng(0)

    if symmetric:
        points = rng.random((n, 2))
        return np.linalg.norm(points[:, None] - points[None], axis=2)

    dist = rng.random((n, n))
    np.fill_diagonal(dist, 0.0)
    return dist


def circle(n: int) -> typing.Any:
    """Distances of ``n`` cities on the unit circle, numbered out of order."""
    angle = 2 * np.pi * np.random.default_rng(0).permutation(n) / n
    points = np.c_[np.cos(angle), np.sin(angle)]

    return np.linalg.norm(points[:, None] - points[None], axis=2)


def length(dist: typing.Any, tours: typing.Any) -> typing.Any:
    tours = np.asarray(tours).astype(int)

    return dist[tours, np.roll(tours, -1, -1)].sum(-1)


def random_tours(n: int, size: int) -> typing.Any:
    identity = np.tile(np.arange(n), (size, 1))

    return np.random.default_rng(3).permuted(identity, axis=1)


def tour_module() -> typing.Any:
    return importlib.import_module("cmenpy.decoder.tour")


def make(name: str, mode: str = "keys") -> typing.Any:
    if name == "tours":
        return cm.tours(distances(N_CITIES), mode=mode)

    if name == "knapsack":
        return cm.knapsack(WEIGHTS, VALUES, CAPACITY, mode=mode)

    return cm.choose(12, 4, mode=mode)


def assert_valid(name: str, solutions: typing.Any) -> None:
    solutions = np.atleast_2d(solutions)

    assert np.issubdtype(solutions.dtype, np.integer)

    if name == "tours":
        assert np.all(np.sort(solutions, axis=1) == np.arange(N_CITIES))
        return

    assert np.all((solutions == 0) | (solutions == 1))

    if name == "knapsack":
        assert np.all(solutions @ WEIGHTS <= CAPACITY)
    else:
        assert np.all(solutions.sum(1) == 4)


def wild_rows(space: typing.Any) -> typing.Any:
    """Rows beyond the bounds, then clipped, so that many entries are tied."""
    top = 1.0 if space.mode == "keys" else float(space.bounds.up)
    rows = np.random.default_rng(4).uniform(-1, top + 1, (10, space.n_vars))

    return np.clip(rows, 0, top)


# --- public names -----------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["Tours", "tours", "Knapsack", "knapsack", "Choose", "choose"]
)
def test_the_name_is_public(name: str) -> None:
    assert name in cm.__all__
    assert hasattr(cm, name)
    importlib.import_module("cmenpy.decoder.problems")


@pytest.mark.parametrize(
    ("factory", "cls", "args", "n_vars"),
    [
        ("tours", "Tours", (distances(7),), 7),
        ("knapsack", "Knapsack", (WEIGHTS, VALUES, CAPACITY), 15),
        ("choose", "Choose", (12, 4), 12),
    ],
)
def test_factory_and_class_declare_the_same_space(
    factory: str, cls: str, args: tuple[typing.Any, ...], n_vars: int
) -> None:
    kind = getattr(cm, cls)

    for space, mode in (
        (getattr(cm, factory)(*args), "keys"),
        (kind(*args), "keys"),
        (getattr(cm, factory)(*args, mode="native"), "native"),
        (kind(*args, "native"), "native"),
    ):
        assert isinstance(space, kind)
        assert isinstance(space, cm.BaseDecoder)
        assert (space.mode, space.n_vars) == (mode, n_vars)

    with pytest.raises(ValueError):
        kind(*args, mode="bits")


# --- repair, shared by the three spaces ---------------------------------------


@MODES
@SPACES
def test_correct_is_idempotent_and_decodes_to_valid_solutions(
    name: str, mode: str
) -> None:
    space = make(name, mode)
    rows = wild_rows(space)
    before = rows.copy()

    once = space.correct(rows)

    assert np.array_equal(rows, before)
    assert once.shape == rows.shape
    assert once.dtype == np.float64
    assert np.array_equal(space.correct(once), once)
    assert np.array_equal(space.correct(rows[0]), once[0])
    assert np.all((once >= 0) & (once <= space.bounds.up))
    assert_valid(name, space.decode(once))
    assert_valid(name, space.decode(once[0]))


@MODES
@SPACES
def test_generated_rows_are_valid_once_corrected(name: str, mode: str) -> None:
    space = make(name, mode)

    rows = space.generate(np.random.default_rng(5), 8)

    assert rows.shape == (8, space.n_vars)
    assert_valid(name, space.decode(space.correct(rows)))


@pytest.mark.parametrize("name", ["knapsack", "choose"])
def test_native_bit_rows_are_the_solution(name: str) -> None:
    space = make(name, "native")

    rows = space.correct(wild_rows(space))

    assert np.all((rows == 0) | (rows == 1))
    assert np.array_equal(space.decode(rows), rows.astype(int))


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


@cm.declare()
def drift(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
    pop = cm.PopulationSwarm(ctx.buff)
    pop.compute << ctx.space.generate(ctx.rng, pop.size)

    for _ in epoch:
        pop.compute << pop.X[:] + ctx.rng.normal(0, 0.5, (pop.size, ctx.bounds.ndim))


@pytest.mark.parametrize("model", [Drift, drift], ids=["template", "declare"])
@MODES
@SPACES
def test_a_run_returns_a_valid_solution(
    name: str, mode: str, model: typing.Any
) -> None:
    space = make(name, mode)
    weight = np.arange(space.n_vars)

    best, solution = model(seed=1).solve(
        lambda x: float(weight @ x), space=space, epochs=3, pop_size=6
    )

    assert_valid(name, solution)
    assert best == float(weight @ solution)


# --- tours ------------------------------------------------------------------


@SYMMETRY
@MODES
def test_tours_correct_never_lengthens_a_tour(mode: str, symmetric: bool) -> None:
    dist = distances(N_CITIES, symmetric)
    space = cm.tours(dist, mode=mode)
    tours = random_tours(N_CITIES, 6)

    rows = space.correct(space.encode(tours))
    better = space.decode(rows)

    assert_valid("tours", better)
    assert np.all(length(dist, better) <= length(dist, tours) + 1e-9)
    assert length(dist, better).sum() < length(dist, tours).sum()
    assert np.array_equal(space.correct(rows), rows)


@MODES
def test_tours_encode_then_decode_returns_the_tour(mode: str) -> None:
    space = cm.tours(distances(N_CITIES), mode=mode)
    tours = random_tours(N_CITIES, 4)

    assert np.array_equal(space.decode(space.encode(tours)), tours)
    assert np.array_equal(space.decode(space.encode(tours[0])), tours[0])

    with pytest.raises(ValueError):
        space.encode(np.zeros(N_CITIES, dtype=int))


@MODES
def test_tours_correct_solves_cities_on_a_circle(mode: str) -> None:
    dist = circle(30)
    space = cm.tours(dist, mode=mode)

    tours = space.decode(space.correct(space.encode(random_tours(30, 4))))

    assert length(dist, tours) == pytest.approx(60 * np.sin(np.pi / 30))


# --- the local search -------------------------------------------------------


def test_neighbours_lists_the_nearest_other_cities() -> None:
    dist = distances(30)
    order = np.argsort(dist, axis=1)[:, 1:]  # column 0 is the city itself
    neighbours = tour_module().neighbours

    near = neighbours(dist)

    assert near.dtype == np.int64
    assert np.array_equal(near, order[:, :10])
    assert np.array_equal(neighbours(dist, k=3), order[:, :3])
    assert neighbours(distances(5)).shape == (5, 4)  # only 4 other cities


@SYMMETRY
@pytest.mark.parametrize("n", [3, 5, 30])
def test_improve_tours_keeps_valid_tours_and_never_lengthens(
    n: int, symmetric: bool
) -> None:
    dist = distances(n, symmetric)
    tours = random_tours(n, 6).astype(float)
    before = tours.copy()
    tour = tour_module()

    better = tour.improve_tours(tours, dist)

    assert np.array_equal(tours, before)
    assert better.shape == (6, n)
    assert better.dtype == np.float64
    assert np.all(np.sort(better, axis=1) == np.arange(n))
    assert np.all(length(dist, better) <= length(dist, tours) + 1e-9)
    assert np.array_equal(
        better, tour.improve_tours(tours, dist, near=tour.neighbours(dist))
    )
    assert np.array_equal(better, tour.improve_tours(tours.astype(int), dist))


def test_improve_tours_searches_only_the_given_neighbours() -> None:
    dist = distances(30)
    tours = random_tours(30, 6)
    tour = tour_module()

    narrow = tour.improve_tours(tours, dist, near=tour.neighbours(dist, k=1))

    assert np.all(np.sort(narrow, axis=1) == np.arange(30))
    assert not np.array_equal(narrow, tour.improve_tours(tours, dist))


def test_improve_tours_solves_cities_on_a_circle() -> None:
    dist = circle(30)

    better = tour_module().improve_tours(random_tours(30, 4), dist)

    assert length(dist, better) == pytest.approx(60 * np.sin(np.pi / 30))


# --- knapsack ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "row", "expected"),
    [
        # Value per weight: item 2 first, then item 0, then item 1.
        ("keys", [0.9, 0.8, 0.7], [0.9, 0.5, 0.7]),
        ("native", [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]),
        ("keys", [0.9, 0.1, 0.7], [0.9, 0.1, 0.7]),
        ("native", [1.0, 0.0, 1.0], [1.0, 0.0, 1.0]),
    ],
    ids=["keys-drop", "native-drop", "keys-fits", "native-fits"],
)
def test_knapsack_drops_the_least_valuable_per_weight(
    mode: str, row: list[float], expected: list[float]
) -> None:
    space = cm.knapsack([5, 4, 3], [10, 4, 9], 8, mode=mode)

    assert np.array_equal(space.correct(np.array(row)), expected)


def test_a_native_knapsack_run_stores_only_bits() -> None:
    @cm.declare()
    def probe(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << np.full((pop.size, ctx.bounds.ndim), 0.9)

        stored = ctx.buff.raw[:, 1:]
        assert np.all((stored == 0) | (stored == 1))
        assert np.all(stored @ WEIGHTS <= CAPACITY)

    probe(seed=1).solve(
        lambda bits: float(VALUES @ bits),
        space=make("knapsack", "native"),
        epochs=1,
        pop_size=4,
        sense="max",
    )


# --- choose -----------------------------------------------------------------


def test_choose_takes_the_largest_keys() -> None:
    space = cm.choose(6, 2)

    bits = space.decode(np.array([0.1, 0.9, 0.2, 0.8, 0.0, 0.3]))

    assert np.array_equal(bits, [0, 1, 0, 1, 0, 0])


@pytest.mark.parametrize(("n", "k"), [(20, 5), (100, 10)])
def test_choose_breaks_ties_like_permutations(n: int, k: int) -> None:
    """Equal keys follow one end of the tie order of ``cm.permutations(n)``."""
    chosen = set(np.flatnonzero(cm.choose(n, k).decode(np.ones(n))))
    order = cm.permutations(n).decode(np.ones(n))

    assert chosen in (set(order[:k]), set(order[-k:]))


@MODES
def test_choose_encode_accepts_exactly_k_ones(mode: str) -> None:
    space = cm.choose(6, 2, mode=mode)
    bits = np.array([0, 1, 0, 0, 1, 0])

    assert np.array_equal(space.decode(space.encode(bits)), bits)
    assert np.array_equal(space.correct(space.encode(bits)), bits)

    for wrong in ([0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]):
        with pytest.raises(ValueError):
            space.encode(np.array(wrong))


# --- optional numba ---------------------------------------------------------

_BLOCKER = """
import sys


class _BlockNumba:
    def find_spec(self, name, path=None, target=None):
        if name == "numba" or name.startswith("numba."):
            raise ImportError("numba is blocked for testing")

        return None


sys.meta_path.insert(0, _BlockNumba())
"""


def run_python(script: str, **env: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, **env},
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_importing_the_local_search_does_not_import_numba() -> None:
    run_python(
        "import sys, cmenpy, cmenpy.decoder.tour\n"
        "assert 'numba' not in sys.modules\n"
    )


def test_the_python_fallback_solves_cities_on_a_circle(tmp_path: Path) -> None:
    (tmp_path / "sitecustomize.py").write_text(_BLOCKER, encoding="utf-8")

    run_python(
        "import numpy as np, cmenpy as cm\n"
        "from cmenpy.decoder.tour import improve_tours\n"
        "assert not cm.HAS_NUMBA\n"
        "angle = 2 * np.pi * np.random.default_rng(0).permutation(30) / 30\n"
        "p = np.c_[np.cos(angle), np.sin(angle)]\n"
        "D = np.linalg.norm(p[:, None] - p[None], axis=2)\n"
        "rng = np.random.default_rng(3)\n"
        "tours = np.array([rng.permutation(30) for _ in range(4)])\n"
        "out = improve_tours(tours, D).astype(int)\n"
        "assert np.all(np.sort(out, axis=1) == np.arange(30))\n"
        "total = D[out, np.roll(out, -1, 1)].sum(1)\n"
        "assert np.allclose(total, 60 * np.sin(np.pi / 30)), total\n",
        PYTHONPATH=str(tmp_path),
    )
