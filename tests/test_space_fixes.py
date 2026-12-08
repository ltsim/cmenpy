"""Regression tests for the fixes to spaces, tour search and kernel linking.

Cases that used to hang or crash the interpreter run in a subprocess with a
timeout, so that a regression fails the test instead of stopping CI.
"""

import pathlib
import subprocess
import sys
import textwrap
import typing
import warnings

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.compile import backend
from cmenpy.decoder.tour import improve_tours

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "example/combinatorial"))

from jobshop import JobShop

PRELUDE = """
import numpy as np
import cmenpy as cm
from cmenpy.decoder.tour import improve_tours

def rejects(*args, **kwargs):
    try:
        improve_tours(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("accepted")
"""


def run_isolated(body: str, timeout: float = 300) -> None:
    result = subprocess.run(
        [sys.executable, "-c", PRELUDE + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=timeout,
        check=False,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "tours",
    [
        "[[0, 1, 2, 3]]",
        "[[0, 1, 2, 3, 4, 5]]",
        "[[1, 2, 3, 4, 5]]",
        "[[0, 1, 1, 3, 4]]",
        "[[0, 1, 2, 3, -1]]",
        "[[0, 1, 2.5, 3, 4]]",
        "np.zeros((1, 1, 5))",
    ],
)
def test_bad_tours_are_rejected(tours: str) -> None:
    run_isolated(f"rejects({tours}, np.ones((5, 5)))", timeout=300)


def test_non_square_matrix_is_rejected() -> None:
    run_isolated("rejects([[0, 1, 2]], np.ones((3, 4)))", timeout=300)


def test_nan_distances_are_rejected() -> None:
    run_isolated(
        """
        d = np.ones((5, 5))
        d[1, 2] = d[2, 1] = np.nan
        rejects([[0, 1, 2, 3, 4]], d)
        """,
        timeout=300,
    )

    d = np.ones((5, 5))
    d[1, 2] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        cm.tours(d)


def test_search_ends_on_large_and_infinite_distances() -> None:
    run_isolated("""
        rng = np.random.default_rng(0)
        n = 30
        length = lambda d, t: d[t, np.roll(t, -1)].sum()

        def check(d, trials=3):
            space = cm.tours(d)
            for _ in range(trials):
                start = np.array([rng.permutation(n) for _ in range(4)])
                out = improve_tours(start, d).astype(int)
                for a, b in zip(start, out):
                    assert length(d, b) <= length(d, a) * (1 + 1e-9)
                space.correct(rng.random((4, n)))

        for _ in range(10):
            x = rng.integers(0, 50, n) * 1e8 / 3
            check(np.abs(x[:, None] - x[None]), 2)

        points = rng.random((n, 2))
        base = np.linalg.norm(points[:, None] - points[None], axis=2)
        check(base * 1e12)

        big = base.copy()
        mask = rng.random((n, n)) < 0.3
        big[mask | mask.T] = 1e15
        check(big)

        # Big-M entries must not blunt the moves between ordinary cities.
        angle = 2 * np.pi * np.arange(n) / n
        circle = np.c_[np.cos(angle), np.sin(angle)]
        ring = np.linalg.norm(circle[:, None] - circle[None], axis=2)
        best = length(ring, np.arange(n))
        ring[0, n // 2] = ring[n // 2, 0] = 1e15
        out = improve_tours(rng.permutation(n), ring).astype(int)[0]
        assert length(ring, out) < 1.5 * best

        # Infinite edges are forbidden ones; the search must still drop them.
        forbidden = base.copy()
        mask = rng.random((n, n)) < 0.4
        forbidden[mask | mask.T] = np.inf
        for i in range(n):
            j = (i + 1) % n
            forbidden[i, j] = forbidden[j, i] = base[i, j]
        check(forbidden)

        d = np.ones((6, 6)) * 100
        for i in range(6):
            d[i, (i + 1) % 6] = d[(i + 1) % 6, i] = 1
        d[0, 2] = d[2, 0] = np.inf
        out = improve_tours([0, 2, 1, 3, 4, 5], d).astype(int)[0]
        assert length(d, out) == 6
        """)


def test_symmetry_can_be_given() -> None:
    d = np.random.default_rng(0).random((8, 8))
    d += d.T
    start = np.arange(8)

    np.testing.assert_array_equal(
        improve_tours(start, d, symmetric=True), improve_tours(start, d)
    )


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_tours_corrects_an_empty_block(mode: str) -> None:
    d = np.random.default_rng(0).random((6, 6))

    assert cm.tours(d, mode).correct(np.empty((0, 6))).shape == (0, 6)


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_oversize_item_does_not_empty_the_knapsack(mode: str) -> None:
    space = cm.knapsack([100, 1, 1], [1000, 1, 1], 5, mode)

    assert space.decode(space.correct(np.ones(3))).tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    "weights, values, capacity",
    [
        ([1, -1], [1, 1], 5),
        ([1, np.nan], [1, 1], 5),
        ([1, np.inf], [1, 1], 5),
        ([1, 1], [-1, 1], 5),
        ([1, 1], [np.nan, 1], 5),
        ([1, 1], [np.inf, 1], 5),
        ([1, 1], [1, 1], np.nan),
    ],
)
def test_knapsack_rejects_bad_numbers(
    weights: list[float], values: list[float], capacity: float
) -> None:
    with pytest.raises(ValueError):
        cm.knapsack(weights, values, capacity)


def test_knapsack_zero_values_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        space = cm.knapsack([0, 1, 5], [0, 0, 10], 5)

    assert space.decode(space.correct(np.ones(3))).tolist() == [1, 0, 1]


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_knapsack_encode_rejects_an_overweight_solution(mode: str) -> None:
    space = cm.knapsack([10, 1, 4], [100, 1, 1], 5, mode)

    assert space.decode(space.encode([0, 1, 1])).tolist() == [0, 1, 1]

    for bits in ([1, 0, 0], [[0, 1, 1], [1, 1, 0]]):
        with pytest.raises(ValueError):
            space.encode(bits)


def build(source: str) -> dict[str, typing.Any]:
    """Run ``source`` as a module of its own, so kernel names shadow nothing."""
    namespace: dict[str, typing.Any] = {"cm": cm, "np": np, "__name__": "kernels"}
    exec(textwrap.dedent(source), namespace)  # noqa: S102

    return namespace


def test_attribute_names_are_not_kernel_references() -> None:
    kernels = build("""
        @cm.precompile(numba=False)
        def sum(x):
            raise AssertionError("np.sum is not this kernel")

        @cm.precompile
        def total(a):
            return np.sum(a)

        @cm.precompile
        def shape(a):
            return top(a)

        @cm.precompile
        def top(a):
            return a.shape[0]
        """)

    assert kernels["total"](np.ones(3)) == 3.0
    assert kernels["top"](np.ones(3)) == 3
    assert kernels["shape"](np.ones(3)) == 3


def test_kernel_used_only_in_nested_code_is_linked() -> None:
    kernels = build("""
        @cm.precompile(numba=True)
        def double(x):
            return 2 * x

        @cm.precompile(numba=False)
        def doubles(a):
            return list(double(v) for v in a)
        """)

    assert kernels["doubles"]([1, 2]) == [2, 4]
    assert kernels["double"]._cache == {}


@pytest.mark.parametrize("options", ["numba=False", "fastmath=False"])
def test_mutually_recursive_python_kernels_run(options: str) -> None:
    kernels = build(f"""
        @cm.precompile({options})
        def even(n):
            return True if n == 0 else odd(n - 1)

        @cm.precompile({options})
        def odd(n):
            return False if n == 0 else even(n - 1)
        """)

    assert kernels["even"].python()(4) is True
    assert kernels["odd"].python()(4) is False
    assert kernels["even"]._cache == kernels["odd"]._cache == {}


@pytest.mark.skipif(not backend.HAS_NUMBA, reason="needs the numba backend")
def test_compiled_mutual_recursion_still_raises() -> None:
    kernels = build("""
        @cm.precompile
        def even(n):
            return True if n == 0 else odd(n - 1)

        @cm.precompile
        def odd(n):
            return False if n == 0 else even(n - 1)
        """)
    kernels["even"].python()

    with pytest.raises(TypeError, match="recursive kernels are not supported"):
        kernels["even"](4)


def test_categories_encode_numpy_scalars() -> None:
    assert cm.categories(1, 2, 3).encode([np.int64(2)]).tolist() == [1.0]
    assert cm.categories(*np.array([1, 2, 3])).encode(np.array([2])).tolist() == [1.0]
    assert cm.categories(*np.array([1, 2, 3])).encode([3]).tolist() == [2.0]

    with pytest.raises(ValueError):
        cm.categories(1, 2).encode([True])


def test_categories_encode_tuple_choices() -> None:
    space = cm.categories((64, 64), (128,), n_vars=2)

    assert space.encode([(128,), (64, 64)]).tolist() == [1.0, 0.0]
    assert space.encode(((128,), (64, 64))).tolist() == [1.0, 0.0]

    block = [[(128,), (64, 64)], [(64, 64), (64, 64)]]
    assert space.encode(block).tolist() == [[1.0, 0.0], [0.0, 0.0]]
    assert space.encode(space.decode(space.encode(block))).tolist() == [[1, 0], [0, 0]]

    assert cm.categories((64, 64), (128, 128)).encode([(64, 64)]).tolist() == [0.0]

    for wrong in ((64, 64), [(1, 2), (128,)], [(128,)]):
        with pytest.raises(ValueError):
            space.encode(wrong)


@pytest.mark.parametrize("low, up", [(np.nan, 1), (0, np.nan), ([0, np.nan], 1)])
def test_floats_rejects_nan_limits(low: typing.Any, up: typing.Any) -> None:
    with pytest.raises(ValueError):
        cm.floats(low, up)


@pytest.mark.parametrize(
    "sequence", [[0, 0, 0, 0], [0, 0, 1], [0, 0, 1, -1], [0, 0, 1, 2], [0, 0, 1, 1.5]]
)
def test_job_shop_encode_rejects_wrong_counts(sequence: list[float]) -> None:
    shop = JobShop([[0, 1], [1, 0]], np.ones((2, 2)))

    with pytest.raises(ValueError):
        shop.encode(sequence)


@pytest.mark.parametrize("machines", [[[0, -1], [1, 0]], [[0, 2], [1, 0]], [[0, 1]]])
def test_job_shop_rejects_unknown_machines(machines: list[list[int]]) -> None:
    with pytest.raises(ValueError):
        JobShop(machines, np.ones((2, 2)))


@pytest.mark.parametrize(
    "near", [np.full((4, 2), 4), np.full((4, 2), -1), np.zeros((3, 2), dtype=int)]
)
def test_improve_tours_rejects_a_bad_neighbour_list(near: np.ndarray) -> None:
    dist = np.ones((4, 4)) - np.eye(4)

    with pytest.raises(ValueError, match="near"):
        improve_tours([[0, 1, 2, 3]], dist, near)
