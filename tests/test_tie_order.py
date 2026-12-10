"""Issue #52: equal keys must not be ordered by item number."""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import cmenpy as cm

SIZES = [6, 20, 100]


@pytest.mark.parametrize("n", SIZES)
def test_equal_keys_do_not_follow_item_numbers(n: int) -> None:
    order = cm.permutations(n).decode(np.ones(n))

    assert sorted(order) == list(range(n))
    assert not np.array_equal(order, np.arange(n))
    assert not np.array_equal(order, np.arange(n)[::-1])


def test_equal_keys_do_not_keep_neighbouring_items_together() -> None:
    """A rotation of the item order would be the same tour."""
    order = cm.permutations(100).decode(np.ones(100))
    steps = np.abs(order - np.roll(order, -1))

    assert np.sum((steps == 1) | (steps == 99)) < 25


@pytest.mark.parametrize("bound", [0.0, 1.0])
def test_keys_clipped_to_a_bound_do_not_follow_item_numbers(bound: float) -> None:
    x = np.clip(np.random.default_rng(0).uniform(-1, 2, 100), 0, 1)
    order = cm.permutations(100).decode(x)
    tied = order[x[order] == bound]

    assert np.all(np.diff(x[order]) >= 0)  # the keys still decide first
    assert np.any(np.diff(tied) < 0)
    assert np.any(np.diff(tied) > 0)


def test_the_tie_order_depends_only_on_the_size() -> None:
    first = cm.permutations(50).decode(np.ones(50))
    np.random.seed(123)  # global state must not matter
    again = cm.permutations(50).decode(np.zeros(50))

    assert np.array_equal(first, again)


def test_the_tie_order_is_the_same_in_another_process() -> None:
    code = (
        "import numpy as np, cmenpy as cm;"
        "print(cm.permutations(50).decode(np.ones(50)).tolist())"
    )
    root = pathlib.Path(__file__).parents[1]
    here = str(cm.permutations(50).decode(np.ones(50)).tolist())

    for hash_seed in ("1", "2"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )

        assert out.stdout.strip() == here


def test_a_block_is_decoded_like_its_rows() -> None:
    space = cm.permutations(30)
    block = np.random.default_rng(1).integers(0, 3, (8, 30)) / 2.0
    orders = space.decode(block)

    assert orders.shape == block.shape
    assert np.issubdtype(orders.dtype, np.integer)

    for row, order in zip(block, orders):
        assert np.array_equal(order, space.decode(row))

    # Identical rows give identical solutions.
    same = space.decode(np.ones((3, 30)))
    assert np.array_equal(same, np.tile(space.decode(np.ones(30)), (3, 1)))


def test_encode_then_decode_returns_the_permutation() -> None:
    space = cm.permutations(40)
    orders = np.random.default_rng(2).permuted(np.tile(np.arange(40), (5, 1)), axis=1)

    assert np.array_equal(space.decode(space.encode(orders)), orders)
    assert np.array_equal(space.decode(space.encode(orders[0])), orders[0])


@pytest.mark.parametrize("n", [1, *SIZES])
def test_untied_keys_decode_as_a_plain_argsort(n: int) -> None:
    block = np.random.default_rng(3).uniform(-5, 5, (10, n))
    space = cm.permutations(n)

    assert np.array_equal(space.decode(block), np.argsort(block, axis=-1))
    assert np.array_equal(space.decode(block[0]), np.argsort(block[0]))
