"""The shortcuts on the scoring path agree with the straightforward definitions."""

import math

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.kernel.buffer import KernelBuffer
from cmenpy.kernel.index import BufferIndex
from cmenpy.kernel.mask import KernelMask
from cmenpy.kernel.size import KernelSize
from cmenpy.target import TargetFunction

BOUNDS = cm.Bounds([(-100, 100)] * 3)
# Few distinct values, so random draws are full of ties and NaN.
VALUES = [np.nan, np.nan, -np.inf, -1.0, -0.0, 0.0, 1.0, np.inf]


@pytest.mark.parametrize("sense", ["min", "max"])
def test_best_row_matches_the_full_sort(sense):
    rng = np.random.default_rng(0)

    for _ in range(2000):
        n = int(rng.integers(1, 9))
        buffer = np.zeros((n, 4))
        buffer[:, 0] = rng.choice(VALUES, n)
        mask = KernelMask(KernelSize(n))
        mask[:] = rng.random(n) < rng.choice([0.0, 0.6, 1.0])

        fitness = buffer[:, 0]
        key = -fitness if sense == "max" else fitness
        unscored = ~(mask[:] & ~np.isnan(fitness))

        expected = np.lexsort((key, unscored))[0]

        assert BufferIndex(buffer, mask, sense).best == expected


@pytest.mark.parametrize("sense", ["min", "max"])
def test_best_so_far_matches_a_row_by_row_scan(sense):
    rng = np.random.default_rng(1)
    # The objective reads each score from the row itself.
    objective = cm.vectorized_target(lambda x: x[:, 0])

    for _ in range(500):
        target = TargetFunction(objective, BOUNDS, sense=sense)
        held = None

        for _ in range(4):
            n = int(rng.integers(0, 6))
            rows = rng.random((n, 3))
            # No infinities: `nanargmin` cannot tell them from the NaN it skips.
            rows[:, 0] = scores = rng.choice([np.nan, np.nan, -1.0, 0.0, 1.0], n)
            target.evaluate_matrix(rows)

            for row, score in zip(rows, scores):
                if math.isnan(score):
                    continue

                if held is None or (
                    score < held[0] if sense == "min" else score > held[0]
                ):
                    held = score, row

            if held is None:
                assert target.best is None
            else:
                assert target.best[0] == held[0]
                np.testing.assert_array_equal(target.best[1], held[1])


@pytest.mark.parametrize(
    "selector",
    [None, "mask", np.array([0, 2, 3]), [3, 0, 2], slice(1, 4)],
    ids=["active", "roster", "indices", "list", "slice"],
)
def test_block_write_updates_exactly_the_selected_rows(selector):
    target = TargetFunction(cm.vectorized_target(lambda x: np.sum(x, axis=1)), BOUNDS)
    buff = KernelBuffer(KernelSize(4, max_size=5), BOUNDS, target, "min")
    buff.mask[1] = False
    idx = buff.mask if isinstance(selector, str) else selector
    rows = np.arange(5)[buff.mask[:] if idx is None or idx is buff.mask else idx]
    x = np.arange(len(rows) * 3, dtype=float).reshape(-1, 3)

    buff.apply(x, idx)

    expected = np.full((5, 4), np.nan)
    expected[rows, 0] = x.sum(axis=1)
    expected[rows, 1:] = x
    np.testing.assert_array_equal(buff.raw, expected)
    assert target.nfe == len(rows)


def test_empty_roster_scores_nothing():
    target = TargetFunction(cm.vectorized_target(lambda x: 1 / 0), BOUNDS)
    buff = KernelBuffer(KernelSize(3), BOUNDS, target, "min")
    buff.mask[:] = False

    buff.apply(np.zeros(3))

    assert target.nfe == 0
    assert np.isnan(buff.raw).all()


def test_block_write_is_untouched_when_the_objective_raises():
    def objective(x):
        if x.any():
            raise RuntimeError("boom")
        return np.zeros(len(x))

    target = TargetFunction(cm.vectorized_target(objective), BOUNDS)
    buff = KernelBuffer(KernelSize(3), BOUNDS, target, "min")
    buff.apply(np.zeros(3))
    before = buff.raw.copy()

    with pytest.raises(RuntimeError):
        buff.apply(np.ones(3))

    np.testing.assert_array_equal(buff.raw, before)
