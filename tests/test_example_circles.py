"""The greedy circle approximation example of ``example/images``."""

import itertools
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/images"))

import circle_approximation as circ

SIZE, CIRCLES, EPOCHS = 32, 3, 10


@pytest.fixture(scope="module")
def target():
    return circ.make_image(SIZE, seed=0)


@pytest.fixture(scope="module")
def fitted(target):
    return circ.fit_circles(target, n_circles=CIRCLES, seed=1, epochs=EPOCHS)


def test_make_image(target):
    assert target.shape == (SIZE, SIZE, 3)
    assert np.issubdtype(target.dtype, np.floating)
    assert target.min() >= 0.0 and target.max() <= 1.0
    assert np.array_equal(target, circ.make_image(SIZE, seed=0))
    assert circ.make_image().shape == (64, 64, 3)


def test_rmse():
    a = np.zeros((4, 4, 3))

    assert circ.rmse(a, a) == 0.0
    assert circ.rmse(a, a + 0.5) == pytest.approx(0.5)
    assert circ.rmse(a, a + 0.5) == circ.rmse(a + 0.5, a)


def test_history_is_non_increasing_and_improves(target, fitted):
    canvas, history = fitted

    assert 1 <= len(history) <= CIRCLES + 1
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(history))

    baseline = circ.rmse(np.broadcast_to(target.mean((0, 1)), target.shape), target)
    assert history[0] == pytest.approx(baseline, abs=1e-9)
    assert history[-1] < 0.9 * history[0]
    assert history[-1] == pytest.approx(circ.rmse(canvas, target), abs=1e-9)


def test_canvas_stays_in_range(target, fitted):
    canvas, _ = fitted

    assert canvas.shape == target.shape
    assert canvas.min() >= 0.0 and canvas.max() <= 1.0


def test_fit_circles_is_deterministic(target, fitted):
    canvas, history = fitted
    canvas2, history2 = circ.fit_circles(
        target, n_circles=CIRCLES, seed=1, epochs=EPOCHS
    )

    assert np.array_equal(canvas, canvas2)
    assert history == history2


def test_main_runs_without_a_figure():
    results = circ.main(out=None)

    assert results is not None
