"""Per-dimension bounds: ``lows``, ``ups``, ``sample`` and ``clip``."""

import pathlib
import sys

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.target import TargetFunction

UNEQUAL = [(-1, 1), (0, 10), (-5, 5)]


def test_lows_and_ups_hold_every_dimension():
    bounds = cm.Bounds(UNEQUAL)

    np.testing.assert_array_equal(bounds.lows, [-1.0, 0.0, -5.0])
    np.testing.assert_array_equal(bounds.ups, [1.0, 10.0, 5.0])
    assert bounds.lows.dtype == np.float64
    assert bounds.ups.dtype == np.float64


def test_low_and_up_still_return_the_first_dimension():
    bounds = cm.Bounds(UNEQUAL)

    assert bounds.low == -1
    assert bounds.up == 1


@pytest.mark.parametrize("name", ["lows", "ups"])
def test_bound_arrays_are_read_only(name):
    arr = getattr(cm.Bounds(UNEQUAL), name)

    assert not arr.flags.writeable
    with pytest.raises(ValueError):
        arr[0] = 99.0


@pytest.mark.parametrize(
    ("size", "shape"),
    [(7, (7, 3)), ((2, 4), (2, 4, 3)), ((), (3,))],
)
def test_sample_shape_ends_with_ndim(size, shape):
    rng = np.random.default_rng(0)

    assert cm.Bounds(UNEQUAL).sample(rng, size).shape == shape


def test_sample_stays_inside_each_dimension_interval():
    bounds = cm.Bounds(UNEQUAL)
    points = bounds.sample(np.random.default_rng(1), 5000)

    assert np.all(points >= bounds.lows)
    assert np.all(points <= bounds.ups)
    # Every interval is actually used, not only the first one.
    np.testing.assert_allclose(points.min(axis=0), bounds.lows, atol=0.01)
    np.testing.assert_allclose(points.max(axis=0), bounds.ups, atol=0.01)


def test_clip_applies_each_dimension_interval_and_returns_a_copy():
    bounds = cm.Bounds(UNEQUAL)
    x = np.array([[5.0, 20.0, -9.0], [0.5, 3.0, 0.0]])
    before = x.copy()

    clipped = bounds.clip(x)

    np.testing.assert_array_equal(clipped, [[1.0, 10.0, -5.0], [0.5, 3.0, 0.0]])
    np.testing.assert_array_equal(x, before)
    assert clipped is not x


def test_clip_accepts_a_population_view():
    bounds = cm.Bounds(UNEQUAL)
    target = TargetFunction(lambda x: float(np.sum(x)), bounds)
    buff = cm.KernelBuffer(cm.KernelSize(1), bounds, target, "min")
    pop = cm.PopulationSwarm(buff)
    pop.compute << np.array([[9.0, 99.0, -99.0]])

    clipped = bounds.clip(pop.X[:1])

    np.testing.assert_array_equal(clipped, [[1.0, 10.0, -5.0]])


def test_box_sample_matches_the_old_rng_uniform_for_the_same_seed():
    bounds = cm.Bounds([(-2.0, 3.0)] * 4)

    new = bounds.sample(np.random.default_rng(7), 10)
    old = np.random.default_rng(7).uniform(-2.0, 3.0, (10, 4))

    assert np.array_equal(new, old)


def test_box_sample_matches_the_old_idiom_with_low_and_up():
    bounds = cm.Bounds([(-1, 1)] * 3)

    new = bounds.sample(np.random.default_rng(42), (5,))
    old = np.random.default_rng(42).uniform(bounds.low, bounds.up, (5, 3))

    assert np.array_equal(new, old)


def test_optimizer_clipping_respects_unequal_bounds():
    example = pathlib.Path(__file__).parents[1] / "example/optimizers/de"
    sys.path.insert(0, str(example))
    try:
        from de_algorithm import DifferentialEvolution
    finally:
        sys.path.remove(str(example))

    # Minimizing -sum(x) pushes every coordinate to its upper limit. With the
    # old first-dimension limits the optimum would be (1, 1, 1) instead.
    bounds = cm.Bounds(UNEQUAL)

    def neg_sum(x):
        return -np.sum(x, axis=-1)

    best_f, best_x = DifferentialEvolution(seed=5).solve(
        neg_sum, bounds, epochs=60, pop_size=20, pop_range=(20, 20)
    )

    np.testing.assert_allclose(best_x, bounds.ups)
    assert best_f == pytest.approx(-16.0)
