"""The multilevel Otsu thresholding example of ``example/images``.

The dynamic programming optimum is checked against brute force on a tiny
histogram, then the metaheuristic searches are checked against that optimum.
"""

import itertools
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/images"))

import otsu_thresholding as otsu


def random_hist(levels, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.random(levels) + 0.05
    return p / p.sum()


def reference_ratio(p, thresholds):
    """Within-class variance over total variance, written out class by class."""
    p = np.asarray(p, dtype=float)
    values = np.arange(len(p))
    mean = (values * p).sum()
    total = ((values - mean) ** 2 * p).sum()
    edges = [-1, *sorted(thresholds), len(p) - 1]
    within = 0.0

    for lo, hi in itertools.pairwise(edges):
        w = p[lo + 1 : hi + 1]
        v = values[lo + 1 : hi + 1]

        if w.sum() > 0:
            mu = (v * w).sum() / w.sum()
            within += ((v - mu) ** 2 * w).sum()

    return within / total


@pytest.fixture(scope="module")
def image64():
    return otsu.make_image(64, seed=0)


@pytest.fixture(scope="module")
def p64(image64):
    return otsu.histogram(image64)


def test_make_image_shape_dtype_and_seed():
    image = otsu.make_image(32, seed=3)

    assert image.shape == (32, 32)
    assert image.dtype == np.uint8
    assert np.array_equal(image, otsu.make_image(32, seed=3))
    assert not np.array_equal(image, otsu.make_image(32, seed=4))
    assert otsu.make_image().shape == (128, 128)


def test_histogram_is_a_distribution(image64):
    p = otsu.histogram(image64)

    assert p.shape == (256,)
    assert (p >= 0).all()
    assert p.sum() == pytest.approx(1.0, abs=1e-12)


def test_within_class_ratio_matches_reference(p64):
    for thresholds in [(), (100,), (60, 140), (50, 120, 200)]:
        assert otsu.within_class_ratio(p64, thresholds) == pytest.approx(
            reference_ratio(p64, thresholds), abs=1e-12
        )


def test_within_class_ratio_invariants(p64):
    assert otsu.within_class_ratio(p64, ()) == pytest.approx(1.0, abs=1e-12)

    a = otsu.within_class_ratio(p64, (200, 50, 120))
    b = otsu.within_class_ratio(p64, (50, 120, 200))
    assert a == pytest.approx(b, abs=1e-12)
    assert 0.0 <= a <= 1.0

    rng = np.random.default_rng(0)
    for _ in range(20):
        t = rng.integers(0, 255, 3)
        assert 0.0 <= otsu.within_class_ratio(p64, t) <= 1.0 + 1e-12


def test_more_thresholds_never_hurt(p64):
    one = otsu.within_class_ratio(p64, (120,))
    two = otsu.within_class_ratio(p64, (120, 200))

    assert two <= one + 1e-12


@pytest.mark.parametrize("k", [1, 2, 3])
def test_exact_thresholds_match_brute_force(k):
    levels = 9
    p = random_hist(levels, seed=k)
    best = min(
        itertools.combinations(range(levels - 1), k),
        key=lambda t: reference_ratio(p, t),
    )

    thresholds, ratio = otsu.exact_thresholds(p, k)

    assert tuple(thresholds) == tuple(sorted(thresholds))
    assert len(thresholds) == k
    assert ratio == pytest.approx(reference_ratio(p, best), abs=1e-12)
    assert ratio == pytest.approx(reference_ratio(p, thresholds), abs=1e-12)
    assert ratio == pytest.approx(otsu.within_class_ratio(p, thresholds), abs=1e-12)


def test_exact_front_is_decreasing_and_consistent():
    p = random_hist(10, seed=5)
    front = otsu.exact_front(p, 3)

    assert [k for k, _, _ in front] == [0, 1, 2, 3]
    assert front[0][1] == pytest.approx(1.0, abs=1e-12)

    for (_, r0, _), (_, r1, _) in itertools.pairwise(front):
        assert r1 < r0

    for k, ratio, thresholds in front:
        assert len(thresholds) == k
        assert (
            ratio == pytest.approx(otsu.exact_thresholds(p, k)[1], abs=1e-12)
            if k
            else True
        )


def test_search_thresholds_finds_the_exact_optimum(image64, p64):
    exact, exact_ratio = otsu.exact_thresholds(p64, 2)

    thresholds, ratio, _ = otsu.search_thresholds(image64, 2, seed=1)

    assert tuple(thresholds) == tuple(sorted(thresholds))
    assert tuple(int(t) for t in thresholds) == tuple(exact)
    assert ratio == pytest.approx(exact_ratio, abs=1e-9)
    assert ratio == pytest.approx(otsu.within_class_ratio(p64, thresholds), abs=1e-9)


def test_search_thresholds_is_deterministic():
    image = otsu.make_image(32, seed=1)
    a = otsu.search_thresholds(image, 2, seed=7, epochs=10, pop_size=12)
    b = otsu.search_thresholds(image, 2, seed=7, epochs=10, pop_size=12)

    assert tuple(a[0]) == tuple(b[0])
    assert a[1] == b[1]


def test_search_thresholds_counts_evaluations_and_traces():
    image = otsu.make_image(32, seed=1)
    epochs, pop_size = 10, 12

    _, ratio, tracker = otsu.search_thresholds(
        image, 2, seed=1, epochs=epochs, pop_size=pop_size
    )

    assert tracker.data["nfe"][-1] == pop_size * (epochs + 1)
    assert len(tracker.trace) > 0
    assert tracker.trace["best"][-1] == pytest.approx(ratio, abs=1e-12)


def test_search_front_matches_the_exact_front(image64, p64):
    kmax = 3
    exact = otsu.exact_front(p64, kmax)

    front = otsu.search_front(image64, kmax=kmax, seed=1, epochs=100, pop_size=40)
    front = sorted(front, key=lambda row: row[0])

    assert [k for k, _, _ in front] == list(range(kmax + 1))

    for (k, ratio, thresholds), (ek, eratio, _) in zip(front, exact):
        assert k == ek
        assert len(thresholds) == k
        assert ratio == pytest.approx(eratio, abs=1e-9)
        assert ratio == pytest.approx(
            otsu.within_class_ratio(p64, thresholds), abs=1e-9
        )

    # Non-dominated: every extra threshold must buy a strictly lower ratio.
    ratios = [r for _, r, _ in front]
    assert all(b < a for a, b in itertools.pairwise(ratios))


def test_segment_labels(image64, p64):
    thresholds, _ = otsu.exact_thresholds(p64, 2)
    labels = otsu.segment(image64, thresholds)

    assert labels.shape == image64.shape
    assert set(np.unique(labels).tolist()) == {0, 1, 2}
    assert (labels[image64 <= thresholds[0]] == 0).all()
    assert (labels[image64 > thresholds[-1]] == 2).all()
    assert (otsu.segment(image64, ()) == 0).all()


def test_main_runs_without_a_figure():
    results = otsu.main(out=None)

    assert results is not None
