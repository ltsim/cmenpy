"""The colour quantization example of ``example/images``.

The hybrid (differential evolution plus Lloyd steps) is checked against
k-means and against plain differential evolution on a small synthetic image.
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/images"))

import color_quantization as cq

K, SIZE, EPOCHS, POP = 8, 32, 30, 12


@pytest.fixture(scope="module")
def image():
    return cq.make_image(SIZE)


@pytest.fixture(scope="module")
def hist(image):
    return cq.colour_histogram(image)


@pytest.fixture(scope="module")
def hybrid(image):
    return cq.search_palette(
        image, K, seed=1, epochs=EPOCHS, pop_size=POP, lloyd_steps=1
    )


def brute_mse(data, weights, palette):
    """Squared RGB error over the histogram, one colour at a time."""
    total = 0.0
    for colour, w in zip(data, weights):
        total += w * min(((colour - p) ** 2).sum() for p in palette)
    return total


def test_make_image_is_an_rgb_float_image_in_the_unit_cube(image):
    assert image.shape == (SIZE, SIZE, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert np.array_equal(image, cq.make_image(SIZE))
    assert not np.array_equal(image, cq.make_image(SIZE, seed=1))


def test_histogram_weights_sum_to_one_and_count_the_bins(hist):
    colours, weights = hist
    assert colours.shape == (779, 3)
    assert weights.shape == (779,)
    assert weights.sum() == pytest.approx(1.0)
    assert (weights > 0).all()
    assert len(np.unique(colours, axis=0)) == len(colours)


def test_histogram_levels_bound_the_number_of_colours(image):
    colours, weights = cq.colour_histogram(image, levels=4)
    assert len(colours) <= 4**3
    assert weights.sum() == pytest.approx(1.0)


def test_palette_mse_matches_a_brute_force_loop():
    rng = np.random.default_rng(0)
    data = rng.random((9, 3))
    weights = rng.random(9)
    weights /= weights.sum()
    palettes = rng.random((5, 3, 3))

    got = np.asarray(cq.palette_mse(data, weights, palettes))
    want = [brute_mse(data, weights, p) for p in palettes]
    assert got.shape == (5,)
    np.testing.assert_allclose(got, want, rtol=1e-12)

    single = cq.palette_mse(data, weights, palettes[0])
    assert float(single) == pytest.approx(want[0], rel=1e-12)


def test_palette_mse_is_zero_when_the_palette_holds_every_colour():
    rng = np.random.default_rng(1)
    data = rng.random((6, 3))
    weights = np.full(6, 1 / 6)
    assert float(cq.palette_mse(data, weights, data)) == pytest.approx(0.0, abs=1e-15)


def test_kmeans_is_deterministic_and_a_lloyd_fixed_point(hist):
    data, weights = hist
    a = np.asarray(cq.kmeans(data, weights, K, seed=0))
    b = np.asarray(cq.kmeans(data, weights, K, seed=0))
    assert a.shape == (K, 3)
    np.testing.assert_array_equal(a, b)

    # One more Lloyd step must not improve the converged objective.
    d = ((data[:, None, :] - a[None]) ** 2).sum(-1)
    owner = d.argmin(1)
    moved = a.copy()
    for k in range(K):
        w = weights[owner == k]
        if w.sum() > 0:
            moved[k] = (data[owner == k] * w[:, None]).sum(0) / w.sum()
    before = float(cq.palette_mse(data, weights, a))
    after = float(cq.palette_mse(data, weights, moved))
    assert after >= before - 1e-6


def test_kmeans_beats_random_palettes_drawn_from_the_histogram(hist):
    data, weights = hist
    found = float(cq.palette_mse(data, weights, cq.kmeans(data, weights, K, seed=0)))
    rng = np.random.default_rng(5)
    for _ in range(5):
        pal = data[rng.choice(len(data), K, p=weights, replace=False)]
        assert found <= float(cq.palette_mse(data, weights, pal))


def test_search_palette_against_the_baselines(image, hist, hybrid):
    data, weights = hist
    palette, mse, _ = hybrid

    assert np.asarray(palette).shape == (K, 3)
    assert mse == pytest.approx(float(cq.palette_mse(data, weights, palette)))

    single = float(cq.palette_mse(data, weights, cq.kmeans(data, weights, K, 0)))
    best = min(
        float(cq.palette_mse(data, weights, cq.kmeans(data, weights, K, s)))
        for s in range(10)
    )
    plain = cq.search_palette(
        image, K, seed=1, epochs=EPOCHS, pop_size=POP, lloyd_steps=0
    )[1]

    assert mse <= single
    assert mse <= best * 1.02
    assert mse < plain


def test_search_palette_is_deterministic(image, hybrid):
    again = cq.search_palette(
        image, K, seed=1, epochs=EPOCHS, pop_size=POP, lloyd_steps=1
    )
    assert again[1] == hybrid[1]
    np.testing.assert_array_equal(np.asarray(again[0]), np.asarray(hybrid[0]))


def test_lloyd_steps_charge_no_evaluations_and_the_trace_is_recorded(hybrid):
    _, mse, tracker = hybrid
    assert tracker.data["nfe"][-1] == POP * (EPOCHS + 1)
    assert len(tracker.trace) > 0
    assert tracker.trace["best"][-1] == pytest.approx(mse, abs=1e-12)


def test_lloyd_steps_do_not_change_the_evaluation_count(image):
    _, _, tracker = cq.search_palette(
        image, K, seed=1, epochs=5, pop_size=POP, lloyd_steps=0
    )
    assert tracker.data["nfe"][-1] == POP * 6


def test_sweep_colours_improves_as_colours_are_added(image):
    ks = [2, 4, 8]
    rows = cq.sweep_colours(image, ks=ks, seed=1, epochs=10, pop_size=POP)

    assert [r[0] for r in rows] == ks
    for k, mse, palette in rows:
        assert np.asarray(palette).shape == (k, 3)
        assert mse >= 0
    mses = [r[1] for r in rows]
    for lo, hi in zip(mses[1:], mses[:-1]):
        assert lo <= hi + 1e-9


def test_quantize_paints_every_pixel_with_a_palette_colour(image, hybrid):
    palette = np.asarray(hybrid[0])
    out = cq.quantize(image, palette)

    assert out.shape == image.shape
    # Each pixel is its nearest palette colour, exactly, with no rounding.
    colours = np.unique(out.reshape(-1, 3), axis=0)
    assert len(colours) <= K
    for c in colours:
        assert np.isclose(palette, c).all(axis=1).any()
    d = ((image[:, :, None, :] - palette) ** 2).sum(-1)
    np.testing.assert_allclose(out, palette[d.argmin(-1)])


def test_main_runs_without_a_figure_and_returns_results():
    results = cq.main(out=None)
    assert results is not None
