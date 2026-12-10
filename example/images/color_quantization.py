"""Colour quantization: Differential Evolution with Lloyd steps against k-means.

Problem
    Replace the colours of an image by a palette of ``K`` colours so that the
    squared RGB error, averaged over the pixels, is as small as possible.

Representation
    A candidate is a palette, the ``K`` RGB colours flattened into one row of
    ``3 * K`` floats in ``[0, 1]``.

Objective
    The error is evaluated on the colour histogram of the image (colours
    rounded to 32 levels per channel, weighted by their share of the pixels),
    not on the pixels: ``palette_mse`` is the weighted squared distance of each
    histogram colour to its nearest palette colour. It scores the whole
    population in one NumPy call (``cm.vectorized_target``) on a
    ``(population, bins, K)`` distance tensor.

Search
    ``PaletteDE`` is differential evolution (DE/rand/1/bin) over palettes.
    Its hybrid form refines every row with ``lloyd_steps`` k-means (Lloyd)
    steps, applied to the whole population at once, before the row is scored.
    The Lloyd steps call no target function, so the evaluation count stays at
    one per row; they still cost running time. With ``lloyd_steps=0`` the same
    class is plain DE, which is the baseline.

Baselines
    * ``kmeans``: Lloyd's algorithm from ``K`` histogram colours drawn by
      weight, run once (seed 0) and as the best of ten seeds.
    * plain DE, ``lloyd_steps=0``.

What the example shows, and what it does not
    On this image the hybrid matches multi-start k-means (within a few tenths
    of a percent of the best of ten starts, and much better than a single
    start) and it does not depend on a lucky initial palette. It does not beat
    tuned multi-start k-means, and a k-means given the same Lloyd budget
    reaches the same error. Plain DE is far worse: searching ``3 * K``
    coordinates by mutation alone is a poor way to place palette colours. The
    point is how to pose the problem in cmenpy and how to put a local step
    inside a population method; the hybrid pays off where the objective is not
    plain squared error, so that k-means is not the right algorithm.

``sweep_colours`` runs the hybrid for several ``K`` and returns the error
against the number of colours, the curve one reads to choose ``K``.

Run it with ``python color_quantization.py [figure.png]``. NumPy and cmenpy are
enough; matplotlib is used only to save the figure when a path is given.
"""

import sys
import time

import numpy as np

import cmenpy as cm


def make_image(size=32, seed=0):
    """Build a noisy RGB test image: a gradient, two discs and a rectangle.

    Args:
        size: Side of the square image, in pixels.
        seed: Seed of the noise.

    Returns:
        A ``(size, size, 3)`` float array with values in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    image = np.stack([xx, yy, 0.5 + 0.5 * np.sin(8 * xx * yy)], axis=-1)
    image[(yy - 0.5) ** 2 + (xx - 0.3) ** 2 < 0.04] = [0.9, 0.1, 0.2]
    image[(yy - 0.25) ** 2 + (xx - 0.75) ** 2 < 0.02] = [0.1, 0.7, 0.3]
    image[int(0.7 * size) : int(0.9 * size), int(0.55 * size) : int(0.95 * size)] = [
        0.95,
        0.9,
        0.2,
    ]

    return np.clip(image + 0.02 * rng.normal(size=image.shape), 0.0, 1.0)


def colour_histogram(image, levels=32):
    """Return the distinct colours of ``image`` and their weights.

    Args:
        image: A ``(h, w, 3)`` float image in ``[0, 1]``.
        levels: Number of levels per channel the colours are rounded to.

    Returns:
        ``(colours, weights)``: a ``(bins, 3)`` array of the colours present
        and a ``(bins,)`` array of their share of the pixels, summing to one.
    """
    q = np.round(np.asarray(image).reshape(-1, 3) * (levels - 1)).astype(int)
    colours, counts = np.unique(q, axis=0, return_counts=True)

    return colours / (levels - 1), counts / counts.sum()


def _distances(palettes, data):
    """Return the squared distances ``(pop, bins, K)`` of colours to palettes."""
    return ((data[None, :, None, :] - palettes[:, None, :, :]) ** 2).sum(axis=-1)


def palette_mse(data, weights, palettes):
    """Weighted squared RGB error of palettes on a histogram.

    Args:
        data: The ``(bins, 3)`` histogram colours.
        weights: The ``(bins,)`` weights, summing to one.
        palettes: One ``(K, 3)`` palette or a ``(pop, K, 3)`` population.

    Returns:
        A float for one palette, otherwise a ``(pop,)`` array.
    """
    palettes = np.asarray(palettes, dtype=float)
    single = palettes.ndim == 2
    nearest = _distances(palettes.reshape(-1, *palettes.shape[-2:]), data).min(axis=-1)
    errors = (nearest * weights).sum(axis=1)

    return float(errors[0]) if single else errors


def _lloyd(palettes, data, weights, steps=1):
    """Run Lloyd steps on a ``(pop, K, 3)`` population at once.

    A colour that receives no histogram colour stays where it is.
    """
    k = palettes.shape[1]

    for _ in range(steps):
        owner = _distances(palettes, data).argmin(axis=-1)
        share = (owner[..., None] == np.arange(k)) * weights[None, :, None]
        mass = share.sum(axis=1)
        mean = (
            np.einsum("pbk,bc->pkc", share, data) / np.maximum(mass, 1e-12)[..., None]
        )
        palettes = np.where(mass[..., None] > 0, mean, palettes)

    return palettes


def kmeans(data, weights, k, seed, iters=100):
    """Weighted k-means on the histogram, from a random start.

    Args:
        data: The ``(bins, 3)`` histogram colours.
        weights: The ``(bins,)`` weights.
        k: Number of colours.
        seed: Seed of the initial palette, ``k`` colours drawn by weight.
        iters: Largest number of Lloyd steps.

    Returns:
        The ``(k, 3)`` palette after convergence or ``iters`` steps.
    """
    rng = np.random.default_rng(seed)
    palette = data[rng.choice(len(data), k, p=weights, replace=False)][None]

    for _ in range(iters):
        new = _lloyd(palette, data, weights)

        if np.allclose(new, palette):
            break

        palette = new

    return palette[0]


@cm.module
class PaletteOps:
    """Fields and the population-wide Lloyd refinement shared by the search."""

    K: cm.Argument[int, (1, 256), 8]
    lloyd_steps: cm.Argument[int, (0, 20), 1]
    data: cm.Argument[np.ndarray]
    weights: cm.Argument[np.ndarray]

    def refine(self, rows):
        """Apply ``lloyd_steps`` Lloyd steps to a block of palette rows."""
        if self.lloyd_steps == 0:
            return rows

        palettes = _lloyd(
            rows.reshape(len(rows), self.K, 3),
            self.data,
            self.weights,
            self.lloyd_steps,
        )

        return palettes.reshape(len(rows), -1)


@cm.template
class PaletteDE(PaletteOps):
    """DE/rand/1/bin over palettes, each row refined by Lloyd steps."""

    F: cm.Argument[float, (0.1, 1.0), 0.5]
    CR: cm.Argument[float, (0.0, 1.0), 0.9]

    def initialize(self, ctx):
        """Start from ``K`` histogram colours drawn by weight, then refine."""
        pop = cm.PopulationSwarm(ctx.buff)
        pick = ctx.rng.choice(len(self.data), (pop.size, self.K), p=self.weights)
        pop.compute << self.refine(self.data[pick].reshape(pop.size, -1))

    def evolve(self, e, ctx):
        """One generation: mutate, cross over, refine, keep the better."""
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        X = cm.cast(pop.X)
        n, d = X.shape
        keys = ctx.rng.random((n, n))
        np.fill_diagonal(keys, np.inf)
        r = np.argsort(keys, axis=1)[:, :3]
        mutant = X[r[:, 0]] + self.F * (X[r[:, 1]] - X[r[:, 2]])
        forced = np.arange(d) == ctx.rng.integers(0, d, n)[:, None]
        take = (ctx.rng.random((n, d)) < self.CR) | forced
        trial.compute << self.refine(ctx.bounds.clip(np.where(take, mutant, X)))
        better = cm.is_best((trial.F, pop.F), ctx.sense)
        pop.assign[better] << trial.access[better]


def search_palette(image, k, seed=1, epochs=30, pop_size=12, lloyd_steps=1):
    """Find a palette of ``k`` colours with DE plus Lloyd steps.

    Args:
        image: The RGB image.
        k: Number of colours.
        seed: Seed of the run.
        epochs: Number of generations.
        pop_size: Population size, held fixed.
        lloyd_steps: Lloyd steps per row and generation; 0 is plain DE.

    Returns:
        ``(palette, mse, tracker)``: the ``(k, 3)`` palette, its error on the
        histogram and the `cm.Tracker` that traced the run.
    """
    data, weights = colour_histogram(image)
    tracker = cm.Tracker()
    model = PaletteDE(
        seed=seed,
        numba=False,
        K=k,
        lloyd_steps=lloyd_steps,
        data=data,
        weights=weights,
    )
    result = model.solve(
        cm.vectorized_target(
            lambda block: palette_mse(
                data, weights, np.asarray(block).reshape(len(block), k, 3)
            )
        ),
        [(0.0, 1.0)] * (3 * k),
        epochs=epochs,
        pop_size=pop_size,
        pop_range=(pop_size, pop_size),
        history=tracker,
    )
    palette = np.asarray(result.solution, dtype=float).reshape(k, 3)

    return palette, float(result.fitness), tracker


def sweep_colours(image, ks=(2, 4, 6, 8, 12, 16), seed=1, epochs=30, pop_size=12):
    """Run the hybrid for several palette sizes.

    The error against the number of colours is the curve one reads to choose
    ``K``.

    Args:
        image: The RGB image.
        ks: Palette sizes.
        seed: Seed of every run.
        epochs: Generations per run.
        pop_size: Population size per run.

    Returns:
        A list of ``(k, mse, palette)``, one per size in ``ks``.
    """
    rows = []

    for k in ks:
        palette, mse, _ = search_palette(
            image, int(k), seed=seed, epochs=epochs, pop_size=pop_size
        )
        rows.append((int(k), mse, palette))

    return rows


def quantize(image, palette):
    """Paint every pixel with its nearest palette colour.

    Args:
        image: The ``(h, w, 3)`` RGB image.
        palette: The ``(k, 3)`` palette.

    Returns:
        An array with the shape of ``image``.
    """
    palette = np.asarray(palette, dtype=float)
    d = ((np.asarray(image)[:, :, None, :] - palette) ** 2).sum(axis=-1)

    return palette[d.argmin(axis=-1)]


def main(out=None):
    """Compare the hybrid with the baselines, print a summary, optionally plot.

    Args:
        out: Path of a PNG to write with matplotlib, or ``None`` for no figure.

    Returns:
        A dict with the errors, the palettes and the sweep.
    """
    k, size, epochs, pop_size = 8, 64, 100, 20
    image = make_image(size)
    data, weights = colour_histogram(image)

    started = time.perf_counter()
    single = kmeans(data, weights, k, 0)
    best = min(
        (kmeans(data, weights, k, s) for s in range(10)),
        key=lambda p: palette_mse(data, weights, p),
    )
    kmeans_seconds = time.perf_counter() - started
    single_mse = palette_mse(data, weights, single)
    best_mse = palette_mse(data, weights, best)

    runs = {}

    for name, steps in (("plain DE", 0), ("hybrid", 1)):
        started = time.perf_counter()
        palette, mse, tracker = search_palette(
            image, k, seed=1, epochs=epochs, pop_size=pop_size, lloyd_steps=steps
        )
        runs[name] = (palette, mse, tracker, time.perf_counter() - started)

    started = time.perf_counter()
    sweep = sweep_colours(image, epochs=40, pop_size=16)
    sweep_seconds = time.perf_counter() - started

    print(
        f"Image {size}x{size}, {len(data)} histogram colours, {k} colours, "
        f"{epochs} epochs x {pop_size}"
    )
    print(f"k-means, one start (seed 0)  : mse {single_mse:.6f}")
    print(
        f"k-means, best of 10 starts   : mse {best_mse:.6f}"
        f"  {kmeans_seconds:.2f} s for the 11 runs"
    )

    for name, (_, mse, tracker, seconds) in runs.items():
        print(
            f"{name:<29}: mse {mse:.6f}  {seconds:.2f} s,"
            f" {tracker.data['nfe'][-1]} evaluations"
        )

    print()
    print(
        "The hybrid matches tuned multi-start k-means and does not depend on a\n"
        "lucky initial palette; it does not beat it. Plain DE is far worse."
    )
    print()
    print("Error against number of colours (hybrid)")

    for kk, mse, _ in sweep:
        print(f"{kk:>3} colours  mse {mse:.6f}")

    print(f"sweep: {sweep_seconds:.1f} s")

    results = {
        "kmeans": (single, single_mse),
        "kmeans_best": (best, best_mse),
        "plain_de": runs["plain DE"][:2],
        "hybrid": runs["hybrid"][:2],
        "sweep": sweep,
    }

    if out is not None:
        _save_figure(out, image, best, runs, sweep)

    return results


def _save_figure(out, image, best, runs, sweep):
    """Write the summary figure with matplotlib, if it is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; no figure written.")

        return

    hybrid, hybrid_mse, tracker, _ = runs["hybrid"]
    plain, plain_mse, plain_tracker, _ = runs["plain DE"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("image")
    axes[0, 1].imshow(quantize(image, hybrid))
    axes[0, 1].set_title(f"hybrid, mse {hybrid_mse:.4f}")
    axes[0, 2].imshow(quantize(image, plain))
    axes[0, 2].set_title(f"plain DE, mse {plain_mse:.4f}")
    axes[1, 0].imshow(quantize(image, best))
    axes[1, 0].set_title("best of 10 k-means")
    axes[1, 1].plot(tracker.trace["nfe"], tracker.trace["best"], label="hybrid")
    axes[1, 1].plot(
        plain_tracker.trace["nfe"], plain_tracker.trace["best"], label="plain DE"
    )
    axes[1, 1].set_xlabel("evaluations")
    axes[1, 1].set_ylabel("mse")
    axes[1, 1].legend()
    axes[1, 2].plot([r[0] for r in sweep], [r[1] for r in sweep], "o-")
    axes[1, 2].set_xlabel("colours")
    axes[1, 2].set_ylabel("mse")
    axes[1, 2].set_title("error against number of colours")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"figure written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
