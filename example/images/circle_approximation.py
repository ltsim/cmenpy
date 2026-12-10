"""Approximate an image with translucent circles, one Differential Evolution each.

Problem
    Redraw a colour image with a small number of flat, half-transparent circles.

Representation
    One search places one circle: ``(x, y, r)`` in the unit square, a vector of
    three reals. The circle's colour is not searched: for a given position and
    radius the best colour has a closed form (see ``paint``), so the search space
    stays three-dimensional.

Objective
    The mean squared error between the canvas with the candidate circle painted
    on it and the target. The whole population is painted at once, as a
    ``(pop, height, width)`` stack of masks, and scored in a single call
    (``cm.vectorized_target``).

Baseline
    The canvas starts as one flat colour, the mean colour of the target, whose
    RMSE is the first entry of the history. Each circle is accepted only if it
    lowers the error, so the history never increases.

The strategy is greedy: circles are added one after the other, each found by a
fresh search against the canvas left by the previous ones. It does not find the
best set of circles, only a good one at low cost; jointly optimizing all
circles is a far larger problem. The example shows the two ingredients that make
image objectives cheap in cmenpy: solving out the parameters that have a closed
form, and scoring the entire population with array operations.

Run it with ``python circle_approximation.py [figure.png]``. NumPy and cmenpy
are enough; matplotlib is used only to save the figure when a path is given.
"""

import pathlib
import sys
import time

import numpy as np

import cmenpy as cm

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[1] / "optimizers" / "de")
)

from de_algorithm import DifferentialEvolution

ALPHA = 0.5


def make_image(size=64, seed=0):
    """Build a colour test image: a gradient with two discs and a bar.

    Args:
        size: Side of the square image, in pixels.
        seed: Seed of a faint noise added to the picture.

    Returns:
        A ``(size, size, 3)`` float array with values in ``[0, 1]``.
    """
    rng = np.random.default_rng(seed)
    yy, xx = (np.mgrid[:size, :size] + 0.5) / size
    image = np.stack([xx, np.full_like(xx, 0.3), yy], axis=-1)
    image[(xx - 0.35) ** 2 + (yy - 0.4) ** 2 < 0.06] = [1.0, 0.8, 0.1]
    image[(xx - 0.7) ** 2 + (yy - 0.7) ** 2 < 0.03] = [0.1, 0.6, 0.2]
    image[int(0.16 * size) : int(0.31 * size), int(0.62 * size) : int(0.94 * size)] = [
        0.9,
        0.1,
        0.1,
    ]
    image += rng.normal(0.0, 0.02, image.shape)

    return np.clip(image, 0.0, 1.0)


def rmse(a, b):
    """Return the root mean squared error between two images."""
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def paint(canvas, target, circles):
    """Paint each candidate circle over ``canvas`` and score it.

    A circle blends its colour ``c`` into the pixels it covers:
    ``new = (1 - ALPHA) * canvas + ALPHA * c``. The colour that minimizes the
    squared error is the mean of ``(target - (1 - ALPHA) * canvas) / ALPHA`` over
    the covered pixels, clipped to ``[0, 1]``.

    Args:
        canvas: The current ``(h, w, 3)`` canvas.
        target: The ``(h, w, 3)`` target.
        circles: A ``(n, 3)`` array of ``(x, y, r)``.

    Returns:
        ``(colors, mse, painted)``: the ``(n, 3)`` colours, the ``(n,)`` mean
        squared error of each painted canvas and the ``(n, h, w, 3)`` canvases.
    """
    height, width = canvas.shape[:2]
    yy, xx = (np.mgrid[:height, :width] + 0.5) / [[[height]], [[width]]]
    x, y, r = (circles[:, i, None, None] for i in range(3))
    mask = (xx[None] - x) ** 2 + (yy[None] - y) ** 2 < r**2
    wanted = (target - (1.0 - ALPHA) * canvas) / ALPHA
    total = np.einsum("phw,hwc->pc", mask, wanted)
    count = mask.sum(axis=(1, 2))[:, None]
    colors = np.clip(total / np.maximum(count, 1), 0.0, 1.0)
    blended = (1.0 - ALPHA) * canvas[None] + ALPHA * colors[:, None, None, :]
    painted = np.where(mask[..., None], blended, canvas[None])
    mse = ((painted - target) ** 2).mean(axis=(1, 2, 3))

    return colors, mse, painted


def fit_circles(target, n_circles=30, seed=0, epochs=25, pop_size=24):
    """Add ``n_circles`` circles greedily, each found by Differential Evolution.

    Args:
        target: The ``(h, w, 3)`` image to approximate, in ``[0, 1]``.
        n_circles: Number of circles to try.
        seed: Seed; circle ``i`` is searched with ``seed + i``.
        epochs: Generations per circle.
        pop_size: Population size per circle.

    Returns:
        ``(canvas, history)``: the final canvas and the RMSE after the flat
        start and after each accepted circle.
    """
    canvas = np.broadcast_to(target.mean(axis=(0, 1)), target.shape).copy()
    history = [rmse(canvas, target)]
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.02, 0.5)]

    for step in range(n_circles):

        @cm.vectorized_target
        def error(circles, canvas=canvas):
            return paint(canvas, target, np.asarray(circles, dtype=float))[1]

        model = DifferentialEvolution(seed=seed + step, numba=False)
        result = model.solve(
            error,
            bounds,
            epochs=epochs,
            pop_size=pop_size,
            pop_range=(pop_size, pop_size),
        )
        circle = np.asarray(result.solution, dtype=float)[None]
        _, mse, painted = paint(canvas, target, circle)
        score = float(np.sqrt(mse[0]))

        if score < history[-1]:
            canvas = painted[0]
            history.append(score)

    return canvas, history


def main(out=None):
    """Fit the circles, print the error before and after, optionally save a figure.

    Args:
        out: Path of a PNG to write with matplotlib, or ``None`` for no figure.

    Returns:
        A dict with the target, the canvas and the history.
    """
    target = make_image()
    n_circles = 30

    started = time.perf_counter()
    canvas, history = fit_circles(target, n_circles=n_circles, seed=0)
    seconds = time.perf_counter() - started

    print(f"Image {target.shape[0]}x{target.shape[1]}, {n_circles} circles tried")
    print(f"flat mean colour, RMSE : {history[0]:.4f}")
    print(f"{len(history) - 1} circles, RMSE    : {history[-1]:.4f}")
    print(f"error reduced to       : {history[-1] / history[0]:.1%}  ({seconds:.1f} s)")

    if out is not None:
        _save_figure(out, target, canvas, history)

    return {"target": target, "canvas": canvas, "history": history}


def _save_figure(out, target, canvas, history):
    """Write the summary figure with matplotlib, if it is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; no figure written.")

        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(target)
    axes[0].set_title("target")
    axes[1].imshow(canvas)
    axes[1].set_title(f"{len(history) - 1} circles")
    axes[2].plot(history)
    axes[2].set_xlabel("circles")
    axes[2].set_ylabel("RMSE")
    axes[2].set_title("error")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"figure written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
