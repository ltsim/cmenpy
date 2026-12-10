"""Multilevel Otsu thresholding with Differential Evolution and NSGA-II.

Problem
    Split a grey image into ``k + 1`` classes with ``k`` thresholds. Otsu's
    criterion picks the thresholds that make each class as uniform as possible.

Representation
    A candidate is a vector of ``k`` integer thresholds in ``0 .. 254``
    (``cm.integers``). Class ``i`` holds the grey levels in ``(t[i-1], t[i]]``
    once the thresholds are sorted; duplicates just leave a class empty.

Objective
    The within-class variance over the total variance of the grey levels, in
    ``[0, 1]``, to minimize. Minimizing it is the same as maximizing Otsu's
    between-class variance. It is computed from the 256-bin histogram and three
    cumulative sums, so the whole population is scored in one NumPy call
    (``cm.vectorized_target``) at the cost of 256 bins, not of the pixel count.

Baseline
    ``exact_thresholds`` solves the same problem exactly by dynamic
    programming over the histogram, in ``O(k * 256**2)``. It is the reference
    every search below is compared with.

A 1-D histogram is the wrong place for a metaheuristic: the exact dynamic
program above is cheaper than any search and always right, and so is
``skimage.filters.threshold_multiotsu``. This example shows how to pose the
problem for cmenpy and that the searches reach the exact optimum. Metaheuristics
pay off where no such recursion exists: a 2-D histogram (grey level against
local mean), joint thresholds on the three colour channels, or an objective
with a spatial term. Those keep the same encoding (integer thresholds) and the
same vectorized objective.

Two searches are run:

* ``search_thresholds``: Differential Evolution for a fixed ``k``.
* ``search_front``: NSGA-II over ``(thresholds, on/off flags)`` with two
  objectives, the ratio and the number of thresholds in use. Its front is the
  trade-off curve of how much each extra threshold buys.

Run it with ``python otsu_thresholding.py [figure.png]``. NumPy and cmenpy are
enough; matplotlib is used only to save the figure when a path is given.
"""

import pathlib
import sys
import time

import numpy as np

import cmenpy as cm

_OPTIMIZERS = pathlib.Path(__file__).resolve().parents[1] / "optimizers"
sys.path.insert(0, str(_OPTIMIZERS / "de"))
sys.path.insert(0, str(_OPTIMIZERS / "nsga2"))

from de_algorithm import DifferentialEvolution
from nsga2_algorithm import NSGA2


def make_image(size=128, seed=0):
    """Build a noisy grey test image: two discs and a bar on a dim ramp.

    The background, the discs and the bar sit at four distinct grey levels,
    over an illumination gradient and Gaussian noise, so the histogram has four
    overlapping modes.

    Args:
        size: Side of the square image, in pixels.
        seed: Seed of the noise.

    Returns:
        A ``(size, size)`` ``uint8`` array.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    image = np.full((size, size), 40.0)
    image[(yy - 0.31) ** 2 + (xx - 0.31) ** 2 < 0.2**2] = 110.0
    image[(yy - 0.66) ** 2 + (xx - 0.70) ** 2 < 0.23**2] = 170.0
    image[int(0.16 * size) : int(0.39 * size), int(0.62 * size) : int(0.94 * size)] = (
        225.0
    )
    image += 18.0 * xx
    image += rng.normal(0.0, 12.0, image.shape)

    return np.clip(image, 0, 255).astype(np.uint8)


def histogram(image):
    """Return the normalized 256-bin grey-level histogram of ``image``.

    Args:
        image: An integer array with values in ``0 .. 255``.

    Returns:
        A float array of length 256 that sums to one.
    """
    counts = np.bincount(np.asarray(image).ravel(), minlength=256)

    return counts / counts.sum()


def _moments(p):
    """Return the cumulative sums the objective is built from.

    ``P[t]``, ``M[t]`` are the probability and the first moment of the levels
    below ``t``; the last entries are the totals.
    """
    values = np.arange(len(p))
    P = np.concatenate([[0.0], np.cumsum(p)])
    M = np.concatenate([[0.0], np.cumsum(values * p)])
    M2 = np.concatenate([[0.0], np.cumsum(values**2 * p)])

    return P, M, M2


def _class_sums(P, M, lo, hi):
    """Return ``m**2 / w`` for the classes of levels ``lo .. hi - 1``.

    ``w`` is the probability of a class and ``m`` its first moment, so
    ``m**2 / w`` is what the class adds to the between-class variance. An empty
    class adds nothing.
    """
    w = P[hi] - P[lo]
    m = M[hi] - M[lo]

    return np.where(w > 0, m * m / np.where(w > 0, w, 1.0), 0.0)


def _ratio_block(moments, thresholds):
    """Score a ``(n, k)`` block of integer thresholds at once.

    Returns the within-class variance over the total variance, one value per
    row.
    """
    P, M, M2 = moments
    levels = len(P) - 1
    t = np.sort(np.asarray(thresholds, dtype=int).reshape(len(thresholds), -1), axis=1)
    n = len(t)
    edges = np.concatenate(
        [np.zeros((n, 1), int), np.minimum(t + 1, levels), np.full((n, 1), levels)],
        axis=1,
    )
    between = _class_sums(P, M, edges[:, :-1], edges[:, 1:]).sum(axis=1)
    total = M2[-1] - M[-1] ** 2

    return (M2[-1] - between) / total


def within_class_ratio(p, thresholds):
    """Within-class variance over total variance for one set of thresholds.

    Args:
        p: The normalized histogram.
        thresholds: Integer thresholds, in any order. Class ``i`` holds the
            levels in ``(t[i-1], t[i]]``; the first starts at level 0 and the
            last ends at the top level.

    Returns:
        A float in ``[0, 1]``: 1 with no threshold, lower is better.
    """
    t = np.asarray(thresholds, dtype=int).reshape(1, -1)

    return float(_ratio_block(_moments(np.asarray(p, dtype=float)), t)[0])


def exact_front(p, kmax):
    """Solve every ``k = 0 .. kmax`` exactly by dynamic programming.

    ``best[c][b]`` is the largest between-class variance that splits the levels
    ``0 .. b - 1`` into ``c`` non-empty classes. It is built from
    ``best[c - 1][a] + (class [a, b))``, and the cut points are recovered by
    walking the arg-max table back.

    Args:
        p: The normalized histogram.
        kmax: Largest number of thresholds.

    Returns:
        A list of ``(k, ratio, thresholds)``, one per ``k``, with the
        thresholds as an increasing tuple of ints.
    """
    p = np.asarray(p, dtype=float)
    levels = len(p)
    P, M, M2 = _moments(p)
    a = np.arange(levels + 1)
    gain = _class_sums(P, M, a[:, None], a[None, :])
    gain[a[:, None] >= a[None, :]] = -np.inf
    total = M2[-1] - M[-1] ** 2

    best = [gain[0]]
    argmax = []

    for _ in range(1, kmax + 1):
        step = best[-1][:, None] + gain
        argmax.append(step.argmax(axis=0))
        best.append(step.max(axis=0))

    front = []

    for k in range(kmax + 1):
        edge, cuts = levels, []

        for c in range(k, 0, -1):
            edge = int(argmax[c - 1][edge])
            cuts.append(edge - 1)

        ratio = (M2[-1] - best[k][levels]) / total
        front.append((k, float(ratio), tuple(sorted(cuts))))

    return front


def exact_thresholds(p, k):
    """Return the optimal ``k`` thresholds and their ratio, exactly.

    Args:
        p: The normalized histogram.
        k: Number of thresholds.

    Returns:
        ``(thresholds, ratio)`` with the thresholds as an increasing tuple.
    """
    _, ratio, thresholds = exact_front(p, k)[k]

    return thresholds, ratio


def search_thresholds(image, k, seed=0, epochs=100, pop_size=30):
    """Find ``k`` thresholds with Differential Evolution.

    Args:
        image: The grey image.
        k: Number of thresholds.
        seed: Seed of the run.
        epochs: Number of generations.
        pop_size: Population size, held fixed.

    Returns:
        ``(thresholds, ratio, tracker)``: the sorted thresholds as ints, their
        ratio and the `cm.Tracker` that traced the run.
    """
    moments = _moments(histogram(image))
    tracker = cm.Tracker()
    model = DifferentialEvolution(seed=seed, numba=False)
    result = model.solve(
        cm.vectorized_target(lambda block: _ratio_block(moments, block)),
        space=cm.integers(0, 254, k),
        epochs=epochs,
        pop_size=pop_size,
        pop_range=(pop_size, pop_size),
        history=tracker,
    )
    thresholds = tuple(int(t) for t in sorted(np.asarray(result.solution)))

    return thresholds, float(result.fitness), tracker


def search_front(image, kmax=6, seed=0, epochs=200, pop_size=60):
    """Find the ratio against threshold-count front with NSGA-II.

    A candidate is ``kmax`` thresholds plus ``kmax`` on/off flags; only the
    flagged ones count. Objectives, both minimized: the ratio and the number of
    flags on.

    Args:
        image: The grey image.
        kmax: Largest number of thresholds.
        seed: Seed of the run.
        epochs: Number of generations.
        pop_size: Population size.

    Returns:
        A list of ``(k, ratio, thresholds)``, the best found for each ``k``
        present on the front, sorted by ``k``. A search does not always cover
        every ``k`` up to ``kmax``: with a larger ``kmax`` the extreme counts
        can be missing for some seeds.
    """
    moments = _moments(histogram(image))
    levels = len(moments[0]) - 1

    @cm.vectorized_target
    def objectives(solution):
        thresholds, flags = solution
        on = np.asarray(flags, dtype=bool)
        # A switched-off threshold goes to the top: it leaves an empty class.
        used = np.where(on, np.asarray(thresholds, dtype=int), levels - 1)
        ratio = _ratio_block(moments, used)

        return np.stack([ratio, on.sum(axis=1).astype(float)], axis=1)

    space = cm.Space(cm.integers(0, levels - 2, kmax), cm.binaries(kmax))
    result = NSGA2(seed=seed, numba=False).solve(
        objectives,
        space=space,
        epochs=epochs,
        pop_size=pop_size,
        sense=("min", "min"),
    )
    thresholds, flags = result.front
    scores = objectives((thresholds, flags))
    found = {}

    for row, flag, (ratio, count) in zip(thresholds, flags, scores):
        k = int(count)
        chosen = tuple(sorted(int(t) for t in row[np.asarray(flag, dtype=bool)]))

        if k not in found or ratio < found[k][0]:
            found[k] = (float(ratio), chosen)

    return [(k, ratio, chosen) for k, (ratio, chosen) in sorted(found.items())]


def segment(image, thresholds):
    """Label each pixel with its class: 0 for the darkest up to ``k``.

    Args:
        image: The grey image.
        thresholds: Thresholds in any order; class ``i`` holds the levels in
            ``(t[i-1], t[i]]``.

    Returns:
        A ``uint8`` array of labels with the shape of ``image``.
    """
    edges = np.sort(np.asarray(thresholds, dtype=int))

    return np.searchsorted(edges, image, side="left").astype(np.uint8)


def _evaluations_to_reach(tracker, ratio, tol=1e-12):
    """Return the evaluation count at which the trace first reaches ``ratio``."""
    trace = tracker.trace
    hit = np.flatnonzero(trace["best"] <= ratio + tol)

    return int(trace["nfe"][hit[0]]) if len(hit) else int(trace["nfe"][-1])


def main(out=None):
    """Run both searches, print a summary and optionally save a figure.

    Args:
        out: Path of a PNG to write with matplotlib, or ``None`` for no figure.

    Returns:
        A dict with the exact and found results.
    """
    image = make_image()
    p = histogram(image)
    k, kmax = 3, 4

    started = time.perf_counter()
    exact, exact_ratio = exact_thresholds(p, k)
    exact_seconds = time.perf_counter() - started

    started = time.perf_counter()
    found, ratio, tracker = search_thresholds(image, k, seed=1)
    de_seconds = time.perf_counter() - started
    reached = _evaluations_to_reach(tracker, ratio)

    started = time.perf_counter()
    front = search_front(image, kmax=kmax, seed=1)
    front_seconds = time.perf_counter() - started
    exact_front_rows = exact_front(p, kmax)

    print(f"Image {image.shape[0]}x{image.shape[1]}, {k} thresholds, 4 classes")
    print(
        f"exact (dynamic programming) : {exact}  ratio {exact_ratio:.6f}"
        f"  {exact_seconds * 1e3:.1f} ms"
    )
    print(
        f"Differential Evolution      : {found}  ratio {ratio:.6f}"
        f"  {de_seconds:.2f} s, {tracker.data['nfe'][-1]} evaluations"
    )
    print(
        f"  ratio / exact ratio       : {ratio / exact_ratio:.6f}"
        f"  (optimum first scored at evaluation {reached})"
    )
    print()
    print("NSGA-II front: thresholds against ratio")
    print(f"{'k':>2}  {'exact':>9}  {'found':>9}  found thresholds")

    for (kk, fratio, fthr), (_, eratio, _) in zip(front, exact_front_rows):
        print(f"{kk:>2}  {eratio:9.6f}  {fratio:9.6f}  {fthr}")

    print(f"front search: {front_seconds:.1f} s")

    results = {
        "exact": (exact, exact_ratio),
        "de": (found, ratio),
        "front": front,
        "exact_front": exact_front_rows,
    }

    if out is not None:
        _save_figure(out, image, p, exact, found, front, exact_front_rows, tracker)

    return results


def _save_figure(out, image, p, exact, found, front, exact_front_rows, tracker):
    """Write the summary figure with matplotlib, if it is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; no figure written.")

        return

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("image")
    axes[0, 1].imshow(segment(image, found), cmap="viridis")
    axes[0, 1].set_title(f"DE segmentation, thresholds {found}")
    axes[0, 2].bar(np.arange(len(p)), p, width=1.0, color="0.6")

    for t in exact:
        axes[0, 2].axvline(t, color="k", lw=1)

    for t in found:
        axes[0, 2].axvline(t, color="r", ls="--", lw=1)

    axes[0, 2].set_title("histogram: exact (solid), DE (dashed)")
    axes[1, 0].plot(tracker.trace["nfe"], tracker.trace["best"], drawstyle="steps-post")
    axes[1, 0].set_xlabel("evaluations")
    axes[1, 0].set_ylabel("within-class ratio")
    axes[1, 0].set_title("DE convergence")
    axes[1, 1].plot(
        *zip(*[(k, r) for k, r, _ in exact_front_rows]), "ks-", label="exact"
    )
    axes[1, 1].plot(*zip(*[(k, r) for k, r, _ in front]), "r^", label="NSGA-II")
    axes[1, 1].set_xlabel("thresholds")
    axes[1, 1].set_ylabel("within-class ratio")
    axes[1, 1].legend()
    axes[1, 1].set_title("front")
    axes[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"figure written to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
