"""Tour local search: 2-opt and Or-opt moves on a block of tours.

`improve_tours` runs the moves on every tour of a block, one thread per tour
when numba is compiled. A move is only made when it shortens the tour, and
its candidates are limited to the nearest neighbours of each city. Asymmetric
matrices use Or-opt only, because reversing a segment would change its length.

Importing this module never imports numba.
"""

import numpy as np
import numpy.typing as npt

from cmenpy.compile import precompile

# Compiled with numba, the loop over tours runs in parallel.
prange = range


@precompile
def _tolerance(a: float, b: float, c: float, d: float, e: float, f: float) -> float:
    """Return the smallest gain that rounding cannot explain for these edges.

    It grows with the finite edge lengths of the one move being tried, so that
    large entries elsewhere in the matrix do not blunt other moves.
    """
    total = 0.0
    for x in (a, b, c, d, e, f):
        if abs(x) < np.inf:
            total += abs(x)

    return 1e-9 + 1e-12 * total


@precompile
def _improve(
    row: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
    near: npt.NDArray[np.int64],
    sym: int,
) -> npt.NDArray[np.float64]:
    """Improve one tour until no move helps."""
    n = len(row)
    k = near.shape[1]
    t = np.empty(n, np.int64)
    pos = np.empty(n, np.int64)
    for i in range(n):
        t[i] = int(row[i])
        pos[t[i]] = i

    # A city is skipped until one of its edges changes ("don't-look bits").
    active = np.ones(n, np.bool_)
    pending = True

    while pending:
        pending = False
        for a in range(n):
            if not active[a]:
                continue
            moved = False

            # 2-opt: swap two edges by reversing the path between them.
            for side in range(2 if sym else 0):
                step = 1 if side == 0 else -1
                b = t[(pos[a] + step) % n]
                for x in range(k):
                    c = near[a, x]
                    if D[a, c] >= D[a, b]:
                        break
                    d = t[(pos[c] + step) % n]
                    if c == b or d == a:
                        continue
                    delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                    if delta < -1e-9 and delta < -_tolerance(
                        D[a, c], D[b, d], D[a, b], D[c, d], 0.0, 0.0
                    ):
                        i, j = (pos[b], pos[c]) if side == 0 else (pos[a], pos[d])
                        length = (j - i) % n + 1
                        if 2 * length > n:  # reverse the shorter side
                            i, j = (j + 1) % n, (i - 1) % n
                            length = n - length
                        for s in range(length // 2):
                            u, v = (i + s) % n, (j - s) % n
                            t[u], t[v] = t[v], t[u]
                            pos[t[u]] = u
                            pos[t[v]] = v
                        active[a] = active[b] = active[c] = active[d] = True
                        moved = True
                        break
                if moved:
                    break

            # Or-opt: move a run of 1 to 3 cities somewhere else.
            for seg in range(1, min(4, n - 1)):
                if moved:
                    break
                first = pos[a]
                last = t[(first + seg - 1) % n]
                p = t[(first - 1) % n]
                q = t[(first + seg) % n]
                gain = D[p, a] + D[last, q] - D[p, q]
                if gain <= 1e-9:
                    continue
                for x in range(2 * k):
                    other = near[a if x < k else last, x % k]
                    for before in range(2):
                        c = other if before == 0 else t[(pos[other] - 1) % n]
                        d = t[(pos[c] + 1) % n]
                        if (pos[c] - first) % n < seg or (pos[d] - first) % n < seg:
                            continue
                        forward = D[c, a] + D[last, d] - D[c, d]
                        backward = D[c, last] + D[a, d] - D[c, d] if sym else np.inf
                        flip = backward < forward
                        delta = gain - (backward if flip else forward)
                        # ``inf - inf`` is NaN, which must not count as a gain.
                        if not delta > 1e-9:
                            continue
                        if delta <= _tolerance(
                            D[p, a],
                            D[last, q],
                            D[p, q],
                            D[c, d],
                            D[c, last] if flip else D[c, a],
                            D[a, d] if flip else D[last, d],
                        ):
                            continue
                        piece = np.empty(seg, np.int64)
                        for s in range(seg):
                            piece[s] = t[(first + s) % n]
                        if flip:
                            piece = piece[::-1].copy()
                        new = np.empty(n, np.int64)
                        w = 0
                        for s in range(n - seg):
                            city = t[(first + seg + s) % n]
                            new[w] = city
                            w += 1
                            if city == c:
                                for y in range(seg):
                                    new[w] = piece[y]
                                    w += 1
                        t = new
                        for i in range(n):
                            pos[t[i]] = i
                        active[a] = active[p] = active[q] = True
                        active[c] = active[d] = True
                        moved = True
                        break
                    if moved:
                        break

            if moved:
                pending = True
            else:
                active[a] = False

    return t.astype(np.float64)


# Keep the loop body a single call: Numba can hang when ``parallel=True``
# has to analyze a very large body.
# ``precompile`` is typed as returning ``Any``, so mypy reports the decorated kernel.
@precompile(parallel=True)  # type: ignore[untyped-decorator]
def improve_all(
    tours: npt.NDArray[np.float64],
    D: npt.NDArray[np.float64],
    near: npt.NDArray[np.int64],
    sym: int,
) -> npt.NDArray[np.float64]:
    """Improve every row of a ``(pop, n)`` block of tours."""
    out = np.empty(tours.shape)
    for r in prange(tours.shape[0]):
        out[r] = _improve(tours[r], D, near, sym)

    return out


def neighbours(dist: npt.ArrayLike, k: int = 10) -> npt.NDArray[np.int64]:
    """Return the ``k`` nearest other cities of every city.

    Args:
        dist: ``(n, n)`` distance matrix.
        k: Number of neighbours per city. It is capped at ``n - 1``.

    Returns:
        An ``(n, min(k, n - 1))`` int64 array. Row ``i`` lists the neighbours
        of city ``i``, nearest first.
    """
    far = np.array(dist, dtype=float)
    np.fill_diagonal(far, np.inf)
    k = min(k, len(far) - 1)

    return np.argsort(far, axis=1, kind="stable")[:, :k].astype(np.int64)


def _check_distances(D: npt.NDArray[np.float64]) -> None:
    """Reject a distance matrix that the local search cannot work on.

    Raises:
        ValueError: If ``D`` is not square or holds NaN.
    """
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("A distance matrix must be square.")

    if np.isnan(D).any():
        raise ValueError("A distance matrix must not hold NaN.")


def improve_tours(
    tours: npt.ArrayLike,
    dist: npt.ArrayLike,
    near: npt.ArrayLike | None = None,
    *,
    symmetric: bool | None = None,
) -> npt.NDArray[np.float64]:
    """Run the 2-opt and Or-opt local search on a block of tours.

    Args:
        tours: ``(pop, n)`` block of tours, each a permutation of ``0 .. n-1``.
            A single tour is accepted as a ``(1, n)`` block.
        dist: ``(n, n)`` distance matrix, symmetric or not. ``inf`` marks a
            forbidden edge.
        near: ``(n, k)`` nearest neighbours, from `neighbours`. The default
            uses the 10 nearest cities of each city.
        symmetric: ``np.array_equal(dist, dist.T)``, to compute it once when
            calling repeatedly. The default computes it. A wrong ``True`` can
            keep the search from ending.

    Returns:
        A ``(pop, n)`` float block of locally optimal tours. The input is not
        changed. Each tour is no longer than the one it came from.

    Raises:
        ValueError: If ``dist`` is not square or holds NaN, or a row of
            ``tours`` is not a permutation of ``0 .. n-1``.
    """
    D = np.asarray(dist, dtype=float)
    _check_distances(D)
    rows = np.atleast_2d(np.asarray(tours, dtype=float))
    n = len(D)

    # The kernel indexes with these values without bounds checks.
    if (
        rows.ndim != 2
        or rows.shape[1] != n
        or np.any(np.sort(rows, axis=1) != np.arange(n))
    ):
        raise ValueError(f"Every tour must be a permutation of 0..{n - 1}.")

    if near is None:
        near = neighbours(D)
    else:
        near = np.asarray(near)
        # The compiled search indexes with these ids without a bounds check.
        if (
            near.ndim != 2
            or len(near) != len(D)
            or ((near < 0) | (near >= len(D))).any()
        ):
            raise ValueError("near must be (n, k) city numbers, as from neighbours().")
    if symmetric is None:
        symmetric = np.array_equal(D, D.T)

    better: npt.NDArray[np.float64] = improve_all(
        rows, D, np.asarray(near, dtype=np.int64), int(symmetric)
    )

    return better


__all__ = ["improve_tours", "neighbours"]
