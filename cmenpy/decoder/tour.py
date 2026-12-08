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
                    if D[a, c] + D[b, d] - D[a, b] - D[c, d] < -1e-9:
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
                        if gain - min(forward, backward) <= 1e-9:
                            continue
                        piece = np.empty(seg, np.int64)
                        for s in range(seg):
                            piece[s] = t[(first + s) % n]
                        if backward < forward:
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


def improve_tours(
    tours: npt.ArrayLike,
    dist: npt.ArrayLike,
    near: npt.ArrayLike | None = None,
) -> npt.NDArray[np.float64]:
    """Run the 2-opt and Or-opt local search on a block of tours.

    Args:
        tours: ``(pop, n)`` block of tours, each a permutation of ``0 .. n-1``.
            A single tour is accepted as a ``(1, n)`` block.
        dist: ``(n, n)`` distance matrix, symmetric or not.
        near: ``(n, k)`` nearest neighbours, from `neighbours`. The default
            uses the 10 nearest cities of each city.

    Returns:
        A ``(pop, n)`` float block of locally optimal tours. The input is not
        changed. Each tour is no longer than the one it came from.
    """
    D = np.asarray(dist, dtype=float)
    rows = np.atleast_2d(np.asarray(tours, dtype=float))
    if near is None:
        near = neighbours(D)
    sym = int(np.array_equal(D, D.T))

    better: npt.NDArray[np.float64] = improve_all(
        rows, D, np.asarray(near, dtype=np.int64), sym
    )

    return better


__all__ = ["improve_tours", "neighbours"]
