"""Iterated local search for tours, one thread per tour.

``improve`` runs 2-opt and Or-opt moves limited to each city's nearest
neighbours. It scores a move by the distance it changes, so that work does not
show in the evaluation count. Asymmetric matrices use Or-opt only, because
reversing a segment would change its length.
"""

import time

import numpy as np

import cmenpy as cm
from cmenpy import prange


def _improve(row, D, near, sym):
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


# A ``cm.precompile`` kernel can call another one; this helper is still compiled
# with ``numba.njit`` directly until the local search moves into the package.
if cm.HAS_NUMBA:
    import numba

    _improve = numba.njit(_improve)


# Keep the loop body a single call: Numba can hang when ``parallel=True``
# has to analyze a very large body.
@cm.precompile(parallel=True)
def improve_all(
    tours: "Array[float, 2]",
    D: "Array[float, 2]",
    near: "Array[int, 2]",
    sym: "Scalar[int]",
):
    out = np.empty(tours.shape)
    for r in prange(tours.shape[0]):
        out[r] = _improve(tours[r], D, near, sym)

    return out


def neighbours(D, k=10):
    """The ``k`` nearest other cities of every city."""
    far = np.array(D, dtype=float)
    np.fill_diagonal(far, np.inf)
    k = min(k, len(D) - 1)

    return np.argsort(far, axis=1, kind="stable")[:, :k].astype(np.int64)


def improve(tours, D):
    """Run the local search on a ``(pop, n)`` block of tours."""
    D = np.asarray(D, dtype=float)
    sym = int(np.array_equal(D, D.T))

    return improve_all(np.asarray(tours, dtype=float), D, neighbours(D), sym)


def nearest_neighbour(D, start):
    """Build a tour by always going to the closest city not yet visited."""
    left = np.ones(len(D), dtype=bool)
    tour = np.empty(len(D))
    city = start

    for i in range(len(D)):
        tour[i] = city
        left[city] = False
        city = int(np.argmin(np.where(left, D[city], np.inf)))

    return tour


def double_bridge(tours, rng, span=50):
    """Swap two neighbouring segments of each tour, to escape a local optimum."""
    n = tours.shape[1]
    width = max(2, min(span, n // 3))
    out = np.empty_like(tours)

    for i, tour in enumerate(tours):
        a, b = rng.integers(1, width, 2)
        row = np.roll(tour, rng.integers(n))
        row[1 : 1 + a + b] = np.concatenate([row[1 + a : 1 + a + b], row[1 : 1 + a]])
        out[i] = row

    return out


def solve_tsp(dist, *, seed=1, epochs=200, pop_size=16, seconds=None):
    """Iterated local search over ``pop_size`` independent tours.

    Args:
        dist: ``(n, n)`` distance matrix, symmetric or not.
        seed: Seed of the run.
        epochs: Maximum number of perturb-and-improve rounds.
        pop_size: Number of tours searched in parallel.
        seconds: Optional wall-clock budget.

    Returns:
        The best length and tour found.
    """
    D = np.asarray(dist, dtype=float)
    near = neighbours(D)
    sym = int(np.array_equal(D, D.T))
    deadline = None if seconds is None else time.perf_counter() + seconds

    @cm.vectorized_target
    def lengths(tours):
        return D[tours, np.roll(tours, -1, 1)].sum(1)

    # Function style, because only it can stop the run on a time budget.
    @cm.declare()
    def iterated_local_search(args, epoch, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        starts = ctx.rng.integers(0, len(D), pop.size)
        tours = np.array([nearest_neighbour(D, int(s)) for s in starts])
        pop.compute << improve_all(tours, D, near, sym)

        for _ in epoch:
            if deadline is not None and time.perf_counter() > deadline:
                break

            kicked = double_bridge(pop.X[:], ctx.rng)
            trial.compute << improve_all(kicked, D, near, sym)

            better = cm.is_best((trial.F, pop.F), ctx.sense)
            pop.assign[better] << trial.access[better]

    return iterated_local_search(seed=seed).solve(
        lengths,
        space=cm.permutations(len(D), mode="native"),
        epochs=epochs,
        pop_size=pop_size,
    )


if __name__ == "__main__":
    cities = np.random.default_rng(0).random((200, 2))
    dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)
    start = nearest_neighbour(dist, 0).astype(int)

    print(f"nearest neighbour    : {dist[start, np.roll(start, -1)].sum():.4f}")
    print(f"iterated local search: {solve_tsp(dist)[0]:.4f}")
