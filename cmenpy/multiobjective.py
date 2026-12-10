"""Pareto dominance, non-dominated sorting, crowding and an elite archive.

Every function takes objectives as rows of an ``(n, m)`` array and a ``sense``
that says, per objective, whether smaller (``"min"``) or larger (``"max"``) is
better. A single string applies to every objective; a sequence gives one word
per objective. Rows that contain NaN are never non-dominated.

The helpers are pure NumPy and vectorized over the population. The dominance
table they share is ``O(n^2 * m)`` in time and memory, which suits the
populations used by the population-based optimizers in this package.
"""

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Sense = Literal["min", "max"]
SenseLike = Sense | Sequence[Sense]

__all__ = [
    "ParetoArchive",
    "crowding_distance",
    "dominates",
    "non_dominated",
    "non_dominated_sort",
]


def _signs(sense: SenseLike, m: int) -> NDArray[np.float64]:
    """Return ``+1`` for each minimized objective and ``-1`` for each maximized one.

    Args:
        sense: A word for every objective, or one word for all of them.
        m: The number of objectives.

    Returns:
        An array of shape ``(m,)`` that turns every objective into minimization
        when multiplied in.

    Raises:
        ValueError: If a word is not ``"min"`` or ``"max"``, or a sequence has
            a length other than ``m``.
    """
    words = [sense] * m if isinstance(sense, str) else list(sense)
    if len(words) != m:
        raise ValueError(f"sense has {len(words)} entries for {m} objectives")
    signs: list[float] = []
    for word in words:
        if word == "min":
            signs.append(1.0)
        elif word == "max":
            signs.append(-1.0)
        else:
            raise ValueError(f"sense entries must be 'min' or 'max', not {word!r}")
    return np.asarray(signs, dtype=np.float64)


def _signed(F: object, sense: SenseLike) -> NDArray[np.float64]:
    """Return a minimization copy of the ``(n, m)`` objective matrix ``F``."""
    values = np.asarray(F, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"objectives must be a 2-D (n, m) array, not {values.ndim}-D")
    return values * _signs(sense, values.shape[1])


def _dominance(ga: NDArray[np.float64], gb: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return where ``ga`` dominates ``gb``, both already in minimization form.

    NaN compares false everywhere, so a row with NaN neither dominates nor is
    dominated.
    """
    weak = np.all(ga <= gb, axis=-1)
    strict = np.any(ga < gb, axis=-1)
    return np.asarray(weak & strict, dtype=np.bool_)


def dominates(
    a: object, b: object, sense: SenseLike = "min"
) -> bool | NDArray[np.bool_]:
    """Tell whether ``a`` Pareto-dominates ``b``.

    ``a`` dominates ``b`` when it is at least as good in every objective and
    strictly better in at least one. The last axis holds the objectives; the
    leading axes broadcast, so a full table comes from ``F[:, None]`` against
    ``F[None, :]``.

    Args:
        a: Objective vector ``(m,)``, or a broadcastable stack of them.
        b: Objective vector ``(m,)``, or a broadcastable stack of them.
        sense: ``"min"`` or ``"max"`` for every objective, or one word each.

    Returns:
        A plain ``bool`` when both inputs are single vectors, otherwise a
        boolean array with the broadcast leading shape.

    Raises:
        ValueError: If ``sense`` does not match the number of objectives.

    Example:
        >>> import numpy as np
        >>> dominates(np.array([1.0, 1.0]), np.array([2.0, 2.0]))
        True
    """
    values_a = np.asarray(a, dtype=np.float64)
    values_b = np.asarray(b, dtype=np.float64)
    signs = _signs(sense, values_a.shape[-1])
    result = _dominance(values_a * signs, values_b * signs)
    if result.ndim == 0:
        return bool(result)
    return result


def non_dominated(F: object, sense: SenseLike = "min") -> NDArray[np.intp]:
    """Return the indices of the rows that no other row dominates.

    Args:
        F: Objective matrix of shape ``(n, m)``.
        sense: ``"min"`` or ``"max"`` for every objective, or one word each.

    Returns:
        Ascending indices of the non-dominated rows. Rows with NaN are excluded.
        Duplicate points all survive, because none dominates another.

    Raises:
        ValueError: If ``F`` is not 2-D or ``sense`` does not match ``m``.
    """
    G = _signed(F, sense)
    dominated = _dominance(G[:, None, :], G[None, :, :]).any(axis=0)
    clean = ~np.isnan(G).any(axis=1)
    return np.flatnonzero(clean & ~dominated).astype(np.intp)


def non_dominated_sort(F: object, sense: SenseLike = "min") -> NDArray[np.intp]:
    """Rank every row by Pareto front, peeling the fronts off one at a time.

    Front 0 is the non-dominated set, front 1 is what becomes non-dominated
    once front 0 is removed, and so on. Rows with NaN are ranked behind every
    clean row, so their rank is the number of clean fronts (at least 1).

    Args:
        F: Objective matrix of shape ``(n, m)``.
        sense: ``"min"`` or ``"max"`` for every objective, or one word each.

    Returns:
        Front rank per row, as an integer array of shape ``(n,)``. ``0`` is the
        best front.

    Raises:
        ValueError: If ``F`` is not 2-D or ``sense`` does not match ``m``.
    """
    G = _signed(F, sense)
    dominance = _dominance(G[:, None, :], G[None, :, :])
    clean = ~np.isnan(G).any(axis=1)
    ranks = np.full(G.shape[0], -1, dtype=np.intp)
    alive = clean.copy()
    counts = dominance.sum(axis=0, dtype=np.intp)
    rank = 0
    front = np.flatnonzero(alive & (counts == 0))
    while front.size:
        ranks[front] = rank
        alive[front] = False
        counts -= dominance[front].sum(axis=0, dtype=np.intp)
        front = np.flatnonzero(alive & (counts == 0))
        rank += 1
    ranks[~clean] = max(rank, 1)
    return ranks


def crowding_distance(F: object) -> NDArray[np.float64]:
    """Measure how isolated each row is along the front (NSGA-II crowding).

    For every objective the rows are sorted, and each interior row gains the
    normalized gap between its two neighbours. The extreme row of each
    objective gets ``inf`` so it is always kept. An objective whose range is
    zero adds nothing and gives no ``inf``, so identical points score zero.

    Infinite values do not set the scale: the range is taken over the finite
    values, infinities are clipped to it before the gaps are measured, and the
    extreme finite rows get ``inf`` as well as the two sorted ends.

    Args:
        F: Objective matrix of shape ``(n, m)``, without NaN.

    Returns:
        Distance per row, shape ``(n,)``. Larger means less crowded.

    Raises:
        ValueError: If ``F`` is not 2-D.
    """
    values = np.asarray(F, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"objectives must be a 2-D (n, m) array, not {values.ndim}-D")
    n, m = values.shape
    distance = np.zeros(n, dtype=np.float64)
    if n == 0:
        return distance
    for k in range(m):
        order = np.argsort(values[:, k], kind="stable")
        sorted_values = values[order, k]
        if sorted_values[0] == sorted_values[-1]:
            continue
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        low, high = sorted_values[0], sorted_values[-1]
        # The values are sorted, so finite ends mean a finite column.
        if not (math.isfinite(low) and math.isfinite(high)):
            finite = np.flatnonzero(np.isfinite(sorted_values))
            if not finite.size:
                continue
            distance[order[finite[[0, -1]]]] = np.inf
            low, high = sorted_values[finite[0]], sorted_values[finite[-1]]
            if low == high:
                continue
            sorted_values = np.clip(sorted_values, low, high)
        distance[order[1:-1]] += (sorted_values[2:] - sorted_values[:-2]) / (high - low)
    return distance


def _thin(
    G: NDArray[np.float64], survivors: NDArray[np.intp], capacity: int
) -> NDArray[np.intp]:
    """Drop the most crowded rows, one at a time, until ``capacity`` is met.

    Args:
        G: Minimization-form objectives of every candidate row.
        survivors: Indices into ``G`` of the current non-dominated set.
        capacity: Largest number of rows to keep.

    Returns:
        The surviving indices, in their original order.
    """
    kept = survivors
    while kept.size > capacity:
        distance = crowding_distance(G[kept])
        kept = np.delete(kept, int(np.argmin(distance)))
    return kept


class ParetoArchive:
    """An elite set of mutually non-dominated points, with their solutions.

    The archive keeps the non-dominated members of everything offered to it,
    without duplicates. Each member's fitness row (``F``) is stored with its
    solution row (``X``), in the caller's units, so a ``"max"`` objective is
    reported as it was scored. When ``capacity`` is set, the most crowded
    member is dropped until the archive fits.

    Attributes:
        F: Fitness rows of the members, shape ``(size, m)``; a copy.
        X: Solution rows of the members, shape ``(size, ndim)``; a copy.
        size: Number of members.
        changes: Total members ever inserted. It only grows, so comparing it
            with an earlier value tells whether the archive has changed.
    """

    def __init__(
        self,
        m: int,
        ndim: int,
        capacity: int | None = None,
        sense: SenseLike = "min",
    ) -> None:
        """Create an empty archive.

        Args:
            m: Number of objectives.
            ndim: Number of variables in each solution row.
            capacity: Largest number of members kept, or ``None`` for no limit.
            sense: ``"min"`` or ``"max"`` for every objective, or one word each.

        Raises:
            ValueError: If ``capacity`` is below 1, or ``sense`` does not match
                ``m``.
        """
        if capacity is not None and capacity < 1:
            raise ValueError(f"capacity must be at least 1, not {capacity}")
        self._signs = _signs(sense, m)
        self._ndim = ndim
        self._capacity = capacity
        self._F: NDArray[np.float64] = np.empty((0, m), dtype=np.float64)
        self._X: NDArray[np.float64] = np.empty((0, ndim), dtype=np.float64)
        self._changes = 0
        self._admitted: NDArray[np.bool_] = np.zeros(0, dtype=np.bool_)

    @property
    def F(self) -> NDArray[np.float64]:
        """Fitness rows of the members, shape ``(size, m)``."""
        return self._F.copy()

    @property
    def X(self) -> NDArray[np.float64]:
        """Solution rows of the members, shape ``(size, ndim)``."""
        return self._X.copy()

    @property
    def size(self) -> int:
        """Number of members currently in the archive."""
        return int(self._F.shape[0])

    @property
    def admitted(self) -> NDArray[np.bool_]:
        """Which rows of the last `offer` entered and survived, shape ``(k,)``.

        A row counts when it was inserted and was not dropped by the capacity
        thinning of that same offer. A row dominated by, or equal to, a member
        or an earlier row of the offer, or holding NaN, does not count. A row
        that a later row of the same offer dominates does not count either.
        """
        return self._admitted.copy()

    @property
    def changes(self) -> int:
        """Total number of members inserted so far."""
        return self._changes

    def offer(self, F: object, X: object) -> bool:
        """Offer candidate points and keep the non-dominated ones.

        Rows with NaN are ignored. A candidate equal to a member is not added
        again. The archive is updated as a whole, so a candidate that is
        dominated by a member is rejected and a member dominated by a candidate
        is removed.

        Args:
            F: Candidate fitness rows, shape ``(k, m)``.
            X: Candidate solution rows, shape ``(k, ndim)``, aligned with ``F``.

        Returns:
            ``True`` if at least one candidate entered the archive. `admitted`
            tells which ones.

        Raises:
            ValueError: If the shapes of ``F`` or ``X`` do not match the archive.
        """
        m = self._F.shape[1]
        values = np.asarray(F, dtype=np.float64)
        solutions = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != m:
            raise ValueError(f"F must have shape (k, {m}), not {values.shape}")
        if solutions.shape != (values.shape[0], self._ndim):
            raise ValueError(
                f"X must have shape ({values.shape[0]}, {self._ndim}), "
                f"not {solutions.shape}"
            )
        self._admitted = np.zeros(values.shape[0], dtype=np.bool_)
        if values.shape[0] == 1:
            return self._offer_one(values, solutions)
        keep = ~np.isnan(values).any(axis=1)
        if not keep.any():
            return False

        old = self._F.shape[0]
        all_F = np.vstack([self._F, values[keep]])
        all_X = np.vstack([self._X, solutions[keep]])
        front = non_dominated(all_F * self._signs, sense="min")
        # Duplicates share a front; the earliest row (the existing member,
        # when there is one) is the one that stays.
        _, first = np.unique(all_F[front], axis=0, return_index=True)
        survivors = front[np.sort(first)]

        if self._capacity is not None:
            survivors = _thin(all_F * self._signs, survivors, self._capacity)

        entered = survivors[survivors >= old] - old
        self._admitted[np.flatnonzero(keep)[entered]] = True
        inserted = int(entered.size)
        self._F = all_F[survivors]
        self._X = all_X[survivors]
        self._changes += inserted
        return inserted > 0

    def _offer_one(
        self, values: NDArray[np.float64], solutions: NDArray[np.float64]
    ) -> bool:
        """`offer` for one candidate, comparing it with the members only.

        The members are already mutually non-dominated and unique, so there is
        no need to compare them with each other again.
        """
        if np.isnan(values).any():
            return False
        G = self._F * self._signs
        g = values * self._signs
        if (G <= g).all(axis=1).any():  # dominated by, or equal to, a member
            return False

        stays = ~(g <= G).all(axis=1)
        all_F = np.vstack([self._F[stays], values])
        all_X = np.vstack([self._X[stays], solutions])
        survivors = np.arange(all_F.shape[0])

        if self._capacity is not None and survivors.size > self._capacity:
            survivors = _thin(all_F * self._signs, survivors, self._capacity)

        # The candidate is the last row; thinning keeps the order.
        inserted = int(survivors[-1] == all_F.shape[0] - 1)
        self._admitted[0] = bool(inserted)
        self._F = all_F[survivors]
        self._X = all_X[survivors]
        self._changes += inserted
        return inserted > 0
