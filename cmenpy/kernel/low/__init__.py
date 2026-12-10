"""Low-level allocation helpers for the kernel buffer."""

import numpy as np

from cmenpy.hints import NDArrayType


def init_buffer(
    n_pop: int,
    ndim: int,
    m: int = 1,
) -> NDArrayType:
    """Allocate a ``(n_pop, m + ndim)`` buffer filled with ``NaN``.

    Args:
        n_pop: Number of rows (population capacity).
        ndim: Number of solution dimensions.
        m: Number of objectives; the first ``m`` columns hold fitness.

    Returns:
        The freshly allocated ``NaN`` buffer.
    """
    return np.full((n_pop, m + ndim), np.nan)
