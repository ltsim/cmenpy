"""Iterating `pop.idx` follows row order; `pop.sort` follows fitness (issue #44)."""

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.kernel import KernelBuffer, KernelSize
from cmenpy.target import TargetFunction

BOUNDS = cm.Bounds([(-1, 1)])


@pytest.mark.parametrize("sense, ranked", [("min", [1, 2, 0]), ("max", [0, 2, 1])])
def test_iteration_is_row_order_and_sort_is_fitness_order(sense, ranked) -> None:
    target = TargetFunction(lambda x: float(x[0]), BOUNDS, sense=sense)
    pop = cm.PopulationSwarm(KernelBuffer(KernelSize(3), BOUNDS, target, sense))
    pop.compute << np.array([[0.3], [0.1], [0.2]])

    assert list(pop.idx) == [0, 1, 2]
    assert list(pop) == [0, 1, 2]
    assert pop.sort.tolist() == ranked
    assert pop.idx.sort.tolist() == ranked
