"""The broken `pop.swap` operator is gone (issue #43)."""

import cmenpy as cm
from cmenpy.population import operations


def test_population_has_no_swap() -> None:
    assert not hasattr(cm.PopulationSwarm, "swap")


def test_swap_operation_is_not_exported() -> None:
    assert not hasattr(operations, "SwapOperation")
    assert not hasattr(cm, "SwapOperation")
