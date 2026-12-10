"""The hello-world examples keep their population (issue #45)."""

import contextlib
import io
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("opfunu")

from opfunu.name_based import Ackley01

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example"))

from hello_world_v1 import my_algorithm
from hello_world_v2 import MyAlgorithm

POP_SIZE = 15
# Both examples start with 15 individuals and may only remove one when the best
# improves, which gets rarer as the run goes on. Losing half is a collapse.
LOWEST = POP_SIZE // 2

SEEDS = [1, 2, 3]  # 1 is the seed of v2's `__main__` block


def smallest_population(model, ndim, epochs, max_pop):
    f = Ackley01(ndim=ndim)

    # v2 prints its kernel demo.
    with contextlib.redirect_stdout(io.StringIO()):
        model.solve(f.evaluate, f.bounds, epochs, POP_SIZE, (1, max_pop), debug=True)

    # Removed rows are NaN, so the scored rows are the live individuals.
    return min(int(np.sum(~np.isnan(h.all[:, 0]))) for h in model.tracker)


# The settings below are those of each example's `__main__` block.
@pytest.mark.filterwarnings(
    "ignore:`debug=True`:DeprecationWarning",
    "ignore:`model.tracker`:DeprecationWarning",
)
@pytest.mark.parametrize("seed", SEEDS)
def test_hello_world_v1_population_does_not_collapse(seed) -> None:
    model = my_algorithm(x=1, seed=seed)

    assert smallest_population(model, 3, 150, 25) >= LOWEST


@pytest.mark.filterwarnings(
    "ignore:`debug=True`:DeprecationWarning",
    "ignore:`model.tracker`:DeprecationWarning",
)
@pytest.mark.parametrize("seed", SEEDS)
def test_hello_world_v2_population_does_not_collapse(seed) -> None:
    model = MyAlgorithm(a=3, b=2, seed=seed)

    assert smallest_population(model, 2, 1500, 20) >= LOWEST
