# Subsets and allocation

Here the question is *which* and *how many*, not *in what order*.

| Problem | Space | Handling the rule |
| ------- | ----- | ----------------- |
| Knapsack: take the most value within a weight limit | `cm.binaries` | repair: drop items until it fits |
| Choose exactly k of n (sites, features) | `cm.binaries` | repair to k ones |
| Set cover: the cheapest sets that cover everything | `cm.binaries` | add sets until covered, or add a penalty |
| Integer allocation: how many of each resource | `cm.integers` | repair or penalty for the budget |

## Repair or penalty

- **Repair** changes an invalid candidate into a valid one, by overriding
  `correct`. Every scored solution is valid. It must leave a valid solution
  unchanged and give the same result every time. Do not let it favour items by
  their position in the input; a fixed random priority avoids that.
- **Penalty** scores the invalid candidate and makes it worse in proportion to
  how much it breaks the rule. Easier to write, but check that the final answer
  is valid.

The knapsack repair is shown in [Combinatorial problems](../spaces.md).
`cm.knapsack` is the ready-made space, and `example/combinatorial/knapsack.py`
is a complete solver built on it, checked against the exact optimum.

## Choose k of n

Open `k` sites so that customers are as close as possible to one of them.

```python
from itertools import combinations

import numpy as np
import cmenpy as cm

rng = np.random.default_rng(0)
sites, customers = rng.random((20, 2)), rng.random((100, 2))
dist = np.linalg.norm(customers[:, None] - sites[None], axis=2)
K = 4


def total_distance(bits):
    return dist[:, bits == 1].min(1).sum()


class ExactlyK(cm.Binaries):
    """Bit vectors with exactly K ones."""

    def __init__(self, n):
        super().__init__(n, mode="native")
        # A fixed random order decides what to add or drop.
        self.priority = np.random.default_rng(1).random(n)

    def correct(self, x):
        bits = super().correct(x)
        rows = np.atleast_2d(bits)
        keep = np.argsort(rows + 0.5 * self.priority, axis=1)[:, -K:]
        fixed = np.zeros_like(rows)
        np.put_along_axis(fixed, keep, 1, axis=1)

        return fixed.reshape(bits.shape)


@cm.template
class SwapSearch:
    """Close one site, open another, keep the change unless it is worse."""

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        rows = pop.X[:].copy()

        for row in rows:
            row[ctx.rng.choice(np.flatnonzero(row == 1))] = 0
            row[ctx.rng.choice(np.flatnonzero(row == 0))] = 1

        trial.compute << rows
        keep = trial.F[:] <= pop.F[:]
        pop.assign[keep] << trial.access[keep]


best, bits = SwapSearch(seed=1).solve(
    total_distance, space=ExactlyK(len(sites)), epochs=100, pop_size=10
)

# 4845 subsets: small enough to check every one.
exact = min(
    total_distance(np.isin(np.arange(len(sites)), pick).astype(int))
    for pick in combinations(range(len(sites)), K)
)
print(best, exact)
```

This instance is small enough that the exhaustive check is the better method.
It is there to show that the search reaches the right answer before you use it
on a size where checking everything is impossible.
