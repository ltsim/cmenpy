# Multiobjective runs

Give `sense` one entry per objective and the run is multiobjective. The
objective then returns that many values, and `solve` returns the Pareto front
instead of one best solution. Both model styles work the same way.

```python
import numpy as np
import cmenpy as cm


def two(x):                      # one row -> (m,)
    return np.array([x[0], 1.0 - x[0] + np.sum(x[1:])])


@cm.declare()
def random_search(args, epoch, ctx):
    pop = cm.PopulationSwarm(ctx.buff)
    pop.compute << ctx.bounds.sample(ctx.rng, pop.size)

    for _ in epoch:
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)


result = random_search(seed=1).solve(
    two, [(0.0, 1.0)] * 3, epochs=50, pop_size=40, sense=("min", "min")
)
result.fitness    # (k, 2): the objectives on the front
result.front      # (k, 3): the matching solutions, also result.solution
```

A one-entry `sense` such as `("max",)` is an ordinary single-objective run.

## What the objective returns

| Target | Input | Return |
| ------ | ----- | ------ |
| plain callable | one row `(ndim,)` | `(m,)` |
| `cm.vectorized_target` | a block `(k, ndim)` | `(k, m)` |

Any other shape raises `ValueError`. A target that returns several values while
`sense` is a single word raises `ValueError` too. A row with a NaN objective
counts as unscored and never enters the front. Evaluations are counted as
before, one per row.

## The result

The front is kept in a `cm.multiobjective.ParetoArchive`, fed with every row
the target scores, including rows scored in a `ctx.buff.snapshot`. It holds no
duplicate points and at most as many as the largest population size
(`pop_range`); above that the most crowded point is dropped. In a
[combinatorial space](../spaces.md) the solutions are returned decoded. If
nothing but NaN was scored, the front is empty.

With a mixed `cm.Space`, `result.front` (and `result.solution`) is not one
array but a tuple with one array per part, in the order the parts were declared,
each with `k` rows. The `i`-th point is `tuple(part[i] for part in result.front)`.

## Stopping, records and history

- `MaxEvaluation`, `MaxEpoch`, `MaxTime` and `UserInterrupt` work as before.
- `EpochStagnation` and `MaxPatience` fire when the archive has stopped
  changing, instead of when a best fitness has stopped improving.
- `TargetFitness(value, objective=i)` watches objective `i` (default `0`) and
  compares it with the ideal point. `SpreadFitness` needs a single fitness and
  raises `ValueError`. A `TargetFitness` naming an objective the run does not
  have raises `ValueError` before the first evaluation.
- In every `EpochRecord`, and in `model.report`, `best`, `mean` and `std` are
  NaN. `ideal` holds the best value of each objective so far, in the run's
  units; a row with a NaN objective is not counted. A `cm.Tracker` stores the
  ideal point as `data["best"]`, one value per objective.
- Snapshots of a `cm.Tracker` hold `F` with shape `(pop, m)`.
- In a `cm.Tracker` row, `best_index` is `-1`, and `front_size` is the archive size.
  See [Record a run](../history.md#several-objectives).

See [Pareto ranking](../population/pareto.md) for what the population offers,
and `example/optimizers/nsga2/nsga2_algorithm.py` for NSGA-II on ZDT1.
