# Pareto ranking

In a [multiobjective run](../target/multiobjective.md) the buffer is
`(pop_size, m + ndim)`: the first `m` columns are the objectives.

| Read | Shape |
| ---- | ----- |
| `pop.F`, `ctx.buff.fitness` | `(pop, m)` |
| `pop.X`, `ctx.buff.solutions` | `(pop, ndim)` |
| `pop.access` | `(pop, m + ndim)` |
| `ctx.buff.m` | the number of objectives |
| `ctx.sense` | a tuple, one word per objective |

No row is "the best", so `pop.best`, `pop.worst`, `pop.sort` and the same
lookups on `pop.idx` raise `ValueError`. So do `cm.is_best`, `cm.is_worst`,
`cm.best_index` and `cm.worst_index` on a 2-D array of several columns, or with
a tuple `sense`. Rank with:

```python
pop.front        # row indices of the non-dominated active rows
pop.pareto       # the same
pop.crowding     # crowding distance of each active row, in row order
```

`pop.crowding` measures all scored active rows together and gives `0` to a row
with a NaN objective. NSGA-II measures crowding front by front; use the
functions of `cmenpy.multiobjective` for that:

```python
from cmenpy.multiobjective import crowding_distance, non_dominated_sort

rank = non_dominated_sort(~pop.F, ctx.sense)       # 0 is the best front
crowd = crowding_distance((~pop.F)[rank == 0])
```

## Keeping the survivors

Score offspring in a snapshot, then write whole rows back with `pop.assign`, so
no row is scored twice:

```python
trial = cm.PopulationSwarm(ctx.buff.snapshot)
trial.compute << children

rows = np.vstack([~pop.access, ~trial.access])
order = ...                       # rank the rows[:, : ctx.buff.m]
pop.assign << rows[order[: pop.size]]
```

`pop.assign <<` writes the whole buffer, so this needs a fixed population size.
The complete algorithm is `example/optimizers/nsga2/nsga2_algorithm.py`.
