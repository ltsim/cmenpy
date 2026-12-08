# Combinatorial problems

Tours, schedules, subsets and other discrete problems are searched by passing
a **space** to `solve` instead of bounds. To decide whether a metaheuristic
suits your problem and how to model it, see
[Choosing problems for metaheuristics](problems/index.md).

```python
import numpy as np
import cmenpy as cm

cities = np.random.default_rng(0).random((30, 2))
dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)


def length(tour):  # tour: a permutation of 0..29
    return dist[tour, np.roll(tour, -1)].sum()


@cm.template
class Shuffle:
    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        trial.compute << ctx.space.generate(ctx.rng, pop.size)

        better = cm.is_best((trial.F, pop.F), ctx.sense)
        pop.assign[better] << trial.access[better]


best, tour = Shuffle(seed=1).solve(
    length,
    space=cm.permutations(len(cities), mode="native"),
    epochs=100,
    pop_size=40,
)
```

The objective receives the decoded solution, an integer array, and `solve`
returns the best one in the same form. Each individual still costs exactly one
evaluation.

## Spaces

| Space | Solutions |
| ----- | --------- |
| `cm.permutations(n)` | orderings of `0 .. n-1` |
| `cm.binaries(n)` | `n` values, each 0 or 1 |
| `cm.integers(low, up, n_vars)` | integers from `low` to `up`, both included |
| `cm.tours(dist)` | tours of the cities of `dist`, each improved by a 2-opt and Or-opt local search before it is scored |
| `cm.knapsack(weights, values, capacity)` | bit vectors whose weight fits `capacity`; the least valuable per weight are dropped |
| `cm.choose(n, k)` | bit vectors of `n` bits with exactly `k` ones, `1 <= k <= n` |

The last three are the classes `cm.Tours`, `cm.Knapsack` and `cm.Choose`, and
they work in both modes. `cm.tours` is the one that calls a compiled local
search (`cmenpy.decoder.tour.improve_tours`).

## Two modes

Rows in the population are always floats. The `mode` decides what they hold.

- **`"keys"`** (default): rows are continuous and only decoded when scored, so
  an optimizer written for continuous problems works unchanged. Permutations
  use *random keys*: the solution is the order that sorts the row. Equal keys
  are not ordered by item number: they follow a fixed pseudo-random order of
  the items that depends only on `n`, so the result is reproducible.
- **`"native"`**: rows hold the permutation, bits or integers themselves, so
  moves such as 2-opt or bit flips act on the solution directly. Invalid rows
  are repaired before they are scored, and the repaired row is stored.

`ctx.bounds.lows` and `ups` hold the limits of every stored variable, and
`ctx.bounds.sample` and `clip` respect them. `ctx.bounds.low` and `up` describe
the first variable only.

## In the model

`ctx.space` is the space of the run (`None` for a run with `bounds`), and
`ctx.bounds` holds the limits of its rows.

- `ctx.space.generate(ctx.rng, size)` samples rows of the space. A `correct`
  you override is applied when they are scored, not here.
- `ctx.space.decode(row)` and `ctx.space.encode(solution)` convert between
  rows and solutions.
- `ctx.target(row)` and `ctx.target.best` work with rows, not decoded
  solutions.
- `pop.assign` stores rows as given, without repair.

## Constraints

Override `correct` to enforce a rule of the problem. What it returns is scored
and stored. It must be idempotent (correcting twice changes nothing). It runs
once per row written through the population buffer (`pop.compute`, `pop.insert`)
and once per direct call to the target (`ctx.target(x)`,
`ctx.target.evaluate_matrix`), so keep it vectorized.

The example below needs `mode="native"`, where `super().correct` returns bits.
In `"keys"` mode it returns the continuous row, which you would have to
threshold yourself.

```python
import numpy as np
import cmenpy as cm

weights = np.array([5, 8, 3, 6, 2])
capacity = 12


class Knapsack(cm.Binaries):
    def correct(self, x):
        bits = super().correct(x)
        rows = np.atleast_2d(bits)
        rows *= np.cumsum(rows * weights, axis=1) <= capacity

        return rows.reshape(bits.shape)


space = Knapsack(len(weights), mode="native")
```

`cm.knapsack(weights, values, capacity)` is a ready-made version of this idea,
which drops the items with the least value per weight first.

## Things to watch

- A kernel annotated `cm.Array[int, 1]` truncates `2.9999` to `2`. Use
  `ctx.space.decode`, not a cast.
- A local search that scores a move by the distance it changes does not call
  the objective, so that work is missing from the evaluation count.

Complete examples, with a genetic algorithm for tours and one for the
knapsack problem, are in `example/combinatorial/`.
