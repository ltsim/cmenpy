# Travel and routing

## Travelling salesman

Visit every city once and return, with the shortest total distance. A solution
is a permutation, and the objective can score a whole population at once:

```python
import numpy as np
import cmenpy as cm

cities = np.random.default_rng(0).random((100, 2))
dist = np.linalg.norm(cities[:, None] - cities[None], axis=2)


@cm.vectorized_target
def length(tours):  # (pop, n) integer array
    return dist[tours, np.roll(tours, -1, 1)].sum(1)
```

What makes the difference is a **local search**: small changes to a tour,
applied while they shorten it.

- **2-opt** replaces two edges by reversing the path between them.
- **Or-opt** moves a run of one to three cities elsewhere.

cmenpy ships one: `cmenpy.decoder.tour.improve_tours` improves a block of tours,
one thread per tour when numba is compiled, and `cm.tours(dist)` runs it on
every candidate before it is scored. `example/combinatorial/local_search.py`
builds an iterated local search on top of it:

```bash
python example/combinatorial/local_search.py
```

## Avoid random keys with a plain continuous optimizer

In `mode="keys"` a continuous optimizer moves numbers whose sort order is the
tour. A small change of one number can move a city across the whole tour. In
our runs, from 100 cities up this did far worse than a greedy rule.

Equal keys used to be ordered by city number, so clipping to the bounds pulled
tours towards the order of the input file. `cm.permutations` now breaks ties
with a fixed pseudo-random order of the cities, so the input order no longer
helps (issue [#52](https://github.com/ltsim/cmenpy/issues/52)). The results
below were measured before this change.

To run an existing optimizer on tours anyway, see
[Reusing continuous optimizers](reuse.md).

## Measured results

Percent above the known optimum on TSPLIB instances (lower is better). Averages
of 5 seeds on one 16-core machine, with fixed time limits and city numbers
shuffled. They come from a separate benchmark script that uses the same moves
as `improve_tours` and is not part of the repository.

| Cities | Time | Greedy | Iterated local search | Genetic + local search | Random keys + DE |
| ------ | ---- | ------ | --------------------- | ---------------------- | ---------------- |
| 100 | 2 s | 32.1 | 0.00 | 0.00 | 89 |
| 442 | 5 s | 27.8 | 0.19 | 0.28 | 785 |
| 1002 | 10 s | 26.6 | 0.76 | 0.50 | 1747 |
| 2392 | 24 s | 23.4 | 1.50 | 0.76 | 3166 |

"Greedy" always goes to the nearest unvisited city. The DE was not tuned for
tours, so this does not rule out every method based on random keys. No dedicated
solver was run, so these numbers do not compare cmenpy with one.

## TSPLIB files

[tsp-core](https://github.com/ltsim/tsp-core) reads TSPLIB files. It is not on
PyPI, and the instance files stay in its repository:

```bash
pip install git+https://github.com/ltsim/tsp-core
git clone https://github.com/ltsim/tsp-core
python example/combinatorial/tsplib_demo.py tsp-core/archives/problems/tsp/kroA100.tsp
```

On that 16-core machine, the last command reached the known optimum of
`kroA100`, 21282, within its default 10 seconds.

:::{warning}
Do not assume that nodes are numbered from 1. In tsp-core 0.8.1, files that give
a distance matrix and no coordinates are numbered from 0, while their tour files
start at 1. Scoring such a tour can raise an error or silently return a wrong
length. Take the node numbers from `get_nodes()`.
:::

## One-way distances

When going from `a` to `b` costs something else than returning (the
*asymmetric* problem), the objective above stays the same. Reversing part of a
tour changes its length, so use Or-opt and not plain 2-opt.
`improve_tours` does this by itself.

## Order constraints

When some stops must come before others, repair each order in the space. Here
a valid order is left unchanged, as `correct` requires:

```python
import numpy as np
import cmenpy as cm


class Precedence(cm.Permutations):
    def __init__(self, n, before):  # before[a, b]: a must come before b
        super().__init__(n, mode="native")
        self.before = before

    def correct(self, x):
        rows = super().correct(x)
        block = np.atleast_2d(rows)

        for row in block:
            waiting, done = list(row.astype(int)), []
            while waiting:
                stop = next(s for s in waiting if not self.before[waiting, s].any())
                waiting.remove(stop)
                done.append(stop)
            row[:] = done

        return block.reshape(rows.shape)


before = np.zeros((6, 6), dtype=bool)
before[4, 1] = before[1, 0] = True  # 4, then 1, then 0
space = Precedence(6, before)
```

The rules must not contradict each other.

## Several vehicles

With vehicles of limited capacity, search one order of all customers and let
the objective cut it into routes:

```python
import numpy as np
import cmenpy as cm

rng = np.random.default_rng(0)
points = rng.random((13, 2))  # row 0 is the depot
dist = np.linalg.norm(points[:, None] - points[None], axis=2)
demand = rng.integers(1, 10, 12)
capacity = 20


def total_distance(order):  # a permutation of the 12 customers
    total, load, here = 0.0, 0, 0

    for customer in order:
        stop = customer + 1
        if load + demand[customer] > capacity:  # go home, start a new route
            total += dist[here, 0]
            load, here = 0, 0
        total += dist[here, stop]
        load, here = load + demand[customer], stop

    return total + dist[here, 0]


space = cm.permutations(len(demand), mode="native")
```

This cut is the simplest one: it fills each vehicle before starting the next.
Choosing the cut points by dynamic programming gives better routes for the same
order.
