# Reusing continuous optimizers

An optimizer written for continuous problems, such as Particle Swarm (PSO) or
Grey Wolf (GWO), can search discrete problems **without editing it**. It keeps
moving numbers between 0 and 1; the **space** turns them into solutions. You
choose three things:

1. the space, passed as `solve(space=...)`;
2. the algorithm's own parameters;
3. `epochs` and `pop_size`.

```python
# Run from the repository root. Needs Numba and the `benchmarks` extra.
import sys

import numpy as np

sys.path[:0] = ["example/combinatorial", "example/optimizers/pso"]

from pso_algorithm import ParticleSwarmOptimization
from reuse_spaces import ChooseSpace

rng = np.random.default_rng(0)
sites, customers = rng.random((100, 2)), rng.random((300, 2))
dist = np.linalg.norm(customers[:, None] - sites[None], axis=2)


def total_distance(bits):  # open 8 of the 100 sites
    return dist[:, bits == 1].min(1).sum()


model = ParticleSwarmOptimization(seed=1, w=0.72, c1=2.5, c2=0.5)
best, bits = model.solve(
    total_distance, space=ChooseSpace(100, 8), epochs=300, pop_size=40
)
```

`example/combinatorial/reuse_demo.py` runs both algorithms on one instance of
each problem type.

## Which space

| Problem | Space | PSO parameters |
| ------- | ----- | -------------- |
| Schedules | `cm.permutations(n)` | `c1=2.5, c2=0.5` |
| Assignments | `cm.permutations(n)` | default |
| Knapsack | `CapacitySpace(weights, values, capacity)` | `c1=2.5, c2=0.5` |
| Choose k of n | `ChooseSpace(n, k)` | `c1=2.5, c2=0.5` |
| Integers | `cm.integers(low, up, n_vars)` | `c1=2.5, c2=0.5` |
| Tours | `TourSpace(dist)` | any, see below |

`cm.permutations` and `cm.integers` are part of cmenpy. The other three are in
`example/combinatorial/reuse_spaces.py`.

`c1` pulls a particle towards its own best solution and `c2` towards the best of
the swarm. The default is `1.49` for both. On discrete problems, favouring `c1`
usually helped, probably because the swarm collapses onto one solution later.
GWO has no parameters of its own: only `epochs` and `pop_size`. In these runs it
beat random solutions on every problem, often only slightly, and was behind
tuned PSO on every one.

## Is it any good?

Averages over 5 instances and 3 seeds. Random, PSO, GWO and the two simple
searches score the same number of solutions; greedy and the integer case need
far fewer.

| Problem | Random | PSO default | PSO `c1=2.5, c2=0.5` | GWO | Simple method |
| ------- | ------ | ----------- | -------------------- | --- | ------------- |
| Flow shop, 20 jobs (lower is better) | 1320 | 1285 | 1270 | 1292 | 1268, insertion search |
| Quadratic assignment, 20 facilities (lower is better) | 8499 | 8282 | 8409 | 8442 | 8097, swap search |
| Knapsack, 100 items (higher is better) | 3623 | 3734 | 3820 | 3661 | 3825, greedy |
| Choose 8 of 100 (lower is better) | 43.1 | 41.6 | 40.7 | 41.1 | 42.2, greedy |
| 30 integers, distance to a target (lower is better) | 61 | 13.1 | 1.5 | 12.8 | 0, solvable by hand |

- Tuned PSO beat random and its own default on the flow shop, knapsack, subset
  and integer problems. It roughly matched a simple method on the first two and
  beat greedy when choosing 8 of 100.
- On assignment the tuned setting was **worse** than the default, and a plain
  swap search beat both.
- The setting was picked on other instances of the flow shop, knapsack and
  integer problems. Check it on yours.
- Vehicle routing and order constraints were not measured.

## Tours are different

With plain `cm.permutations`, PSO and GWO produce tours far longer than a greedy
rule. `TourSpace` fixes the quality by running a local search on every candidate
before it is scored. The catch is that **the local search then does the work**:
replacing the algorithm with fresh random numbers does as well.

Percent above the optimum, same time for every method, 5 seeds:

| Instance | PSO | GWO | Random numbers | Iterated local search |
| -------- | --- | --- | -------------- | --------------------- |
| kroA100 | 0.00 | 0.00 | 0.00 | 0.00 |
| pcb442 | 1.30 | 1.52 | 1.38 | 0.29 |
| pr1002 | 3.25 | 3.31 | 3.16 | 0.74 |

Use `TourSpace` when you need an existing optimizer to run on tours. For the
best tours, use the [iterated local search](travel.md).

## Limits

- PSO and GWO take the limits of the **first** variable for all of them. With
  `cm.integers`, give every variable the same limits and rescale inside the
  objective if they differ.
- With plain `cm.permutations`, equal keys are ordered by item number, and
  clipping creates many equal keys. Shuffle the item order before comparing
  methods.
- Calling a model rebinds the same object
  ([#41](https://github.com/ltsim/cmenpy/issues/41)). When comparing settings,
  build each model right before its run.
