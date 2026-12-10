# Examples

`example/` holds runnable algorithms and demos. It is excluded from the
built wheel. Every optimizer solves a reference test function from
[`opfunu-core`](https://github.com/ltsim/opfunu-core), and
`engineering_demo.py` solves a constrained problem from
[`enoppy-core`](https://github.com/ltsim/enoppy-core) — install both with:

```bash
uv sync --extra dev --extra docs --extra benchmarks
```

Optimizer implementations are grouped by algorithm family under
`example/optimizers/`; files that demonstrate the API itself stay at the top
level.

## Getting started

| File | Shows |
| ---- | ----- |
| `hello_world_v1.py` | `@cm.declare` function style |
| `hello_world_v2.py` | `@cm.template` class style + `@cm.vectorize` / `@cm.precompile` kernels |
| `operator_module.py` | `@cm.module` Operator Modules + `cm.Constant`, reused across two models |
| `reduce_demo.py` | `@cm.reduce` with annotation-inferred layout |
| `engineering_demo.py` | constrained engineering problem via `enoppy-core` |
| `tracker_metrics.py` | `cm.Tracker` with custom metrics, a hook, a Pareto front and an npz file ([Record a run](history.md)); numpy only |

## Combinatorial problems

`example/combinatorial/` uses the [combinatorial spaces](spaces.md). `tsp.py`
reuses the Differential Evolution example, so it needs the benchmark extra
too.

| File | Shows |
| ---- | ----- |
| `moves.py` | `@cm.module` operators: OX crossover, 2-opt, bit flip, selection |
| `tsp.py` | travelling salesman with random-keys DE and with a native GA + 2-opt |
| `knapsack.py` | 0/1 knapsack with a repairing space, checked against the optimum |
| `cvrp.py` | capacitated vehicle routing: a giant tour split into routes by its decoder, with a GA and DE |
| `jobshop.py` | job shop scheduling: an operation-based permutation decoded into feasible schedules, with a GA and DE |
| `local_search.py` | an iterated local search over native `cm.permutations`, which runs the package's parallel 2-opt + Or-opt (`improve_tours`) |
| `tsplib_demo.py` | solves a TSPLIB file read with [tsp-core](problems/travel.md), which no extra installs |
| `reuse_demo.py` | the PSO and GWO examples on [discrete problems](problems/reuse.md): tours, flow shop, knapsack, choose k of n and integers (needs the benchmark extra) |

## Images

`example/images/` poses image problems as optimizations; NumPy only, with
matplotlib optional for a figure. See [Image examples](images.md) for the
measured results and their limits.

| File | Shows |
| ---- | ----- |
| `images/otsu_thresholding.py` | multilevel Otsu thresholds with Differential Evolution and an NSGA-II front, checked against an exact dynamic program |
| `images/circle_approximation.py` | an image redrawn with translucent circles, added greedily, one Differential Evolution run each |
| `images/color_quantization.py` | a palette found by Differential Evolution with Lloyd steps, against k-means and plain DE |

## Optimizers

Each directory under `example/optimizers/` collects the implementations of one
well-known optimizer.

### `de/` — Differential Evolution

| File | Algorithm |
| ---- | --------- |
| `de/de_algorithm.py` | Differential Evolution (jDE-style self-adaptive) |
| `de/jade_algorithm.py` | JADE with external archive |
| `de/lshade_algorithm.py` | LSHADE with success-history adaptation + linear population-size reduction |

### `gwo/` — Grey Wolf Optimizer

| File | Algorithm |
| ---- | --------- |
| `gwo/gwo_algorithm.py` | Grey Wolf Optimizer (pure Python reference) |
| `gwo/gwo_algorithm_vectorized.py` | GWO with numba kernels (`GreyWolfOptimizer(parallel=True)`) |

### One-file families

| Directory | File | Algorithm |
| --------- | ---- | --------- |
| `pso/` | `pso/pso_algorithm.py` | Particle Swarm Optimization |
| `ga/` | `ga/ga_algorithm.py` | Real-coded Genetic Algorithm (self-adaptive, elitist) |
| `sa/` | `sa/sa_algorithm.py` | Simulated Annealing as a population of chains |
| `rs/` | `rs/random_search.py` | Adaptive Random Search (Luus–Jaakola style) |
| `nsga2/` | `nsga2/nsga2_algorithm.py` | NSGA-II for [multiobjective runs](target/multiobjective.md), on ZDT1 (NumPy only) |

Every single-objective one solves an [`opfunu-core`](https://github.com/ltsim/opfunu-core)
function through the `f.evaluate` / `f.bounds` pattern described in
[Test functions](benchmarks.md).

Run any of them from the repo root, e.g.:

```bash
.venv/bin/python example/reduce_demo.py
.venv/bin/python example/hello_world_v1.py
.venv/bin/python example/optimizers/de/jade_algorithm.py
```
