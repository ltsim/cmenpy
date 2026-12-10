# Changelog

All notable changes to **cmenpy** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses calendar versioning (`YYYYxN`): the year, a release
channel (`a` = alpha, `b` = beta), and an increment within that channel.

The `Unreleased` section collects changes targeting the next release. See the
[Roadmap](https://github.com/ltsim/cmenpy/blob/main/ROADMAP.md) for the scope
and ordering of that work.

## [Unreleased]

Targeted at **2026b2** (tracked in the
[roadmap](https://github.com/ltsim/cmenpy/blob/main/ROADMAP.md)).

### Highlights

- Run tracking in one object: `cm.Tracker` records a run with custom metrics,
  hooks and optional files. Issues [#35](https://github.com/ltsim/cmenpy/issues/35)
  and [#57](https://github.com/ltsim/cmenpy/issues/57); see
  [Record a run](https://ltsim.github.io/cmenpy/history/).
- Stopping rules and multiobjective runs: composable terminators, and
  `sense=("min", "min")` returns a Pareto front.
- Combinatorial search spaces (`solve(space=...)`) for permutations, bit
  vectors, integers, categories and their mixes.

### Migration notes

Changes from the released 2026b1 that code may need to adapt to.

- **Scores and budgets.** `solve` returns the best solution scored during the
  run, not the best row left in the population. Re-check `MaxEvaluation`
  budgets: every way `pop.compute` selects rows now charges one evaluation per
  individual, so row-index selections cost less than before.
- **Senses.** `sense="max"` now maximizes, and a misspelled `sense` raises
  `ValueError`. Re-check models that used `sense="max"` in 2026b1.
- **Objectives.** A single-objective target that returns several values now
  raises `ValueError`.
- **Models.** Calling a model returns a new bound model and leaves the original
  unchanged: keep the returned model (`M(k=3)` no longer changes `M`).
  `@cm.declare(...)` takes no positional field values; write `@cm.declare()`.
- **Seed and timing.** The positional seed (`Model(7)`) and
  `EpochIteration.cpu_time` are deprecated: use `seed=7` and `wall_time`.
  Epoch timings are wall-clock time.
- **Removed.** The population agent types (`BaseAgent`, `ImmutableAgent`,
  `MutableAgent`) and `AgentTemplate`: read rows with `pop.access[pop.best]`
  or `pop.X` / `pop.F`, and re-score with `pop.compute[i] << solution`. Also
  `pop.swap`, `TargetFunction.f` and `TargetFunction.apply_axis()`.
- **Vectors.** `TargetFunction.evaluate_matrix` rejects a bare solution vector;
  use `TargetFunction.evaluate` for one solution.
- **Run history.** `debug=True`, `model.tracker` and `EpochHistory` are
  deprecated: use `history=cm.Tracker(snapshots="buffer")` and `model.history`
  (see Deprecated).

### Added

- Multiobjective runs: `solve(sense=("min", "min"))` scores several objectives
  per row and returns the Pareto front. `solve` now returns a `cm.RunResult`,
  which still unpacks as `fitness, solution`. The buffer gains `m`, `fitness`
  and `solutions`; the population gains `front` (also `pareto`) and `crowding`,
  while `best`, `worst`, `sort` and the comparators raise `ValueError` with
  several objectives. A single-objective target that returns several values now
  raises `ValueError`. NSGA-II example in `example/optimizers/nsga2/`. Issue
  [#36](https://github.com/ltsim/cmenpy/issues/36); see
  [Multiobjective runs](https://ltsim.github.io/cmenpy/target/multiobjective/).
- A `cm.precompile` kernel can call another kernel by name, both in a
  compiled and in a pure-Python run. The callee is compiled with the caller's
  model options. Module-level kernels and closure kernels work; a method
  kernel can call a module-level kernel. Issue
  [#55](https://github.com/ltsim/cmenpy/issues/55); see
  [Calling a kernel from a kernel](https://ltsim.github.io/cmenpy/compile/precompile/#calling-a-kernel-from-a-kernel).
- Stopping runs: `solve(..., terminator=...)` takes composable terminators
  (`cm.MaxEvaluation`, also as `cm.Terminator`, `MaxEpoch`, `MaxTime`,
  `MaxPatience`, `EpochStagnation`, `TargetFitness`, `SpreadFitness`,
  `UserInterrupt`) combined with `|` and `&`. A budget stops at exactly
  `nfe` evaluations, scoring the rows that still fit. `solve(...,
  callback=...)` receives an `EpochRecord` per epoch and can stop the run.
  `model.report` returns a `RunReport`. Both model styles. Issue
  [#33](https://github.com/ltsim/cmenpy/issues/33); see
  [Stopping a run](https://ltsim.github.io/cmenpy/runs/).
- `cm.TargetFitness(value, objective=i)` stops a multiobjective run once
  objective `i` reaches `value`, judged by the run's ideal point. Each
  `EpochRecord` gains `ideal`, the best value of every objective so far (`None`
  for a single objective). `cm.Tracker` stores the ideal point as
  `data["best"]`. Issue
  [#33](https://github.com/ltsim/cmenpy/issues/33); see
  [Multiobjective runs](https://ltsim.github.io/cmenpy/target/multiobjective/).
- Combinatorial search spaces: `cm.permutations`, `cm.binaries` and
  `cm.integers`, passed as `solve(space=...)` in both model styles and exposed
  as `ctx.space`. Each works on continuous rows (`mode="keys"`) or on the
  solutions themselves (`mode="native"`), and `correct` can be overridden to
  repair problem constraints. First part of issue
  [#34](https://github.com/ltsim/cmenpy/issues/34).
- Ready-made combinatorial spaces: `cm.tours(dist)`, `cm.knapsack(weights,
  values, capacity)` and `cm.choose(n, k)` (classes `Tours`, `Knapsack` and
  `Choose`), moved from `example/combinatorial/`. `cm.tours` repairs every tour
  with the 2-opt and Or-opt local search `cmenpy.decoder.tour.improve_tours`,
  compiled per thread when numba is available. `cm.choose` raises `ValueError`
  unless `1 <= k <= n`. Issue
  [#56](https://github.com/ltsim/cmenpy/issues/56); see
  [Combinatorial problems](https://ltsim.github.io/cmenpy/spaces/).
- `example/combinatorial/`: travelling salesman and knapsack examples with
  reusable `@cm.module` operators, plus a parallel tour local search and a
  TSPLIB demo that reads files with
  [tsp-core](https://github.com/ltsim/tsp-core).
- Documentation section "Problems": when a metaheuristic fits, and how to
  model travel, scheduling, assignment and subset problems.
- `example/combinatorial/reuse_demo.py`: run the PSO and GWO examples, which
  now sample and clip with per-dimension bounds, on discrete problems.
- Benchmark companions: reference test functions from
  [`opfunu-core`](https://github.com/ltsim/opfunu-core) (500+ numerical
  functions) and engineering problems from
  [`enoppy-core`](https://github.com/ltsim/enoppy-core) are now used across
  the examples, the test suite and the new
  [Test functions](https://ltsim.github.io/cmenpy/benchmarks/) guide page;
  install them with the new `benchmarks` extra — issue [#39](https://github.com/ltsim/cmenpy/issues/39).
- `example/engineering_demo.py`: a constrained engineering problem solved
  with `enoppy-core`.
- Roadmap documentation page.
- `Bounds.lows`, `Bounds.ups`, `Bounds.sample(rng, size)` and `Bounds.clip(x)`
  work per dimension, so unequal intervals are respected. The examples and
  docs use them instead of `rng.uniform(bounds.low, bounds.up, ...)`; issue
  [#37](https://github.com/ltsim/cmenpy/issues/37).
- Run tracker: `solve(..., history=cm.Tracker(...))` records a run, and
  `model.history` returns the tracker. `cm.Tracker` keeps one row per kept
  epoch boundary (`every`, `keep_last`, `snapshots`) with an exact
  improvement trace (`tracker.trace`) and hook results (`tracker.events`), and
  it takes the first argument as nothing (RAM only), an open file or a
  `cm.Storage`. A binary file is written as npz, a text file as jsonl;
  `cm.CSV` and `cm.HDF5` select the other formats, the latter with the new
  `hdf5` extra (`pip install 'cmenpy[hdf5]'`). `cm.history.load(file)` reads
  a file back. Custom metrics: `@cm.metrics` with `@cm.metric` columns,
  `cm.Record` fields filled by `ctx.record`, and `cm.DiversityMetrics`. Hooks:
  `@cm.on_improve`, `@cm.on_nfe(n)` and `@cm.on_target(...)`. Both model
  styles. Issues [#35](https://github.com/ltsim/cmenpy/issues/35) and
  [#57](https://github.com/ltsim/cmenpy/issues/57); see
  [Record a run](https://ltsim.github.io/cmenpy/history/).
- Vehicle routing and job shop examples: `example/combinatorial/cvrp.py` (a
  giant tour split into capacity-feasible routes by its decoder) and
  `example/combinatorial/jobshop.py` (an operation-based permutation decoded
  into feasible schedules), each solved by a genetic algorithm and by
  random-keys Differential Evolution, with the optima checked in
  `tests/test_routing.py`. Issue [#49](https://github.com/ltsim/cmenpy/issues/49).
- Mixed search spaces: `cm.floats`, `cm.categories` (entries picked from any
  values, returned as the values themselves), `cm.strings`, `cm.booleans`, and
  `cm.Space`, which puts several spaces side by side in one row. `solve` returns
  and the objective receives a tuple with one entry per part; keyword sugar
  such as `cm.Space(float=..., permutation=4)` is also accepted. Each decoder
  has a `name`, and `low` and `up` give the limits of every variable. Issue
  [#34](https://github.com/ltsim/cmenpy/issues/34); see
  [Mixed spaces](https://ltsim.github.io/cmenpy/spaces/#mixed-spaces).
- `cmenpy.multiobjective` (exported as `cm.multiobjective`): NumPy-only Pareto
  helpers `dominates`, `non_dominated`, `non_dominated_sort` and
  `crowding_distance`, which take `sense` per objective, and `ParetoArchive`,
  an elite archive with optional `capacity`. Issue
  [#36](https://github.com/ltsim/cmenpy/issues/36), step 1; see
  [Functions → Multiobjective](https://ltsim.github.io/cmenpy/api/functions/#multiobjective).
- Continuous integration builds the documentation as a PDF and keeps it as a
  workflow artifact. Issue [#48](https://github.com/ltsim/cmenpy/issues/48).
- Image examples in `example/images/` (NumPy only, matplotlib optional for a
  figure): `otsu_thresholding.py` (multilevel Otsu thresholds with Differential
  Evolution and an NSGA-II front, checked against an exact dynamic program),
  `circle_approximation.py` (a greedy approximation with translucent circles)
  and `color_quantization.py` (Differential Evolution with Lloyd steps against
  k-means). See [Image examples](https://ltsim.github.io/cmenpy/images/).

### Changed

- The documentation site moved from MkDocs + Material + mkdocstrings to
  **Sphinx with the `alabaster` theme**: the guides stay Markdown (parsed
  by MyST), the API reference is generated by `sphinx.ext.autodoc` + `napoleon`,
  and the build uses the `dirhtml` builder so every published URL
  (`/quickstart/`, `/api/classes/`, ...) is unchanged. The Material overrides,
  custom brand CSS and self-hosted fonts are dropped — no dark mode, no
  Material header behaviour.
- The docs can be built as a PDF (`make -C docs latexpdf`, XeLaTeX), pages
  accept LaTeX math (`$...$`), and `make -C docs live` also rebuilds on
  docstring changes.
- The changelog has a single source of truth (`CHANGELOG.md`); the docs site
  includes it instead of keeping a second copy that can drift.
- Every optimizer example solves an `opfunu-core` benchmark function instead
  of an inline hand-rolled objective.
- The test and type-check workflows also run on pull requests to `release/**`
  branches, not only to `main`.
- Vectorized scoring has less overhead: writing a block, tracking the best
  point scored and reading `pop.best` do less work, with the same results and
  evaluation counts. Issue [#47](https://github.com/ltsim/cmenpy/issues/47).
- `debug=True` also records the initial state, after initialization and before
  the first epoch, so `model.tracker` has one more entry (`epoch == -1`). The
  full population snapshots are unchanged.

### Deprecated

- `solve(..., debug=True)` emits a `DeprecationWarning`; it still fills
  `model.tracker`. Use `history=cm.Tracker(snapshots="buffer")`, and read
  `tracker.X`, `tracker.F` and `tracker.mask`.
- `model.tracker` emits a `DeprecationWarning`; use `model.history`.
- `EpochHistory` (`cmenpy.tracker`), the snapshot type of `debug=True`, and its
  recorder `cmenpy.tracker.Tracker` are deprecated for the same release. Use
  `cm.Tracker(snapshots="buffer")`, which is a different class.

- `EpochIteration.cpu_time` (`epoch.cpu_time` in a `@cm.declare` function)
  emits a `DeprecationWarning`; use `wall_time`. The value was always
  wall-clock time, never CPU time.

- Passing the random seed positionally, as in `Model(7)`, emits a
  `DeprecationWarning`. It is still accepted for one release; use `seed=7`.
  `seed` is keyword-only, so positional values after it bind template fields
  as before.

### Removed

- The population agent types (`BaseAgent`, `ImmutableAgent`, `MutableAgent`)
  and the `AgentTemplate` protocol. Read an individual through the array-first
  surface — `pop.access[pop.best]` (or `pop.X` / `pop.F`) for the solution and
  fitness — and re-score a row with `pop.compute[pop.best] << solution`, which
  writes the row and charges one evaluation, the same path the old
  `MutableAgent.solution` setter took.
- Unused surface around that array-first path: `TargetFunction.apply_axis()`
  (the buffer already does the same row-wise scoring inline) and
  `TargetFunction.f` (an alias of `evaluate`); `KernelMask.passive`;
  `StreamOperator.rows` and `StreamOperator.columns`; `DefaultGenerator.seed`;
  the `SpecType` typing alias (it was just `typing.Any`); and the
  `__operator_module__` marker attribute, which nothing read — `@cm.module`
  still keeps the class identity and installs its constants.
- Positional field values on `cm.declare`: it was accepted and ignored, so
  `@cm.declare(...)` is now written `@cm.declare()`. Declare fields with
  keyword arguments, as before.
- `pop.swap` (`SwapOperation`). Assigning to it overwrote every row of the
  population with the displaced row, so the new value was lost. No test or
  example used it. Write rows with `pop.compute[i] << row` (scored) or
  `pop.assign[i] << row` (unscored).

### Fixed

- Typed `cm.precompile` kernels accept read-only arrays such as
  `ctx.bounds.lows`.
- A call that a budgeted `TargetFunction` used as the objective refuses is no
  longer added to the run's evaluation count.
- A misspelled `sense`, such as `"minimize"`, raises `ValueError` instead of
  silently maximizing.
- Without numba, `cm.reduce` kernels now broadcast `Scalar` arguments given as
  per-row vectors, one value per row as the compiled gufunc does, instead of
  passing the whole vector to every row.
- Without numba, `cm.reduce` kernels with a scalar output (`"(n)->()"`) no
  longer fail when they write `out[0]`.
- A vectorized block scoring only NaN and the worst infinity (`inf` when
  minimizing, `-inf` when maximizing) now records the infinite row as the best.
- `cm.Argument` accepts NumPy scalars: an `int` field takes a NumPy integer and
  a `float` field a NumPy floating scalar, stored as Python `int` / `float`.
  `@cm.declare` fields now fall back to their default when unbound, and a
  `@cm.template` field declared as `cm.Argument[int, 5]` (default without a
  range) stores its default instead of `None` (issue
  [#54](https://github.com/ltsim/cmenpy/issues/54)).
- `cm.permutations` in `mode="keys"` no longer orders equal keys by item
  number. Ties follow a fixed pseudo-random order of the items that depends
  only on `n`, so clipped keys no longer favour the input order. Untied keys
  decode as before, and `encode` then `decode` still round-trips (issue
  [#52](https://github.com/ltsim/cmenpy/issues/52)).
- The `hello_world` examples no longer collapse their population. They compared
  against the initial best, so every epoch after an improvement removed an
  individual. They now track the best-so-far fitness and update it when the
  best improves (issue [#45](https://github.com/ltsim/cmenpy/issues/45)).
- `sense="max"` now maximizes. `pop.best` returned the minimum, and
  `@cm.declare` models ignored `sense` altogether.
- Inactive and unscored rows always rank last, so `pop.worst` no longer picks
  an inactive row and `pop.sort` no longer starts with one under `"max"`.
- `solve` returns the best solution scored during the run, not the best row
  left in the population. Fitness written with `pop.assign` no longer decides
  the result.
- `ctx.target` is the run's own objective wrapper, so `ctx.target.nfe` counts
  the run, and `ctx.epoch` advances inside `@cm.declare` functions.
- An objective that raises no longer leaves a new solution next to an old
  fitness; a failed `pop.insert` leaves its row free.
- Epoch timings are wall-clock time instead of process CPU time.
- A pre-wrapped vectorized `TargetFunction` can score a single row.
- In a combinatorial space, a row written through the population buffer is
  repaired once, not twice (`correct` ran in the buffer and again before
  scoring). Direct calls to the target still repair (issue
  [#53](https://github.com/ltsim/cmenpy/issues/53)).
- The NFE counter now charges **one evaluation per individual scored** for
  every way `pop.compute` selects rows. A NumPy row index — what `pop.best`,
  `pop.worst` and `pop.sort` return — used to be treated as a block: it spent
  `ndim` evaluations and then called the objective with a single solution,
  which raised for vectorized targets. `pop.insert`, `MutableAgent.solution`
  writes and the documented `pop.compute[pop.best] << solution` recipe are
  affected by the same dispatch and are fixed by it.
- Row-wise scoring no longer raises when a mask selects nothing (an emptied
  roster, or no row passing `cm.is_best`); such a selection now spends zero
  evaluations instead of failing inside `np.apply_along_axis`.
- `pop.compute` also accepts index iterators (`pop.compute[~pop]`) and the
  buffer's `KernelMask` (`pop.compute[ctx.buff.mask]`) as selectors.
- `TargetFunction.evaluate_matrix` rejects a bare solution vector with a clear
  message instead of spending `ndim` evaluations on it; a single solution is
  scored with `TargetFunction.evaluate`, which now dispatches a vectorized
  target as a one-row block.
- Release packages are built with Python 3.12 instead of 3.10, which is below
  the supported minimum.
- The built package no longer installs a stray top-level `docs` folder; only
  the `cmenpy` package is included in the wheel.
- The package license is declared as an SPDX expression, so release builds
  keep working with new setuptools versions.
- Calling a model returns a new bound model and leaves the original unchanged,
  for both `@cm.template` and `@cm.declare`. Configurations built up front no
  longer share fields, seed, tracker or compile options. Keep the returned
  model: `M(k=3)` no longer changes `M` itself. Issue
  [#41](https://github.com/ltsim/cmenpy/issues/41).
- `ctx.buff.snapshot` copies the current active mask instead of the initial
  one, so scoring trials in a snapshot after `pop.remove` or `pop.insert` uses
  the live rows. Issue [#42](https://github.com/ltsim/cmenpy/issues/42).
- The `pop.idx` docs no longer show `pop.idx[i]`, which raised `TypeError`;
  use `pop.sort[i]` for the i-th best row. Iterating `pop.idx` follows row
  order, not fitness order. Issue [#44](https://github.com/ltsim/cmenpy/issues/44).

## [2026b1] - 2026-10-21

### Added

- Numba is now an **optional backend**. The core install only requires NumPy;
  `pip install "cmenpy[numba]"` restores compilation. Declaring kernels no
  longer imports numba: the package is probed lazily and nothing is compiled
  unless a kernel actually asks for it.
- The `numba` compile option controls **whether compilation takes place**:
  `MyOptimizer(numba=True)` demands compilation (`ImportError` with an install
  hint when numba is missing), `numba=False` runs the kernels uncompiled even
  when numba is installed, and omitting it compiles if and only if numba is
  available. It works on the model constructor and on each decorator
  (`@cm.precompile(numba=False)`), with the model option winning.
- Uncompiled kernels keep their specs (arguments are still auto-cast) and run
  as pure NumPy/Python: `@cm.precompile` calls the plain function,
  `@cm.vectorize` uses `numpy.vectorize`, and `@cm.reduce` uses a
  layout-driven NumPy loop over the core signature.
- `cm.prepare(model)` reports uncompiled kernels as `["<python>"]`.
- Models accept a `prepare` constructor option: `MyOptimizer(numba=True,
  prepare=True)` compiles every class kernel during instantiation — the
  equivalent of calling `model.prepare()` right away — while `prepare=False`
  (the default) keeps lazy compilation and `model.prepare()` still available.
- Kernels cast array-protocol arguments **automatically, even when declared
  without specs**: a buffer view such as `pop.X` reaches the kernel as the
  ndarray it wraps, and a call returns a NumPy array ready for the
  `pop.X << result` write-back. Plain arrays, NumPy scalars, lists and tuples
  pass through untouched; declared specs still control dtype and layout.
- `from cmenpy import prange` binds numba's `prange` when the backend is
  installed and the builtin `range` otherwise, so `parallel` kernels stay
  importable in both modes.
- `cm.cast(value, dtype=None, layout="A")` is the explicit way to turn a
  population view (`pop.X` / `pop.F`) or any array-like into a NumPy array. The
  views expose a `to_numpy()` conversion, and kernels, comparators and buffer
  writes unwrap them internally. Implicit casting via `np.asarray` is now
  **deprecated** (it still works, emitting a `DeprecationWarning`) and will be
  removed in a later release.
- `@cm.module` turns a class into a reusable **Operator Module** (a Ruby-style
  mixin). It marks the class, materializes its `cm.Constant` annotations and
  keeps it usable as a plain base: `@cm.template class GA(Selection)` inherits
  kernels, helper methods and fields from `Selection`. Name collisions resolve
  through the MRO, and `cm.prepare(model)` now reports kernels inherited from
  an Operator Module (compilation walks `cls.__mro__` instead of `vars(cls)`).
- `cm.Constant[type, value]` declares a **fixed, read-only** field for
  `@cm.template` models and `@cm.module` Operator Modules. The value is checked
  at declaration, exposed through the class as a read-only descriptor
  (`self.name` / `Cls.name`), and is *never* constructor-bound — passing it to
  the model call raises `TypeError`. Constants flow into every implementing
  model via normal inheritance, so they work identically on a template and on
  an Operator Module.

### Documentation

- Guides reorganized into topic sections — Models, Population, Target
  functions and Numba kernels — each with per-category pages; all published
  URLs are preserved.
- API reference restructured into Classes, Functions and Modules.

----------------------------------------------------------------------

## [2026b0] - 2026-10-14

A decent and civilized version, compatible with GNU GPLv3.

### Added

- Numba decorators accept parameter annotations (`"Array[float, 2]"`,
  `"Scalar[float]"`, and mypy-clean `Annotated[..., cm.Array[...]]`), in
  addition to the positional `cm.Array` / `cm.Scalar` markers.
- `cm.precompile` (and the `cm.jit` alias) expose the `numba.njit` options
  `fastmath` and `parallel`; other numba options are forwarded as keywords.
- `cm.vectorize` and `cm.reduce` also accept `fastmath=True` and `parallel=True`
  (`parallel` maps to numba's `target="parallel"`).
- Decorators return a deferred `_Kernel`; kernels compile on first use (or via
  `cm.prepare`). A `@cm.template` model configures `parallel`, `fastmath` and
  `cache` at instantiation and they propagate to its kernels.
- `cm.best_index` / `cm.worst_index` sense-aware selectors in `cmenpy.functools`.
- Vectorized targets score a whole `(pop, ndim)` block in one call
  (`cmenpy.target.vectorized_target`).

### Changed

- `cm.jit` is renamed to `cm.precompile` (both use `numba.njit`); `cm.jit`
  remains as a deprecated alias that emits a `DeprecationWarning`.
- `cm.guvectorize` is renamed to `cm.reduce` (generalized ufunc). The layout
  is inferred from typed annotations (`Array[float, 'm,n']`, last parameter is
  the output); `cm.Contract[[inputs...], output]` remains as the explicit
  signature marker.

### Removed

- `cm.parallel`; use `cm.precompile(parallel=True)` standalone, or a
  model instantiated with `parallel=True` for kernels marked `parallel=True`.

### Documentation

- MkDocs site with guides and a full API reference, plus the
  "Build a custom model" tutorial.

----------------------------------------------------------------------

## [2026a0] - 2026-08-05

### Added

- First public version ("2026"): decorator-driven model declaration,
  vectorized population buffers and the basic engine structure, licensed
  under GNU GPLv3.

----------------------------------------------------------------------

## [0.0.0]

### Added

- Experimental test version.
- Modeled by decorators.
- Implementation of basic and primitive structure.
- Population vectorization to leverage SIMD.

[Unreleased]: https://github.com/ltsim/cmenpy/compare/2026b1...HEAD
[2026b1]: https://github.com/ltsim/cmenpy/compare/2026b0...2026b1
[2026b0]: https://github.com/ltsim/cmenpy/compare/2026a0...2026b0
[2026a0]: https://github.com/ltsim/cmenpy/commits/2026a0/
