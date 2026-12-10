# Models

A *model* is an optimizer you describe once and then run against any
objective. `cmenpy` offers two declaration styles that produce the same
contract — a callable exposing:

```python
(best_fitness, best_x) = model.solve(
    f, bounds, epochs, pop_size, pop_range=None, debug=False, sense="min"
)
```

- **`@cm.declare`** wraps a *function*: one body drives the whole run, and
  parameters are bound by keyword.
- **`@cm.template`** wraps a *class*: per-instance state, an explicit
  `initialize`/`evolve` split, fields, and numba kernels that inherit
  compile options.

Both produce a `BaseOptimizer` with `.solve(...)`, `.alias` and `.history`.

## Where and when to use which

| | `@cm.declare` (function) | `@cm.template` (class) |
| - | ------------------------ | ---------------------- |
| Run structure | one function body; you iterate the epochs yourself | `initialize` once, then `evolve` per epoch |
| Parameters | `cm.Argument` only, keyword-bound at call time | `cm.Argument`, `cm.Variable`, `cm.Constant` |
| Per-instance state | closure/local variables only | instance attributes (`self.w`) |
| Numba kernels | module-level (decorator options only) | methods that receive the model's compile options |
| Compile options | none | `parallel` / `fastmath` / `cache` at instantiation |
| Reuse/composition | copy/paste or plain functions | inheritance and [`@cm.module`](modules.md) Operator Modules |
| Introspection | `alias`, `history` | plus `model_class`, `compile_options`, `prepare()` |
| Best for | scripts, quick experiments, one-off algorithms | reusable optimizers, anything with state or kernels |

**Choose `@cm.declare` when** the algorithm is a single function, you want
parameters bound by keyword, and you have no per-instance state or compiled
kernels needing model options. It is the shortest path from idea to run.

**Choose `@cm.template` when** you want the `initialize`/`evolve` split, keep
state across epochs on `self`, declare constants, compile numba kernels that
should honor `parallel`/`fastmath`/`cache`, share operators through
[`@cm.module`](modules.md), or introspect/prepare the model.

The same algorithm in both styles:

```python
@cm.declare(x=cm.Argument[int, (0, 3), 2])
def random_search(args, epoch, ctx):
    pop = cm.PopulationSwarm(ctx.buff)
    pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
    for _ in epoch:
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)


@cm.template
class RandomSearch:
    x: cm.Argument[int, (0, 3), 2]

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
```

## Lifecycle

**Function style** — one pass:

```
@cm.declare → FunctionOptimizerModel
model = algo(x=1, seed=1)               # new bound model (+ optional keyword seed)
solve(...)  → build context
            → func(args=args, epoch=epoch_it, ctx=Context(...))   # once
            → you iterate `epoch`; ctx.epoch follows it
            → return (best_fitness, best_x)
```

**Class style** — per-epoch hooks:

```
@cm.template → TemplateOptimizerModel (class wrapped, not yet instantiated)
model = MyAlgorithm(x=1, seed=1)        # instantiate: bind fields + options
solve(..., prepare=False) → [prepare(): compile kernels]
                          → initialize(ctx)                # once
                          → for e in epoch_it: evolve(e, ctx=Context(...))
                          → return (best_fitness, best_x)
```

A fresh `Context` is built for every hook call in the class style, while the
function style builds a single one before your function runs. In both,
`ctx.epoch` tracks the current epoch.

## `solve` parameters

| Parameter | Meaning |
| --------- | ------- |
| `f` | the objective; any callable, optionally wrapped with [`cm.vectorized_target`](../target/vectorized.md) |
| `bounds` | a `Bounds` or a bounds sequence; defines `ndim` |
| `space` | a [search space](../spaces.md), used instead of `bounds` |
| `epochs` | total epochs (iterated as `0 .. epochs-1`) |
| `pop_size` | initial population size |
| `pop_range` | `(min, max)` allowed sizes for dynamic populations |
| `debug` | *deprecated*: record a snapshot of the buffer in `model.tracker`; use `history=cm.Tracker(snapshots="buffer")` |
| `sense` | `"min"` (default) or `"max"`, or one per [objective](../target/multiobjective.md) |
| `prepare` | *(template only)* compile the class's kernels before running |
| `terminator` | stop the run early, e.g. `cm.MaxEvaluation(nfe=...)`; see [Stopping a run](../runs.md) |
| `callback` | called with each `EpochRecord`; a truthy return stops the run |
| `history` | a `cm.Tracker` that records the run, or `True` for a new one; read it from `model.history`; see [Record a run](../history.md) |

Returns `(best_fitness, best_x)` — the best solution scored at any point of
the run, respecting `sense`, even if the population no longer holds it. With
several objectives it returns the [Pareto front](../target/multiobjective.md)
instead. Afterwards `model.report` says [why the run ended](../runs.md).

## The `ctx` object

Every hook receives a read-only `Context`:

| Attribute | Meaning |
| --------- | ------- |
| `ctx.bounds` | the search space (`low`, `up`, `ndim`) |
| `ctx.buff` | the `KernelBuffer` backing the [population](../population/index.md) |
| `ctx.rng` | seeded random generator |
| `ctx.sense` | `"min"` or `"max"`, or a tuple with one per objective |
| `ctx.space` | the run's [search space](../spaces.md), or `None` with `bounds` |
| `ctx.epoch` / `ctx.epochs` | current epoch / total |
| `ctx.target` | the run's wrapped objective, with its [NFE counter](../target/budget.md) |

:::{note} Per-dimension bounds

`bounds.low` / `bounds.up` are the **first dimension's** scalars only. For
unequal per-dimension intervals use `bounds.sample(rng, n)` to draw points and
`bounds.clip(x)` to clip them, or `bounds.lows` / `bounds.ups` for the
per-dimension arrays (see [Test functions](../benchmarks.md) for opfunu
objectives' `f.lb` / `f.ub`).
:::

## Where to go next

- [Function style (`declare`)](declare.md)
- [Class style (`template`)](template.md)
- [Fields and markers](fields.md) — `Argument`, `Variable`, `Constant`
- [Operator modules](modules.md) — `@cm.module` mixins
- [Build a custom model](../tutorial-custom-model.md) — full class-style tutorial

:::{toctree}
:hidden:
:maxdepth: 2

declare
template
fields
modules
../tutorial-custom-model
:::
