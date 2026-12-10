# Functions

Every decorator and free function the framework exposes, grouped by role.
Classes live in [Classes](classes.md); the packages themselves are described
in [Modules](modules.md).

## Declaration decorators

The two ways to declare a model (`declare` function-style, `template`
class-style), the Operator Module decorator, and the vectorized-objective
decorator.

```{eval-rst}
.. autofunction:: cmenpy.declare
```

```{eval-rst}
.. autofunction:: cmenpy.template
```

```{eval-rst}
.. autofunction:: cmenpy.module
```

```{eval-rst}
.. autofunction:: cmenpy.vectorized_target
```

## Custom metrics

What `cm.Tracker(metrics=...)` records beyond the built-in columns.

```{eval-rst}
.. autofunction:: cmenpy.metrics
```

```{eval-rst}
.. autofunction:: cmenpy.metric
```

```{eval-rst}
.. autofunction:: cmenpy.on_improve
```

```{eval-rst}
.. autofunction:: cmenpy.on_nfe
```

```{eval-rst}
.. autofunction:: cmenpy.on_target
```

## Run files

```{eval-rst}
.. autofunction:: cmenpy.history.load
```

## Search spaces

Combinatorial spaces for `solve(space=...)`; see
[Combinatorial problems](../spaces.md).

```{eval-rst}
.. autofunction:: cmenpy.permutations
```

```{eval-rst}
.. autofunction:: cmenpy.binaries
```

```{eval-rst}
.. autofunction:: cmenpy.integers
```

```{eval-rst}
.. autofunction:: cmenpy.floats
```

```{eval-rst}
.. autofunction:: cmenpy.categories
```

```{eval-rst}
.. autofunction:: cmenpy.strings
```

```{eval-rst}
.. autofunction:: cmenpy.booleans
```

```{eval-rst}
.. autofunction:: cmenpy.tours
```

```{eval-rst}
.. autofunction:: cmenpy.knapsack
```

```{eval-rst}
.. autofunction:: cmenpy.choose
```

```{eval-rst}
.. autofunction:: cmenpy.decoder.tour.improve_tours
```

```{eval-rst}
.. autofunction:: cmenpy.decoder.tour.neighbours
```

## Multiobjective

Pareto dominance, sorting and crowding over `(n, m)` objective matrices,
with `sense` per objective. Module: `cmenpy.multiobjective`.

```{eval-rst}
.. autofunction:: cmenpy.multiobjective.dominates
```

```{eval-rst}
.. autofunction:: cmenpy.multiobjective.non_dominated
```

```{eval-rst}
.. autofunction:: cmenpy.multiobjective.non_dominated_sort
```

```{eval-rst}
.. autofunction:: cmenpy.multiobjective.crowding_distance
```

## Kernel decorators

Numba kernel decorators, re-exported at the top level, so `cmenpy.precompile`
and `cmenpy.compile.precompile` are the same object.

```{eval-rst}
.. autofunction:: cmenpy.precompile
```

```{eval-rst}
.. autofunction:: cmenpy.vectorize
```

```{eval-rst}
.. autofunction:: cmenpy.reduce
```

```{eval-rst}
.. autofunction:: cmenpy.jit
```

## Signature markers

Typing markers that appear in kernel signatures: the `Array`/`Scalar` spec
markers and the `Contract` signature marker for `reduce`.

```{eval-rst}
.. autodata:: cmenpy.Array
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.Scalar
   :no-value:
```

```{eval-rst}
.. autoclass:: cmenpy.Contract
   :members:
```

## Builders and factories

The helpers that turn a declaration into a runnable model, and the small
factories for bounds and buffers.

```{eval-rst}
.. autofunction:: cmenpy.model.declare_from_func
```

```{eval-rst}
.. autofunction:: cmenpy.model.declare_from_class
```

```{eval-rst}
.. autofunction:: cmenpy.model.optimizer.base.build_context_manager
```

```{eval-rst}
.. autofunction:: cmenpy.model.optimizer.base.normalize_sense
```

```{eval-rst}
.. autofunction:: cmenpy.terminator.reject_fitness_terminators
```

```{eval-rst}
.. autofunction:: cmenpy.bounds.create_bounds
```

```{eval-rst}
.. autofunction:: cmenpy.kernel.low.init_buffer
```

## Introspection

```{eval-rst}
.. autofunction:: cmenpy.compile.kernels
```

```{eval-rst}
.. autofunction:: cmenpy.prepare
```

## Casting

Explicit casting helper for population views and array-like values.

```{eval-rst}
.. autofunction:: cmenpy.cast
```

## Comparators

Sense-aware fitness comparators used by selection operators.

```{eval-rst}
.. autofunction:: cmenpy.is_best
```

```{eval-rst}
.. autofunction:: cmenpy.is_worst
```

```{eval-rst}
.. autofunction:: cmenpy.best_index
```

```{eval-rst}
.. autofunction:: cmenpy.worst_index
```
