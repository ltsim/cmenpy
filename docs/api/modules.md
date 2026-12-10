# Modules

The package layout of `cmenpy`, one entry per subpackage. Only the module
docstrings are repeated here — the full autodoc for every symbol lives in
[Classes](classes.md) and [Functions](functions.md), and each entry links to
the sections that document it.

## cmenpy

The top-level package. Re-exports the whole public surface (see
[`__all__` in the source][repo-init]) and carries `__version__`.

[repo-init]: https://github.com/ltsim/cmenpy/blob/main/cmenpy/__init__.py

```{eval-rst}
.. automodule:: cmenpy
```

## cmenpy.compile

Numba kernel decorators, their typing markers and introspection helpers.
Re-exported at the top level, so `cmenpy.precompile` and
`cmenpy.compile.precompile` are the same object.

Documented in [Functions → Kernel decorators](functions.md#kernel-decorators),
[Functions → Signature markers](functions.md#signature-markers) and
[Functions → Introspection](functions.md#introspection).

```{eval-rst}
.. automodule:: cmenpy.compile
```

## cmenpy.decoder

Combinatorial search spaces: sampling, repair and decoding of rows.

Documented in [Classes → Search space](classes.md#search-space) and
[Functions → Search spaces](functions.md#search-spaces).

```{eval-rst}
.. automodule:: cmenpy.decoder
```

## cmenpy.model

Model declaration: the function-style `declare` and class-style `template`
decorators, the field markers, the optimizer classes and the builders that
turn a declaration into a runnable model.

Documented in [Classes → Optimizers](classes.md#optimizers),
[Classes → Field markers](classes.md#field-markers),
[Classes → Protocols](classes.md#protocols) and
[Functions → Declaration decorators](functions.md#declaration-decorators).

```{eval-rst}
.. automodule:: cmenpy.model
```

## cmenpy.population

Population abstractions: the `PopulationSwarm` handle, the stream operators
and pipelines, the matrix views and the roster/iteration bases.

Documented in [Classes → Population](classes.md#population).

```{eval-rst}
.. automodule:: cmenpy.population
```

## cmenpy.kernel

The flat population buffer (`KernelBuffer`) plus the mask, size and ranking
support types.

Documented in [Classes → Buffer](classes.md#buffer) and
[Functions → Builders and factories](functions.md#builders-and-factories).

```{eval-rst}
.. automodule:: cmenpy.kernel
```

## cmenpy.target

Objective wrappers: the vectorized-target marker and the NFE-counting
`TargetFunction` that enforces the evaluation budget.

Documented in [Classes → Objectives](classes.md#objectives) and
[Functions → Declaration decorators](functions.md#declaration-decorators).

```{eval-rst}
.. automodule:: cmenpy.target
```

## cmenpy.bounds

The search-space description handed to `solve`.

Documented in [Classes → Search space](classes.md#search-space) and
[Functions → Builders and factories](functions.md#builders-and-factories).

```{eval-rst}
.. automodule:: cmenpy.bounds
```

## cmenpy.context

The per-epoch run context handed to models, and its owner.

Documented in [Classes → Runtime](classes.md#runtime).

```{eval-rst}
.. automodule:: cmenpy.context
```

## cmenpy.epoch

The epoch iterator that drives a run.

Documented in [Classes → Runtime](classes.md#runtime).

```{eval-rst}
.. automodule:: cmenpy.epoch
```

## cmenpy.tracker

Deprecated: the per-epoch recorder and its snapshots, enabled with
`debug=True`. `cm.Tracker` lives in `cmenpy.history`.

Documented in [Classes → Runtime](classes.md#runtime).

```{eval-rst}
.. automodule:: cmenpy.tracker
```

## cmenpy.terminator

Stopping criteria, the record taken after each epoch and the run report.

Documented in [Classes → Run control](classes.md#run-control).

```{eval-rst}
.. automodule:: cmenpy.terminator
```

## cmenpy.history

Run history: recording a run, writing it out and reading it back.

See [Record a run](../history.md).

```{eval-rst}
.. automodule:: cmenpy.history
```

## cmenpy.multiobjective

Pareto dominance, sorting, crowding and the archive of a front.

See [Multiobjective runs](../target/multiobjective.md).

```{eval-rst}
.. automodule:: cmenpy.multiobjective
```

## cmenpy.generator

The seeded random generator handed to models as `ctx.rng`.

Documented in [Classes → Runtime](classes.md#runtime).

```{eval-rst}
.. automodule:: cmenpy.generator
```

## cmenpy.functools

Sense-aware fitness comparators used by selection operators.

Documented in [Functions → Comparators](functions.md#comparators).

```{eval-rst}
.. automodule:: cmenpy.functools
```

## cmenpy.mixin

Reusable Operator Modules (`@cm.module`) for composing model behavior.

Documented in [Functions → Declaration decorators](functions.md#declaration-decorators).

```{eval-rst}
.. automodule:: cmenpy.mixin
```

## cmenpy.hints

Typing aliases, cast-spec markers and the structural protocols shared across
`cmenpy`. A pure numpy/typing leaf — it imports nothing from the rest of the
package.

Documented in [Classes → Protocols](classes.md#protocols) and
[Classes → Support types and aliases](classes.md#support-types-and-aliases).

```{eval-rst}
.. automodule:: cmenpy.hints
```
