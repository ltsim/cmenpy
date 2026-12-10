# Classes

Every class the framework exposes, grouped by the layer it belongs to.
Decorators and free functions live in [Functions](functions.md); the packages
themselves are described in [Modules](modules.md).

## Optimizers

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.base.BaseOptimizer
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.FunctionOptimizerModel
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.TemplateOptimizerModel
   :members:
```

## Run control

Terminators decide when a run stops; `RunReport` says how it ended. See
[Stopping a run](../runs.md).

```{eval-rst}
.. autoclass:: cmenpy.BaseTerminator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.MaxEvaluation
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.MaxEpoch
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.MaxTime
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.MaxPatience
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.EpochStagnation
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.TargetFitness
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.SpreadFitness
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.UserInterrupt
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.EpochRecord
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.RunReport
   :members:
```

A run is recorded by `cm.Tracker`, passed as `history=`; see [Record a run](../history.md).

```{eval-rst}
.. autoclass:: cmenpy.Tracker
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.history.Meta
```

A tracker writes to an open file, or to a `Storage`.

```{eval-rst}
.. autoclass:: cmenpy.Storage
   :members: start, write, finish
```

```{eval-rst}
.. autoclass:: cmenpy.CSV
```

```{eval-rst}
.. autoclass:: cmenpy.HDF5
```

```{eval-rst}
.. autoclass:: cmenpy.history.Run
   :members: to_pandas
```

```{eval-rst}
.. autoclass:: cmenpy.history.Front
```

Custom metrics are declared with [`cm.metrics`](functions.md#custom-metrics);
they receive a `State`, their hooks an `Event`.

```{eval-rst}
.. autoclass:: cmenpy.DiversityMetrics
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.history.State
   :members: X, F, archive
```

```{eval-rst}
.. autoclass:: cmenpy.history.Event
   :members: archive
```

## Field markers

```{eval-rst}
.. autoclass:: cmenpy.Argument
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Constant
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Variable
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Record
   :members:
```

## Population

The swarm handle and everything layered on top of the kernel buffer: stream
operators, matrix views and the roster/iteration bases.

```{eval-rst}
.. autoclass:: cmenpy.PopulationSwarm
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.StreamOperations
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.ComputeOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.AssignOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.AccessOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.ExtractOperation
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.compute.ComputePipeline
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.assign.AssignPipeline
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.stream.base.StreamOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.stream.reader.ReaderOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.stream.writer.WriterOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.stream.vectorizable.VectorizableOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.operations.stream.vectorizable.PipelineOperator
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.base.BufferMatrixOperations
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.base.BufferMatrixFitness
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.base.BufferMatrixSolutions
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.matrix.BufferMatrixAbstract
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.matrix.mixin.BufferMatrixAccess
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.attributes.matrix.mixin.BufferMatrixCompute
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.dynamic.base.DynamicBase
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.population.iterator.base.BaseIterator
   :members:
```

## Buffer

The flat buffer that backs every population, plus the mask, size and ranking
support types.

```{eval-rst}
.. autoclass:: cmenpy.KernelBuffer
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.KernelSize
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.kernel.KernelMask
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.kernel.index.BufferIndex
   :members:
```

## Objectives

```{eval-rst}
.. autoclass:: cmenpy.target.Target
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.target.TargetFunction
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.VectorizedTarget
   :members:
```

```{eval-rst}
.. autoexception:: cmenpy.target.MaxNumberOfCalls
   :members:
```

## Search space

```{eval-rst}
.. autoclass:: cmenpy.Bounds
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.BaseDecoder
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Permutations
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Binaries
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Integers
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Floats
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Categories
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Booleans
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Space
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Tours
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Knapsack
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.Choose
   :members:
```

## Runtime

The per-run machinery: the context handed to models, the epoch iterator, the
deprecated `debug` tracker and the seeded generator.

```{eval-rst}
.. autoclass:: cmenpy.context.Context
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.context.MainContextManager
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.EpochIteration
   :members:
```

Deprecated, and not `cm.Tracker`: `cmenpy.tracker.Tracker` is the recorder
behind `solve(debug=True)` and `model.tracker`, and `EpochHistory` is its
snapshot. Use `cm.Tracker(snapshots="buffer")` instead.

```{eval-rst}
.. autoclass:: cmenpy.tracker.Tracker
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.tracker.EpochHistory
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.generator.DefaultGenerator
   :members:
```

## Protocols

The structural types models and kernels are checked against.

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.ModelProtocol
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.functions.AlgorithmFunction
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.functions.CallableFunction
   :members:
```

## Multiobjective

```{eval-rst}
.. autoclass:: cmenpy.multiobjective.ParetoArchive
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.RunResult
   :members: front
```

```{eval-rst}
.. autoclass:: cmenpy.target.MultiObjectiveTargetFunction
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.kernel.index.ParetoIndex
   :members:
```

## Support types and aliases

Exception/argument holders raised or built by the declaration machinery, and
the shared typing aliases.

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.functions.FunctionParamsArguments
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.functions.ExceptionTypeParams
   :members:
```

```{eval-rst}
.. autoclass:: cmenpy.model.optimizer.functions.ExceptionValueParams
   :members:
```

```{eval-rst}
.. autodata:: cmenpy.hints.array.NDArrayType
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.array.ArrayFloatType
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.array.ArrayIntegerType
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.primitives.ScalarType
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.option.SenseType
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.option.SenseSpec
   :no-value:
```

```{eval-rst}
.. autodata:: cmenpy.hints.option.RunSense
   :no-value:
```
