# Record a run

`cm.Tracker` records the data of a run: one row per kept epoch boundary, the
improvements of the best fitness, the results of your hooks, and the settings
of the run. Pass it to `solve` as `history=`. The tracker can keep the rows in
memory, write them to an open file as they are recorded, or hand them to your
own `cm.Storage`.

```python
tracker = cm.Tracker()
model.solve(sphere, bounds, epochs=100, pop_size=20, history=tracker)
model.history is tracker      # True: the tracker of the last solve
```

`history=True` makes a new `cm.Tracker()` with the defaults, and `model.history`
returns it. `model.history` is `None` before a run and when `history` was not
given.

A tracker records one run at a time. Each `solve` starts afresh, so a tracker
can be reused, but its data and file hold only the last run.

## Read a run in memory

After `solve`, the tracker holds NumPy structured arrays:

- `tracker.data` has one row per kept boundary. The row after initialization
  has `epoch == -1`; the others follow each epoch.
- `tracker.trace` has one row per improvement of the best fitness, with the
  exact evaluation count at which it was reached.
- `tracker.events` has one row per hook result: `(name, nfe, value)`.
- `tracker.meta` holds the settings and outcome of the run, read as attributes
  (`tracker.meta.seed`).
- `tracker.front` is the final Pareto front, or `None` with one objective.

```python
import cmenpy as cm

tracker = cm.Tracker()
model.solve(sphere, bounds, epochs=3, pop_size=4, history=tracker)

tracker.data["epoch"]         # [-1, 0, 1, 2]
tracker.data["best"]          # best fitness at each boundary
tracker.trace["nfe"]          # evaluation counts of the improvements
tracker.meta.reason           # "epochs"
```

The built-in columns of `tracker.data` are the same for every run:

| Column | Meaning |
| ------ | ------- |
| `epoch` | the epoch just finished; `-1` after initialization |
| `nfe` | objective evaluations spent so far |
| `best` | best fitness so far |
| `mean`, `std` | mean and standard deviation of the scored active individuals |
| `pop_size` | active individuals |
| `best_index` | buffer row of the best individual in the population, or `-1` |
| `front_size` | individuals in the Pareto archive, `0` with one objective |
| `wall_time` | seconds spent in the epoch; `0.0` after initialization |
| `elapsed` | seconds since the run started |
| `stall`, `stall_time` | boundaries and seconds since the best fitness last improved |

`best` is recorded at every improvement, not only at the end of an epoch, so
`nfe` gives the exact evaluation count at which a target was first reached.
`tracker.data` also holds the columns of your metrics (see below).

`tracker.to_pandas()` returns `data` as a `pandas.DataFrame`. pandas is not a
dependency of cmenpy, so it has to be installed separately; without it the call
raises `ImportError`.

```python
df = tracker.to_pandas()   # needs pandas
```

## Keep fewer rows

Three arguments of `cm.Tracker` control what is kept:

- `every` keeps every `every`-th boundary. The row after initialization is
  the first. The last epoch, and the boundary at which a terminator, callback
  or budget stops the run, are always kept. Default `1`.
- `keep_last` keeps only the last `keep_last` rows, in RAM and in an npz
  file. Default `None` keeps all of them. A streamed file and a custom `cm.Storage`
  still receive every kept row.
- `snapshots` also keeps the solutions and their fitness at each kept boundary.
  `snapshots=True` keeps the active rows only; `snapshots="buffer"` keeps every
  row of the population buffer and the active mask. Default `False`.

`every` and `keep_last` accept integers of 1 or more. Zero, negative values,
floats and booleans raise an error.

```python
tracker = cm.Tracker(every=10, keep_last=100)
model.solve(sphere, bounds, epochs=1_000, pop_size=20, history=tracker)
```

Snapshots come in two layouts:

- `snapshots=True`: `tracker.X` and `tracker.F` are lists with one array per
  kept row, each holding only the active individuals. `X` has shape
  `(pop, ndim)` and `F` has shape `(pop,)`, or `(pop, m)` with `m` objectives.
- `snapshots="buffer"`: `tracker.X` has shape `(rows, max_pop, ndim)`,
  `tracker.F` has shape `(rows, max_pop)` (or `(rows, max_pop, m)`), and
  `tracker.mask` has shape `(rows, max_pop)`. `mask` marks the active rows.

```python
tracker = cm.Tracker(snapshots="buffer")
model.solve(sphere, bounds, epochs=3, pop_size=6, history=tracker)

tracker.X.shape      # (4, 6, 2): one buffer per kept row, the one after initialization included
tracker.mask[-1]     # the active rows of the last kept row
```

The text formats hold no snapshots: creating a tracker with `snapshots` and a
jsonl or `cm.CSV` file raises `ValueError`. Npz and HDF5 files hold them.

## Write to a file

The first argument of `cm.Tracker` is the destination. Without it the rows are
kept in RAM only. An open file is written as the run goes, according to its kind:

- A **binary** file is written as **npz**. The archive is written once, when the
  run ends, and it holds the data, trace, events, front, meta and any snapshots.
- A **text** file is written as **jsonl**: a header line, one line per kept row
  as the run goes, then the trace, events and front when the run ends. A file
  counts as text when it is an `io.TextIOBase` or has an `encoding`, as the text
  files of `tempfile` and `codecs` do.

```python
with open("sphere.npz", "wb") as file:
    tracker = cm.Tracker(file)
    model.solve(sphere, bounds, epochs=100, pop_size=20, history=tracker)

tracker.file    # the same file object; None for a RAM-only tracker
```

The tracker flushes the file but never closes it: the file belongs to you. A
file holds one run, so give each run its own file. A second `solve` with the
same file, and a seekable file that is not empty, raise `RuntimeError` before
anything is evaluated.

Read a file back with `cm.history.load(file)`. The format is told from the
content, not the name, and the file is read from its current position. It returns
a `cm.history.Run` with the same attributes as the tracker (`data`, `trace`,
`events`, `meta`, `X`, `F`, `mask`, `front`) and a `to_pandas()` method.

```python
with open("sphere.npz", "rb") as file:
    run = cm.history.load(file)

run.data["best"][-1]
run.meta.objective
```

npz files load with `allow_pickle=False`, so a file from elsewhere cannot run
code when it is read. Content that is not a run history, or that is cut short,
raises `ValueError`. A jsonl or csv file may end in a half-written line, which is
ignored.

A model argument that cannot be serialised, such as a list that holds itself, is
written as a placeholder text.

### Other formats

- `cm.CSV(file)` writes the data rows as csv, with the run data in lines that
  start with `#`. A column with one value per objective is split into `name_0`,
  `name_1`, and so on. csv holds neither snapshots nor hooks, so those are
  refused with `ValueError`.
- `cm.HDF5(file)` writes the data and snapshots to an HDF5 file as the run goes,
  flushing each row. The file must be binary and open for reading and writing,
  such as `open(path, "w+b")`; append mode raises `ValueError`. In the main
  thread, Ctrl-C waits for the write in progress to end, so the file stays
  readable. It needs the optional `hdf5` extra, which installs
  h5py: `pip install 'cmenpy[hdf5]'`. Without it, the error names the extra.
  NumPy stays the only runtime dependency. A copy taken during the run loads
  with the rows so far.

```python
with open("sphere.h5", "w+b") as file:
    tracker = cm.Tracker(cm.HDF5(file), snapshots="buffer")
    model.solve(sphere, bounds, epochs=100, pop_size=20, history=tracker)
```

## Write your own storage

Subclass `cm.Storage` and pass an instance as the first argument. It has three
methods, all optional:

- `start(meta, dtype)` runs before anything is evaluated. `meta` holds the run
  data known so far, and `dtype` is the layout of the rows.
- `write(row)` receives each kept row as a read-only structured scalar.
- `finish(tracker)` runs once when the run ends, also when it raised. The
  tracker then holds the complete data of the run.

```python
class Printer(cm.Storage):
    def write(self, row):
        print(row["nfe"], row["best"])


tracker = cm.Tracker(Printer())
model.solve(sphere, bounds, epochs=10, pop_size=20, history=tracker)
```

A custom storage receives every kept row, even with `keep_last`, which only
limits what the tracker keeps in RAM.

## Custom metrics

`cm.metrics` declares a class of your own columns. Pass an instance as
`metrics=`:

```python
@cm.metrics(cm.DiversityMetrics)
class MyMetrics:
    mu_f: cm.Record[float]          # filled by ctx.record

    @cm.metric                      # a column named "gap"
    def gap(self, state):
        return abs(state.best)


tracker = cm.Tracker(metrics=MyMetrics())
```

- A method marked `@cm.metric` becomes a column of `tracker.data`, computed at
  each kept boundary. It receives a read-only `cm.history.State` and returns a
  number. Other methods are internal and are not recorded.
- `@cm.metric(per_objective=True)` returns one value per objective; the column
  is then a subarray with `m` fields.
- `cm.Record[float]` fields are columns filled by `ctx.record(name=value)` in an
  algorithm written with `@cm.declare` or `@cm.template`. The value is stored in
  the row of the next boundary. A name that is not a `cm.Record` field of the
  metrics raises `ValueError`.
- Fields are declared and bound as in `@cm.template`: `cm.Argument`,
  `cm.Constant` and `cm.Variable`, with values passed to the constructor.
- `@cm.module` classes are mixins. The class body overrides them, and the
  leftmost mixin wins. `cm.DiversityMetrics` is a built-in mixin that records
  `diversity`.
- An optional `initialize(self, state)` method runs at the start of each run,
  before any evaluation. It is not recorded.
- Kernels (`cm.precompile`, `cm.vectorize`, `cm.reduce`) work in metrics
  classes and their mixins.

The `state` passed to a metric and to `initialize` gives the run at the
boundary:

| Attribute | Meaning |
| --------- | ------- |
| `epoch`, `nfe` | the epoch just finished (`-1` after initialization) and the evaluations spent |
| `best` | best fitness so far; NaN with several objectives |
| `bounds`, `space` | the bounds, and the decoder of a combinatorial space or `None` |
| `sense` | `"min"` or `"max"`, or one per objective |
| `X`, `F` | solutions and fitness of the active individuals |
| `archive` | the Pareto archive as a `Front` (`F`, `X`), or `None` with one objective |

`X`, `F` and `archive` are copied when first read, so read them inside the
call. The arrays are read-only; a `cm.precompile` kernel with typed array
parameters receives a copy of them. A metric gets no access to the objective or to
the run's random generator, so one seed gives the same result with or without
metrics.

`cm.DiversityMetrics` records `diversity`: the mean distance of the active
individuals to their centroid, each variable scaled by its bounds. In a
combinatorial space it is measured on the decoded solutions, so rows that
decode to the same solution count as equal. It is NaN when no row has been
written.

`ctx.record` does nothing without a tracker. With a tracker, a name that is not
a `cm.Record` field raises `ValueError`, also when the tracker has no metrics
class (`history=True`, `cm.Tracker()`), where every name is undeclared. Guard
with `ctx.recording` in an algorithm that may run with or without a tracker.

```python
@cm.metrics
class SigmaMetrics:
    sigma: cm.Record[float]


@cm.template
class RandomSearch:
    def initialize(self, ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.rng.uniform(-5.0, 5.0, (pop.size, ctx.bounds.ndim))

    def evolve(self, e, ctx):
        sigma = 5.0 * 0.8**e
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.rng.uniform(-sigma, sigma, (pop.size, ctx.bounds.ndim))
        if ctx.recording:
            ctx.record(sigma=sigma)


tracker = cm.Tracker(metrics=SigmaMetrics())
RandomSearch(seed=1).solve(sphere, bounds, epochs=10, pop_size=20, history=tracker)
tracker.data["sigma"]
```

## Hooks

A hook is a method of a metrics class that is called after an evaluated block,
never inside it. It receives a read-only `cm.history.Event` (`epoch`, `nfe`,
`best` and `archive`) and returns a number, which is stored in `tracker.events`
as `(name, nfe, value)`, or `None` to store nothing:

- `@cm.on_improve` runs once per evaluated block that improves the best fitness
  or changes the Pareto archive. Its `nfe` is that of the last row of the block
  noted in `tracker.trace`.
- `@cm.on_nfe(n)` runs once, after the block that holds evaluation `n`.
- `@cm.on_target(*values)` runs once, when a solution first reaches the target.
  It takes one value per objective and follows the run's `sense`. With several
  objectives it fires at the first row that is at least as good in all of them.

The `nfe` of an event is exact, even inside a vectorized block. A hook only
observes the run: it cannot stop it, which is the job of terminators and
callbacks (see [Stopping a run](runs.md)).

```python
@cm.metrics
class Milestones:
    @cm.on_target(1e-3)
    def solved(self, event):
        return event.nfe                # stored as ("solved", nfe, nfe)

    @cm.on_nfe(1_000)
    def budget_mark(self, event):
        return event.best


tracker = cm.Tracker(metrics=Milestones())
model.solve(sphere, bounds, epochs=200, pop_size=20, history=tracker)
tracker.events      # structured array with fields name, nfe, value
```

A tracker whose metrics class has hooks cannot write to `cm.CSV`: the
constructor raises `ValueError`. jsonl, npz, HDF5 and custom storages hold the
events.

## Several objectives

With `sense=("min", "min")`, or any sequence with one sense per objective, a
run is multiobjective:

- `data["best"]`, `data["mean"]` and `data["std"]` hold one value per
  objective. `best` is the ideal point, the best value of each objective so far.
- `data["best_index"]` is `-1`, and `meta.best` is NaN.
- `data["front_size"]` is the size of the Pareto archive.
- `tracker.trace` holds `(nfe, F)`: one row for each point that the
  Pareto archive admits and keeps through its capacity thinning. A vectorized
  block is offered to the archive as a whole, so a row dominated by a later row
  of the same block never enters; with a row-wise objective every row is offered
  separately. The two traces of the same search may therefore differ.
- `tracker.front` holds `F` and `X` of the final front. `X` holds the stored rows,
  which are not decoded for a combinatorial space.
- A metric declared with `per_objective=True` has one field per objective, and
  `on_target` takes one value per objective.

```python
@cm.metrics
class FrontMetrics:
    @cm.metric(per_objective=True)
    def spread(self, state):
        return state.archive.F.max(axis=0) - state.archive.F.min(axis=0)


def two(x):
    return np.array([x[0], 1.0 - x[0] + np.sum(x[1:] ** 2)])


tracker = cm.Tracker(metrics=FrontMetrics())
model.solve(two, bounds, epochs=100, pop_size=40, sense=("min", "min"), history=tracker)
tracker.front.F     # the final Pareto front, one row per point
```

## Run data

`tracker.meta` describes the run, and is read as attributes. It is filled when
the run starts and completed when it ends:

- `objective`: the name of the function or class, taken automatically.
- `seed`, and `entropy` when `seed=None`, so the run can be repeated.
- `alias`, `version` (of cmenpy), `schema` (the version of the layout), `sense`,
  `bounds`, `epochs`, `pop_size`, `pop_range`.
- `arguments` (the model's bound fields) and `compile_options`.
- `terminator`: the `repr` of the terminator, or `None`.
- `reason`: why the run stopped, as in `model.report.reason`, or `None` when
  the run raised.
- `nfe` and `best`: the final evaluation count and the best fitness the run
  scored. With several objectives `best` is NaN.
- `best_index`: the buffer row of the best individual left in the population at
  the end. That row need not hold `best`, because the algorithm may have
  overwritten or removed the best solution.

```python
tracker.meta.seed
tracker.meta.reason
```

## Limits

- One file holds one run. A second `solve` with the same file, or a seekable
  file that is not empty, raises `RuntimeError`.
- `keep_last` limits RAM and an npz file. It does not limit what a streamed
  file or a custom storage receives.
- A tracker and its metrics instance record one run at a time: a second `solve`
  while one is running raises `RuntimeError`. Give each concurrent run its own
  `cm.Tracker` and metrics instance.
- Calling `ctx.target` from several threads is not supported.
- Time spent in metrics and hooks counts towards `elapsed`, and so towards
  `cm.MaxTime` and `cm.MaxPatience`. A slow metric can stop a run sooner.
- A metric, hook or `ctx.record` value is not a way to stop a run: use a
  terminator or a callback.

## Deprecated: `debug=True` and `model.tracker`

Earlier versions recorded the buffer of every epoch with `solve(debug=True)`,
read from `model.tracker` as a list of `EpochHistory` snapshots. Both still work
for one more release, but they emit a `DeprecationWarning`. Replace them with a
tracker that keeps snapshots:

```python
# Before
model.solve(sphere, bounds, epochs=100, pop_size=20, debug=True)
snapshots = model.tracker

# After
tracker = cm.Tracker(snapshots="buffer")
model.solve(sphere, bounds, epochs=100, pop_size=20, history=tracker)
snapshots = tracker.X, tracker.F, tracker.mask
```

`cmenpy.tracker.Tracker` and `cmenpy.tracker.EpochHistory` are the deprecated
recorder behind `debug=True`. The `cm.Tracker` of this page is a different class.
