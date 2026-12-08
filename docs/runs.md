# Stopping a run

`solve` runs for the number of `epochs` you ask for. Two optional keyword
arguments change that: `terminator` decides when to stop, and `callback` lets
you watch each epoch and stop on your own rule. Both work the same way in
`@cm.declare` and `@cm.template` models.

## Stop on a budget

`cm.MaxEvaluation(nfe=...)` stops once that many objective evaluations are
spent. The budget is exact: the run never scores more than `nfe` solutions,
even when it would stop in the middle of an epoch. The best solution scored
so far is still returned. A direct `ctx.target.evaluate_matrix` block that would
overshoot is rejected whole, so such a run ends below `nfe`.

```python
import cmenpy as cm

model = my_algorithm()  # any model of yours
fitness, x = model.solve(
    sphere,
    bounds,
    epochs=1_000,
    pop_size=20,
    terminator=cm.MaxEvaluation(nfe=5_000),
)
```

`cm.Terminator` is the same class under a shorter name.

## Combine conditions

Terminators combine with `|` (stop when either stops) and `&` (stop when both
stop, at the same epoch boundary):

```python
terminator = (
    cm.MaxEvaluation(nfe=10_000)
    | cm.EpochStagnation(generations=50)
    | cm.TargetFitness(value=1e-8)
)
```

A budget inside `&` never cuts an epoch short, because the other half of the
condition may not be met yet. Only a budget reachable through `|` caps the
evaluations mid-epoch.

The other built-in conditions are:

| Terminator | Stops when |
| ---------- | ---------- |
| `MaxEpoch(limit)` | `limit` epochs have run. |
| `MaxTime(seconds)` | The run has lasted `seconds` of wall time. |
| `MaxPatience(ms)` | The best fitness has not improved for `ms` milliseconds. |
| `EpochStagnation(generations)` | The best fitness has not improved for `generations` epochs. |
| `TargetFitness(value, objective=0)` | The best fitness reaches `value` (at or below it when minimizing, at or above it when maximizing). In a multiobjective run, `objective` picks the objective to watch: its ideal value so far is compared. |
| `SpreadFitness(tolerance)` | The standard deviation of the active population's fitness is at most `tolerance`. |
| `UserInterrupt()` | The user presses Ctrl-C; see below. |

Terminators are checked at the end of each epoch, and once more after
initialization. A condition that is already true at the start therefore stops
the run before its first epoch.

## Watch every epoch

`callback` is called with an `EpochRecord` after initialization and after each
epoch. The record holds the evaluations spent (`nfe`), the best fitness so far
(`best`), the population's `mean`, `std` and `pop_size`, the best value of each
objective so far (`ideal`, `None` for a single objective), the time of the epoch
(`wall_time`), the total `elapsed` time, and the `stall` and `stall_time` since
the best last improved.

Return a true value to stop the run. The callback runs before the terminator,
so it sees the record first.

```python
def log(rec: cm.EpochRecord) -> bool:
    print(f"epoch {rec.epoch:>4}  nfe {rec.nfe:>6}  best {rec.best:.6g}")
    return False  # keep going


model.solve(sphere, bounds, epochs=200, pop_size=20, callback=log)
```

## Ctrl-C

`cm.UserInterrupt()` lets the user stop a long run from the keyboard. The
first Ctrl-C ends the run after the current epoch, and the best solution found
is still returned. A second Ctrl-C behaves as usual and aborts the program.
The interrupt handler is installed only while the run is in progress, only when
the run is on the main thread, and not when SIGINT is ignored.

```python
fitness, x = model.solve(
    sphere, bounds, epochs=10_000, pop_size=20, terminator=cm.UserInterrupt()
)
```

## Why a run stopped

After `solve` returns, `model.report` says how the run ended. It is `None`
until the first run.

```python
report = model.report
report.reason    # "epochs", "returned", "callback" or the terminator's repr
report.epochs    # epochs that ran to the end
report.nfe       # objective evaluations spent
report.elapsed   # seconds from start to end
report.best      # best fitness found
```

The reason is `"epochs"` when every epoch ran, `"callback"` when the callback
stopped the run, and `"returned"` when a `@cm.declare` function left its loop
early. Otherwise it is the `repr` of the terminator that stopped the run, such
as `MaxEvaluation(nfe=5000)`. A terminator that fires on the last epoch gives
its own reason, not `"epochs"`.

A run without a terminator, callback or history costs nothing extra: no record
is built and no hook is called.

## Record the history

`solve(..., history=True)` keeps one `EpochRecord` per boundary, taken after
initialization (`epoch == -1`) and after each epoch. The records are kept in
RAM and read back with `model.history`. Nothing is recorded or written by
default.

```python
model.solve(sphere, bounds, epochs=100, pop_size=20, history=True)
model.history[-1].best   # best fitness at the last boundary
```

Pass a path to also write the records. Its folder must already exist. The
suffix chooses the format:

- `.jsonl` writes a header line, then one JSON object per record. It is
  streamed, so a run that fails midway still leaves a readable file.
- `.csv` writes the header as a `# ` JSON line, then the columns. It is also
  streamed.
- `.npz` is written when the run ends. It is the only format that can hold
  snapshots.

```python
model.solve(sphere, bounds, epochs=100, pop_size=20, history="runs/sphere.jsonl")

run = cm.history.load("runs/sphere.jsonl")
run.records             # list of EpochRecord
run.meta                # seed, sense, bounds, pop_range, cmenpy version, ...
run.column("best")     # one field as a NumPy array
run.to_pandas()         # needs pandas, which is optional
```

`load` rejects a file whose schema is not 1. Times are wall-clock seconds.

To keep less, pass a `cm.history.History`, or `cm.history.NPZ` for an `.npz`
path:

```python
keeper = cm.history.NPZ(
    "runs/sphere.npz", every=10, keep_last=100, snapshots=True
)
model.solve(sphere, bounds, epochs=1_000, pop_size=20, history=keeper)
```

- `every` keeps every `every`-th boundary. The record after initialization is
  the first. The record at which a terminator, callback or budget stops the run
  is always kept.
- `keep_last` keeps only the last records in RAM and in the `.npz` file. A
  streamed file keeps every kept record.
- `snapshots` also keeps the solutions and fitness of the active rows at each
  kept boundary. They are in `run.X` and `run.F` after `load`, and in
  `keeper.run` for a RAM history.

`debug=True` is separate: it fills `model.tracker` with full population
snapshots, and does not fill `model.history`.
