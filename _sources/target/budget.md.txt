# NFE budget

Every scoring call spends from an evaluation counter — the *number of
function evaluations* (NFE) — and a `TargetFunction` can be given a hard cap
(`max_nfe`) after which it refuses to evaluate anything more.

## Counter semantics

- **Check first, spend after:** `__spend` raises `MaxNumberOfCalls` when
  `nfe + calls > max`, so the counter never exceeds the budget.
- **One individual** (`tf(x)`, `tf.evaluate(x)`) spends `1`. A vectorized
  target gets that solution as a `(1, ndim)` block and the single score is
  unwrapped again, so one row never costs `ndim`.
- **A block** (`tf.evaluate_matrix(x)`) spends `len(x)` — one per row scored.
- **Row-wise fallback** spends `1` per row through the same evaluator.
- **A selection that scores nothing** (an empty mask, every row removed)
  spends `0`: the objective is not called.
- The counter lives on the wrapper, not on your callable, and starts at `0`
  for every wrapper — a fresh `solve` gets a fresh counter.

Spelling the same selection with `pop.compute` costs the same in either
scoring mode — the active rows for `pop.compute << block`, the rows a mask or
index array selects, one row for `pop.compute[i]` (a Python `int` or the
`np.intp` that `pop.best`, `pop.worst` and `pop.sort` hand out).

## Setting a budget

```python
from cmenpy.target import TargetFunction

budgeted = TargetFunction(sphere, bounds, max_nfe=10_000)

budgeted.max          # 10000 (np.inf when max_nfe is None)
budgeted.nfe          # evaluations spent so far
budgeted.best         # (fitness, solution) of the best point scored, or None
budgeted.bounds       # the search space
```

`best` follows the wrapper's own `sense` (default `"min"`), so when maximizing
build it with `TargetFunction(..., sense="max")`. It is also how you recover
the best point of a run that ended with `MaxNumberOfCalls`.

`solve` builds its own internal wrapper, which has a budget only when the
`terminator` implies one (a `cm.MaxEvaluation`, alone or joined with `|`). To
have a run raise at the cap instead, pass a pre-wrapped target as the
objective — the run's scoring routes through it:

```python
try:
    model.solve(budgeted, bounds, epochs, pop_size)
except MaxNumberOfCalls:
    ...   # budget exhausted mid-run
```

To stop a run at a budget without an exception, pass
`terminator=cm.MaxEvaluation(nfe=...)` to `solve` instead; see
[Stopping a run](../runs.md). The pre-wrapped `TargetFunction` stays the
low-level equivalent.

## When the exception fires

`MaxNumberOfCalls` is raised *inside* scoring — during an epoch's
`compute`/`apply` — and propagates out of `solve`. At that point:

- every buffer row is consistent: a vectorized block is left untouched, while
  row-by-row scoring keeps the rows it had already scored;
- a `cm.Tracker` passed as `history=` keeps the rows of the boundaries before
  the failure, and its `meta.reason` is `None`, since the run raised;
- the exception itself is a plain `Exception` with the message
  `Max number of function calls exceeded.`

```python
from cmenpy.target import MaxNumberOfCalls

tracker = cm.Tracker()
try:
    best = model.solve(budgeted, bounds, epochs, pop_size, history=tracker)
except MaxNumberOfCalls as e:
    print(f"kept {len(tracker.data)} boundaries, last nfe {tracker.data['nfe'][-1]}")
    raise
```

## Reading the NFE of a run

- **`tracker.data["nfe"]`** (`history=cm.Tracker()`) — the evaluation count at
  each kept boundary, and `tracker.trace["nfe"]` at each improvement.
- **`ctx.target.nfe`** — the same run counter, live while the run is going.

## Sizing a budget

A run scores roughly `pop_size` solutions per epoch (plus whatever your
operators score per epoch), so a first estimate is
`epochs × pop_size` evaluations. Dynamic populations (`pop_range`,
`insert`/`remove`) and multi-evaluation operators add to it — measure once
with `history=cm.Tracker()` (see [Record a run](../history.md)), then set the
cap with headroom.
