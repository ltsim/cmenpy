# Scheduling and assignment

Many problems that have nothing to do with travel are also solved by an
ordering. What differs is **what the order means**, and so which changes keep
the good parts of a solution.

| Problem | The permutation says | What matters | Useful move |
| ------- | -------------------- | ------------ | ----------- |
| Flow shop scheduling | the order jobs are processed | which job comes before which | take a job out, insert it elsewhere |
| Single machine with due dates | the order jobs are processed | position in time | insert or swap |
| Quadratic assignment | which facility sits at each location | absolute position | swap two facilities |
| Travelling salesman | the order cities are visited | which cities are neighbours | 2-opt, Or-opt |

## Flow shop

Every job passes through the machines in the same order. Find the job order
that finishes soonest.

```python
import numpy as np
import cmenpy as cm

times = np.random.default_rng(0).integers(1, 100, (20, 5))  # jobs x machines


def makespan(order):
    done = np.zeros(times.shape[1])

    for job in order:
        finish = 0
        for machine, duration in enumerate(times[job]):
            finish = max(finish, done[machine]) + duration
            done[machine] = finish

    return done[-1]


@cm.template
class InsertSearch:
    """Move one job elsewhere and keep the change unless it is worse."""

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        rows = pop.X[:].copy()

        for i, row in enumerate(rows):
            a, b = ctx.rng.choice(len(row), 2, replace=False)
            rows[i] = np.insert(np.delete(row, a), b, row[a])

        trial.compute << rows
        keep = trial.F[:] <= pop.F[:]
        pop.assign[keep] << trial.access[keep]


best, order = InsertSearch(seed=1).solve(
    makespan,
    space=cm.permutations(len(times), mode="native"),
    epochs=300,
    pop_size=20,
)

print(best, "lower bound:", times.sum(0).max())
```

No machine can finish before it has done all of its own work, which gives the
lower bound. It tells you how much could still be gained, at most.

## Job shop

Each job visits the machines in its own order. The permutation ranks the
operations, and the decoder reads it as a job sequence: the k-th time a job
appears is its k-th operation. Scheduling each operation as early as its job
and machine allow keeps every decoded sequence feasible. The full example,
with a genetic algorithm and random-keys Differential Evolution on the same
space, is `example/combinatorial/jobshop.py`. The space is a subclass of
`cm.Permutations` with one row entry per operation, so both modes work.

## Vehicle routing

The permutation orders the customers, a giant tour. The decoder cuts it into
routes: a truck returns to the depot before a customer that would overflow its
capacity. The objective is the length of the closed walk through the depot, so
the same moves that improve a tour improve the routes. The full example is
`example/combinatorial/cvrp.py`, also a subclass of `cm.Permutations`. Routes
are only ever produced by the decoder, never supplied as input.

## Quadratic assignment

Place facilities so that those exchanging much material are close. The same
model works with another objective; swapping two entries is the natural move.

```python
import numpy as np

rng = np.random.default_rng(0)
flow = rng.integers(0, 10, (8, 8))
distance = rng.integers(1, 10, (8, 8))


def cost(facility_at):  # facility_at[location]
    return (flow[np.ix_(facility_at, facility_at)] * distance).sum()
```

For crossover, `TourMoves.order_crossover` in
`example/combinatorial/moves.py` keeps relative order, which suits scheduling.
It does not keep absolute positions, so test it against swaps alone before
using it for assignment.
