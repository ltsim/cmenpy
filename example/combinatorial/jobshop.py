"""Job shop scheduling with an operation-based permutation.

A row ranks the ``J * M`` operations. ``JobShop.decode`` reads it as a job
sequence: the k-th time a job appears is its k-th operation. ``schedule`` starts
each operation as soon as its job and its machine are free, so every decoded
sequence is feasible and precedence holds by construction. The objective is the
makespan. The genetic algorithm (``TourMoves`` and ``Selection``) and the
random-keys Differential Evolution search the same space.
"""

import functools
import pathlib
import sys

import numpy as np
from moves import Selection, TourMoves

import cmenpy as cm


class JobShop(cm.Permutations):
    """Jobs that visit every machine once, in their own machine order."""

    def __init__(self, machines, times, mode="keys"):
        """Declare the ``(J, M)`` machine order and the ``(J, M)`` durations."""
        self.machines = np.asarray(machines)
        self.times = np.asarray(times, dtype=float)
        self.jobs, self.ops = self.times.shape

        if self.machines.shape != self.times.shape or not np.all(
            np.isin(self.machines, np.arange(self.ops))
        ):
            raise ValueError(f"Need a (J, M) order of machines 0..{self.ops - 1}.")

        super().__init__(self.jobs * self.ops, mode)

    def decode(self, x):
        """Return the job sequence: each job id appears once per operation."""
        return super().decode(x) // self.ops

    def encode(self, job_seq):
        """Return the row whose decoding is the job sequence ``job_seq``."""
        expected = np.repeat(np.arange(self.jobs), self.ops)

        if not np.array_equal(np.sort(job_seq), expected):
            raise ValueError(f"Every job must appear exactly {self.ops} times.")

        seen = np.zeros(self.jobs, dtype=int)
        operations = []

        for job in np.asarray(job_seq, dtype=int):
            operations.append(job * self.ops + seen[job])
            seen[job] += 1

        return super().encode(np.array(operations))

    def schedule(self, seq):
        """Return the ``(J, M)`` start time of every operation, as early as possible."""
        start = np.zeros(self.times.shape)
        job_free = np.zeros(self.jobs)
        machine_free = np.zeros(self.ops)
        next_op = np.zeros(self.jobs, dtype=int)

        for job in seq:
            k = next_op[job]
            m = self.machines[job, k]
            start[job, k] = max(job_free[job], machine_free[m])
            job_free[job] = machine_free[m] = start[job, k] + self.times[job, k]
            next_op[job] += 1

        return start

    def makespan(self, seq):
        """Time at which the last operation of the sequence ends."""
        return float((self.schedule(seq) + self.times).max())


def makespans(shop, seqs):
    return np.array([shop.makespan(seq) for seq in seqs])


rng = np.random.default_rng(0)
TIMES = rng.integers(1, 10, (10, 5))  # 10 jobs x 5 machines
MACHINES = np.array([rng.permutation(5) for _ in range(10)])


@cm.template
class ShopGA(TourMoves, Selection):
    pm: cm.Argument[float, (0.0, 1.0), 0.2]

    def initialize(self, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def evolve(self, e, ctx) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        children = cm.PopulationSwarm(ctx.buff.snapshot)
        X, F = pop.X[:], pop.F[:]

        a = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        b = X[self.tournament(F, 3, ctx.rng, ctx.sense)]
        kids = self.order_crossover(a, b, ctx.rng)

        mutate = ctx.rng.random(len(kids)) < self.pm
        kids[mutate] = self.reverse_segment(kids[mutate], ctx.rng)

        children.compute << kids
        self.survive(pop, children, ctx.sense)


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "optimizers" / "de"))

    from de_algorithm import DifferentialEvolution

    lower = max(TIMES.sum(0).max(), TIMES.sum(1).max())
    print(f"lower bound: {lower}")

    runs = {
        "native (GA)": (ShopGA(seed=1), "native"),
        "keys (DE)": (DifferentialEvolution(seed=1), "keys"),
    }

    for name, (model, mode) in runs.items():
        shop = JobShop(MACHINES, TIMES, mode)
        objective = cm.vectorized_target(functools.partial(makespans, shop))
        span, seq = model.solve(objective, space=shop, epochs=300, pop_size=60)
        print(f"{name:12}: makespan {span:.0f}  sequence {seq.tolist()}")
