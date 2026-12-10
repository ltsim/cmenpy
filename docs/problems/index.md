# Choosing problems for metaheuristics

A metaheuristic searches for **good** solutions by trying, comparing and
changing candidates. It does not prove that a solution is the best one. This
page helps decide whether that trade is right for your problem.

## When it fits

All of these should hold:

- A solution can be written as an ordering, a set of yes/no choices or a list
  of integers.
- One candidate can be scored quickly, because a run scores thousands.
- A good answer is useful even if nobody can show it is optimal.

And at least one of these:

- The number of candidates is far too large to try them all.
- The objective is a black box, for example a simulation, or has no structure
  an exact solver can use.
- The rules of the problem change often, and rewriting a specialized algorithm
  each time costs more than it saves.

## When it does not

- **The problem is small.** Choosing 4 of 20 items gives 4 845 candidates:
  score them all.
- **There is an efficient exact algorithm.** Shortest paths, minimum spanning
  trees and one-to-one assignment with a cost per pair are solved exactly and
  quickly.
- **The model is linear.** An integer programming solver can often solve it and
  tell you how far from optimal it is.
- **A strong dedicated solver exists.** For the symmetric travelling salesman,
  [Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html) has solved the
  TSPLIB instances to optimality.
- **You need a proof of optimality.**

No algorithm is best at everything. The
[no free lunch theorems](https://doi.org/10.1109/4235.585893) (Wolpert and
Macready, 1997) show that doing better on one class of problems is paid for on
another. Moves that use what you know about your problem matter more than the
name of the algorithm.

## From problem to model

| Problem | A solution is | Space | Moves that help |
| ------- | ------------- | ----- | --------------- |
| [Travelling salesman](travel.md) | a visiting order | `cm.permutations` | 2-opt, Or-opt, order crossover |
| [Vehicle routing](travel.md) | a customer order, cut into routes | `cm.permutations` | move or swap customers |
| [Scheduling](permutations.md) | a job order | `cm.permutations` | insert a job elsewhere |
| [Quadratic assignment](permutations.md) | a facility for each location | `cm.permutations` | swap two facilities |
| [Knapsack, set cover](combinations.md) | items taken or not | `cm.binaries` | flip, then repair |
| [Choose k of n](combinations.md) | a subset of fixed size | `cm.binaries` | swap one in, one out |
| [Integer allocation](combinations.md) | an amount per resource | `cm.integers` | step up or down |

Use `mode="native"` when you write moves for the problem. Use `mode="keys"` to
try an optimizer made for continuous problems; see
[Combinatorial problems](../spaces.md) for how both work, and
[Reusing continuous optimizers](reuse.md) for PSO and GWO.

## Compare fairly

- Run a simple baseline too: random solutions, or a greedy rule.
- Use several seeds and report the average, not the best run.
- Check small instances against an exact answer.
- Give the methods the same time. `ctx.target.nfe` counts scored solutions, but
  not the work of a local search that only computes what a move changes.
- Shuffle the order of the items in benchmark files. Some files are already
  close to a good solution, and any method that starts from the input order
  then looks like skill. With `mode="keys"`, `cm.permutations` no longer breaks
  ties by item number (issue
  [#52](https://github.com/ltsim/cmenpy/issues/52)); the `mode="native"` repair
  still orders equal values by position. Shuffling also removes the advantage of
  the input order from methods outside the library.

:::{toctree}
:hidden:

travel
permutations
combinations
reuse
:::
