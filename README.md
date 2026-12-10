# cmenpy

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](https://www.gnu.org/licenses/gpl-3.0)
![PyPI - Version](https://img.shields.io/pypi/v/cmenpy?style=flat-square)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/cmenpy?style=flat-square)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/cmenpy?style=flat-square)
![PyPI - Downloads](https://img.shields.io/pypi/dm/cmenpy?style=flat-square)
![Publish](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/publish.yml?style=flat-square&logo=pypi&label=Publish)
![Testing](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/test.yml?style=flat-square&logo=pytest&label=Testing)
![Typed](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/type.yml?style=flat-square&logo=python&label=Typed)

**C**ompute **M**etaheuristic **En**gine for **P**ython (_cmenpy_, /siːmɛnpaɪ/) is a framework for writing your own metaheuristic optimizers: evolutionary algorithms, swarm methods and hybrids.

You write the step that moves the population. cmenpy runs it: it keeps the solutions in one NumPy array, counts the evaluations and returns the best solution it scored. Problems can be continuous or combinatorial (permutations, bit vectors, integers, mixed spaces), with one objective or several.

It is not a catalogue of ready-made algorithms. You build your own.

## Installation

```bash
pip install cmenpy
```

You need Python 3.11 or newer. NumPy is the only required dependency. Two extras are optional:

- `cmenpy[numba]` compiles the kernels.
- `cmenpy[hdf5]` writes run histories to HDF5.

## Quick example

```python
import numpy as np
import cmenpy as cm


@cm.declare(x=cm.Argument[int, (0, 3), 2])
def my_algorithm(args, epoch, ctx):
    pop = cm.PopulationSwarm(ctx.buff)
    pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
    for _ in epoch:  # one epoch of your operator, per iteration
        ...


best_fitness, best_x = my_algorithm(x=1).solve(
    lambda x: np.sum(x**2), cm.Bounds([(-1, 1)] * 3), epochs=150, pop_size=15
)
```

## Examples

[`example/`](example/) holds runnable programs. They are not part of the installed package, so clone the repository to run them:

```bash
git clone https://github.com/ltsim/cmenpy.git
cd cmenpy
uv sync --extra benchmarks
uv run --no-sync python example/hello_world_v1.py
```

| Where | What you find |
| ----- | ------------- |
| [`hello_world_v1.py`](example/hello_world_v1.py), [`hello_world_v2.py`](example/hello_world_v2.py) | the same model as a function and as a class |
| [`optimizers/`](example/optimizers/) | differential evolution, genetic algorithm, PSO, grey wolf, simulated annealing, random search, NSGA-II |
| [`combinatorial/`](example/combinatorial/) | travelling salesman, knapsack, vehicle routing, job shop |
| [`images/`](example/images/) | thresholding, circle approximation, colour quantization |

## Documentation

**<https://ltsim.github.io/cmenpy/>**

Start with the [Quickstart](https://ltsim.github.io/cmenpy/quickstart/). The site also has the guides on models, populations, objectives, combinatorial spaces and run history, and the API reference.

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project, run the checks and build the documentation.

---

*Developed by [LTSIM](mailto:tsim@cucei.udg.mx). Licensed under [GNU GPLv3](LICENSE.md).*
