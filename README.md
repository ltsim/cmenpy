# cmenpy

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](https://www.gnu.org/licenses/gpl-3.0)
![PyPI - Version](https://img.shields.io/pypi/v/cmenpy?style=flat-square)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/cmenpy?style=flat-square)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/cmenpy?style=flat-square)
![PyPI - Downloads](https://img.shields.io/pypi/dm/cmenpy?style=flat-square)
![Publish](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/publish.yml?style=flat-square&logo=pypi&label=Publish)
![Testing](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/test.yml?style=flat-square&logo=pytest&label=Testing)
![Typed](https://img.shields.io/github/actions/workflow/status/ltsim/cmenpy/type.yml?style=flat-square&logo=python&label=Typed)

**C**ompute **M**etaheuristic **En**gine for **P**ython (_cmenpy_ or _/siːmɛnpaɪ/_) is an extensible, flexible, and vectorized Python framework for designing and prototyping metaheuristic and population-based optimization algorithms.

It provides the clean abstractions necessary to build custom evolutionary algorithms, swarm intelligence methods, and hybrid heuristics from scratch — with absolute architectural control.

## Installation

```bash
pip install cmenpy
```

Requires Python `>=3.11`. Numba is **optional**: kernels compile when it is
installed (`pip install "cmenpy[numba]"`), and run as pure NumPy/Python when
it is not — or whenever a model asks with `numba=False`.

Writing a run history to HDF5 (`cm.HDF5`) needs the optional `hdf5` extra:
`pip install "cmenpy[hdf5]"`.

To work on cmenpy itself, see [Development setup](#development-setup).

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

See the [Quickstart](https://ltsim.github.io/cmenpy/quickstart/) for both the function (`@cm.declare`) and class (`@cm.template`) styles.

## Core pillars

- **Vectorized data structures.** Population arrays, agent states, and search spaces use a flattened, vectorized layout with no per-individual objects. Buffer views (`pop.X`, `pop.F`) interoperate with NumPy through the explicit `cm.cast(...)` helper and can be passed directly to `cmenpy` kernels, which unwrap them internally.
- **Extensible architecture.** Custom operators, mutation rules, or entirely new paradigms require overriding only a few decoupled, well-defined methods. Reusable **Operator Modules** (`@cm.module`) share kernels, helpers, and `cm.Constant` fields across models.
- **Non-monolithic flexibility.** No visualization tools or rigid loggers — just the mathematical engine and its structural flow. Stopping rules and saving a run's history are there only when you ask for them.
- **Research ready.** Licensed under the **GNU GPLv3**. Design, modify, and distribute your algorithms freely; derivative works stay open, keeping the software a public good for research and commercial development.

## Documentation

Full guides and the API reference are published at **[ltsim.github.io/cmenpy](https://ltsim.github.io/cmenpy/)**.

| Guide | Covers |
| ----- | ------ |
| [Quickstart](https://ltsim.github.io/cmenpy/quickstart/) | Solve your first problem in minutes |
| [Models](https://ltsim.github.io/cmenpy/models/) | `@cm.declare` vs `@cm.template`, the `ctx` object |
| [Build a custom model](https://ltsim.github.io/cmenpy/tutorial-custom-model/) | Step-by-step tutorial implementing your own optimizer |
| [Numba kernels](https://ltsim.github.io/cmenpy/compile/) | `@cm.precompile`, `@cm.vectorize`, `@cm.reduce` |
| [Population](https://ltsim.github.io/cmenpy/population/) | `PopulationSwarm`, buffers, selection, ranking |
| [Target functions](https://ltsim.github.io/cmenpy/target/) | Objectives, NFE budget, vectorized targets |
| [Combinatorial problems](https://ltsim.github.io/cmenpy/spaces/) | Permutations, bit vectors, integers and mixed spaces: tours, knapsacks, schedules |
| [Stopping a run](https://ltsim.github.io/cmenpy/runs/) | Terminators and callbacks |
| [Record a run](https://ltsim.github.io/cmenpy/history/) | `cm.Tracker`: run data, custom metrics, hooks and files |
| [Multiobjective runs](https://ltsim.github.io/cmenpy/target/multiobjective/) | Several objectives and the Pareto front |
| [Examples](https://ltsim.github.io/cmenpy/examples/) | Runnable algorithms in `example/` |
| [Image examples](https://ltsim.github.io/cmenpy/images/) | Thresholding, circle approximation and colour quantization |
| [Test functions](https://ltsim.github.io/cmenpy/benchmarks/) | Benchmarks with `opfunu-core` and `enoppy-core` |
| [API reference](https://ltsim.github.io/cmenpy/api/) | Full reference for every public symbol, by category |
| [Roadmap](https://ltsim.github.io/cmenpy/roadmap/) | Planned and scheduled work |
| [Changelog](https://ltsim.github.io/cmenpy/changelog/) | Release notes |

To read or edit these pages on your own machine, see
[Documentation locally](#documentation-locally).

## Development setup

You need Git, Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ltsim/cmenpy.git
cd cmenpy
# One call: `uv sync` removes the extras you leave out.
# dev: tests, type checks, linters; docs: Sphinx; benchmarks: opfunu/enoppy
uv sync --extra dev --extra docs --extra benchmarks
```

Check that everything works:

```bash
uv run --no-sync pytest          # tests
uv run --no-sync mypy            # type check (strict)
uv run --no-sync ruff check .    # lint
uv run --no-sync black .         # format
```

## Documentation locally

The site is built with [Sphinx](https://www.sphinx-doc.org/) from the Markdown
files in `docs/`. After the [development setup](#development-setup), run these
from the repository root:

| Command | What it does |
| ------- | ------------ |
| `make -C docs live` | Serve on <http://127.0.0.1:8000> and rebuild on every save |
| `make -C docs serve` | Build once, then serve on the same address |
| `make -C docs dirhtml` | Build only, into `docs/_build/dirhtml/` |
| `make -C docs latexpdf` | Build the PDF, `docs/_build/latex/cmenpy.pdf` |
| `make -C docs linkcheck` | Report broken links |
| `make -C docs clean` | Delete the build output |

Use another port with `make -C docs live SERVEPORT=9000`. The PDF also needs a
system TeX installation with `xelatex`, `latexmk` and the DejaVu fonts.

Without `make` (for example on Windows):

```bash
uv run --no-sync sphinx-autobuild -b dirhtml docs docs/_build/dirhtml
```

When you edit the documentation:

- Guides are Markdown pages under `docs/`. Add a new page to a `toctree` in
  `docs/index.md`, or the build warns that it is not included.
- The API reference is generated from docstrings (Google style). A new public
  symbol needs an entry under `docs/api/`.
- The changelog and roadmap pages come from `CHANGELOG.md` and `ROADMAP.md`;
  edit those files.
- Before pushing, build with warnings as errors, as the deployment does:
  `make -C docs dirhtml SPHINXOPTS="-W --keep-going"`.

## Contributing

Contributions are welcome: code, research, data and documentation alike.

- **Report a bug or propose a feature:**
  [open an issue](https://github.com/ltsim/cmenpy/issues/new/choose).
- **Send a change:** fork the repository and open a pull request against
  `main`.

[CONTRIBUTING.md](CONTRIBUTING.md) explains both step by step. See also the
list of [contributors](CONTRIBUTORS.md).

---

*Developed by [LTSIM](mailto:tsim@cucei.udg.mx) @ 2026. Licensed under [GNU GPLv3](LICENSE.md).*
