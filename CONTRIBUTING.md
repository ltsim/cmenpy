# Contributing

Collaborate and contribute. For this software to progress, it must evolve, and that depends entirely on collective action. 

This project is a shared, borderless resource (*commons*) developed through decentralized cooperation. We operate under a strictly horizontal and democratic framework. Knowledge has no nationality, institutional boundaries, or academic hierarchies. Anyone—regardless of geographic location, academic degree, institutional affiliation, or whether they belong to LTSIM, CUCEI, or UDG—is welcome to participate and co-govern this codebase without restrictions.

---

## Ways to Contribute

All forms of contribution are fundamentally equal in value to the sustainability of this tool. You do not need to be an official member or a core software developer to make a meaningful impact:

1. **Research and Modeling:** Proposing theoretical improvements, mathematical optimization, or agent-based modeling frameworks.
2. **Data and Validation:** Sharing laboratory datasets, experimental trials, or helping with simulation calibration from any research group worldwide.
3. **Software Engineering:** Writing code, optimizing algorithms (AI, image processing, computing), fixing bugs, or writing unit tests.
4. **Documentation and Accessibility:** Improving documentation, writing tutorials, or translating content to bridge language barriers and make science accessible to everyone.

---

## Collective Workflow

To ensure cooperation remains smooth, autonomous, and free of centralized power structures, we follow these horizontal guidelines:

### 1. Open Dialogue
Before making major changes, please open an **Issue** in the repository to discuss your ideas with the collective. This open space allows for decentralized feedback and ensures we build upon mutual aid rather than duplication of effort.

### 2. General Standards
* Keep your contributions modular, clear, and well-documented so that anyone else can understand and build upon them.

### 3. Horizontal Review
* Fork the repository and submit a **Pull Request (PR)**.
* **Keep your PR brief, concise, and direct.** Do not beat around the bush; clearly state what was changed, why it was changed, and what problem it solves in as few words as possible.
* Peer review is collaborative: any member of the community can participate in validating the contributions based on reproducibility and shared quality standards.

---

## Opening an issue

1. **Search first.** Look through the [open and closed issues](https://github.com/ltsim/cmenpy/issues?q=is%3Aissue). If yours exists, add to it.
2. **Pick a template** at [New issue](https://github.com/ltsim/cmenpy/issues/new/choose):

   | Template | For | Title starts with |
   | -------- | --- | ----------------- |
   | **Bug** | something behaves wrongly | `fix` |
   | **Feature** | a new capability | `feat` |
   | **Task** | documentation, performance, CI, tests, maintenance | `docs`, `perf`, `ci`, `test`, `chore` |

3. **Write the title** as `type(scope): summary`, lowercase after the colon and without a final period. Bugs state the symptom; everything else starts with a verb.
   * `fix(population): pop.swap overwrites every row`
   * `feat(terminator): add composable stopping criteria`
   * The scope is the package or area touched, such as `model`, `kernel`, `population`, `decoder`, `bounds`, `examples`, `docs` or `publish`.
4. **Fill in the template.** For a bug, include the smallest code that reproduces it, what you expected, and your cmenpy and Python versions.

**Triage:** maintainers give each issue:

* a type: Bug, Feature or Task;
* at least one `area:` label;
* the **Priority** field: Urgent, High, Medium or Low;
* the **Effort** field: High, Medium or Low.

Priority and Effort are issue fields, not labels, and only members of the organization see them.

---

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

---

## Submitting a pull request

1. **Fork** the repository on GitHub, then clone your fork:

   ```bash
   git clone https://github.com/<your-user>/cmenpy.git
   cd cmenpy
   git remote add upstream https://github.com/ltsim/cmenpy.git
   ```

2. **Set up** the environment as described in [Development setup](#development-setup).
3. **Branch** from an up-to-date `main`. Work scheduled for a release starts from that release's branch instead, such as `upstream/release/v2026b2`:

   ```bash
   git fetch upstream
   git switch -c feature/short-description upstream/main
   ```

4. **Make the change.** Keep one topic per pull request.
   * Add or update tests in `tests/`.
   * Update the docstrings and the pages in `docs/` when behavior changes.
   * Add a line to the `Unreleased` section of `CHANGELOG.md`.
   * A new feature works with both `@cm.declare` and `@cm.template`.
   * Kernels must work with and without Numba.
   * A renamed public name keeps a deprecated alias for one release.
5. **Run the checks:**

   ```bash
   uv run --no-sync pytest
   uv run --no-sync mypy
   uv run --no-sync ruff check .
   uv run --no-sync black .        # use black, not `ruff format`
   make -C docs dirhtml SPHINXOPTS="-W --keep-going"   # if docs or docstrings changed
   ```

6. **Commit** with the same types as issue titles, for example `fix: count one evaluation per scored individual`. Mark a breaking change with `!`, as in `refactor!:`.
7. **Push** your branch and open a pull request against `ltsim/cmenpy:main`. For release work, target the release branch instead:

   ```bash
   git push -u origin feature/short-description
   ```

8. **Describe it** by filling in the pull request template: what changed, why, the type of change and the checklist. Title it like a commit, and write `Closes #<number>` so the issue closes when it merges into `main`. A merge into a release branch does not close it.
9. **Review.** The tests (with and without Numba) and the type check run on every pull request to `main` or a `release/**` branch. Linting and formatting are not checked there, so run them yourself. Answer review comments by pushing more commits to the same branch.

---

## Recognition

Once your contribution (code, data, modeling, or documentation) is integrated, please add your name to the **`CONTRIBUTORS.md`** file in strict alphabetical order. We ensure that credit and visibility are distributed equitably across the entire global collective.

* Thank you for joining us in dismantling elitism and advancing truly Open Science and Free Software across borders!

---

## Repository layout

| Path         | Contents |
| ------------ | -------- |
| `cmenpy/`    | The package. Public subpackages: `compile` (numba kernels), `model` (declaration styles), `population` (population handling), `target` (objectives), `kernel` (buffers), `bounds` (search space), `decoder` (combinatorial spaces), `context` (the `ctx` object), `functools` (comparators), `history` (run history). Public modules: `terminator`, `multiobjective`. Internal support: `epoch`, `fields`, `generator`, `hints`, `mixin`, `monitor`. `tracker` is the deprecated recorder of `debug=True`. |
| `tests/`     | Test suite mirroring the package (`pytest`) |
| `example/`   | Runnable algorithms and demos (not shipped in the wheel) |
| `docs/`      | The documentation site (Sphinx + MyST, `alabaster` theme) |

To build and preview the documentation, see [Documentation locally](#documentation-locally).
