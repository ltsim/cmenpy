"""A kernel calling another kernel (#55).

These run with and without numba; the tests that need compilation skip when it
is absent.
"""

import os
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.compile import backend

REPO_ROOT = Path(__file__).resolve().parents[1]

needs_numba = pytest.mark.skipif(
    not backend.HAS_NUMBA, reason="needs the numba backend"
)

# Swapped for ``numba.prange`` when a kernel of this module is compiled.
prange = range


@cm.precompile
def _double(x):
    return 2.0 * x


@cm.precompile
def _quad(x):
    return _double(_double(x))


@cm.precompile
def _double_for_python(x):
    return 2.0 * x


@cm.precompile(numba=False)
def _quad_python(x):
    return _double_for_python(_double_for_python(x))


@cm.precompile
def _double_for_method(x):
    return 2.0 * x


def test_kernel_calls_module_level_kernel() -> None:
    assert _quad(1.5) == 6.0


def test_python_caller_never_compiles_its_callee() -> None:
    assert _quad_python(1.5) == 6.0
    assert _double_for_python._cache == {}


def test_kernel_calls_closure_kernel() -> None:
    @cm.precompile
    def double(x):
        return 2.0 * x

    @cm.precompile
    def quad(x):
        return double(double(x))

    assert quad(1.5) == 6.0


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"numba": True}, marks=needs_numba, id="numba"),
        pytest.param({"numba": False}, id="python"),
        pytest.param({"parallel": True}, id="parallel"),
    ],
)
def test_method_kernel_calls_module_level_kernel(
    options: dict[str, typing.Any],
) -> None:
    @cm.template
    class Model:
        def initialize(self, ctx) -> None:
            pop = cm.PopulationSwarm(ctx.buff)
            pop.compute << np.full((pop.size, ctx.bounds.ndim), 2.0)

        def evolve(self, e, ctx) -> None:
            pop = cm.PopulationSwarm(ctx.buff)
            pop.compute << self.halve(pop.X[: pop.size])

        @cm.precompile(parallel=True)
        def halve(X: "Array[float, 2]"):
            out = np.empty_like(X)

            for i in prange(X.shape[0]):
                out[i] = _double_for_method(_double_for_method(X[i])) * 0.125

            return out

    _double_for_method._cache.clear()
    model = Model(seed=1, **options)
    fitness, x = model.solve(
        lambda v: float(np.sum(v**2)), cm.Bounds[(-1, 1), (-1, 1)], 1, 3
    )

    assert fitness == pytest.approx(2.0)
    np.testing.assert_allclose(x, [1.0, 1.0])

    if options.get("numba") is False:
        assert _double_for_method._cache == {}


def test_module_prange_is_linked_only_at_compile_time(tmp_path: Path) -> None:
    """Importing needs no numba; compiling turns ``prange = range`` into a parfor."""
    (tmp_path / "prange_kernels.py").write_text(
        "import numpy as np\n"
        "import cmenpy as cm\n"
        "prange = range\n"
        "@cm.precompile(parallel=True)\n"
        "def twice(x):\n"
        "    out = np.empty(x.shape[0])\n"
        "    for i in prange(x.shape[0]):\n"
        "        out[i] = 2.0 * x[i]\n"
        "    return out\n",
        encoding="utf-8",
    )
    script = (
        "import sys\n"
        "import numpy as np\n"
        "import cmenpy as cm\n"
        "import prange_kernels as k\n"
        "assert 'numba' not in sys.modules\n"
        "assert list(k.twice(np.arange(4.0))) == [0.0, 2.0, 4.0, 6.0]\n"
        "assert k.prange is range\n"
        "if cm.HAS_NUMBA:\n"
        "    compiled = k.twice.numba_object()\n"
        "    metadata = compiled.get_metadata(compiled.signatures[0])\n"
        "    count = metadata['parfor_diagnostics'].count_parfors()\n"
        "    assert count == 1, f'parfors: {count}'\n"
    )

    path = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": path},
        check=False,
    )

    assert result.returncode == 0, result.stderr


@needs_numba
def test_callee_config_is_part_of_the_cache_key() -> None:
    """The caller's own options match here, but its callee's do not."""

    @cm.precompile(parallel=True)
    def callee(x):
        return 2.0 * x

    @cm.precompile
    def caller(x):
        return callee(x)

    serial = caller.compile({"numba": True, "parallel": False})
    parallel = caller.compile({"numba": True, "parallel": True})

    assert serial is not parallel
    assert caller.compile({"numba": True, "parallel": True}) is parallel
    assert len(callee._cache) == 2


@needs_numba
def test_compiled_caller_rejects_python_only_callee() -> None:
    @cm.precompile(numba=False)
    def python_only(x):
        return 2.0 * x

    @cm.precompile
    def compiled_caller(x):
        return python_only(x)

    with pytest.raises(TypeError) as error:
        compiled_caller(1.0)

    assert "python_only" in str(error.value)
    assert "compiled_caller" in str(error.value)


@needs_numba
def test_mutually_recursive_kernels_are_rejected() -> None:
    @cm.precompile
    def ping(n):
        return pong(n - 1) if n > 0 else 0

    @cm.precompile
    def pong(n):
        return ping(n - 1) if n > 0 else 1

    with pytest.raises(TypeError, match="recursive kernels are not supported"):
        ping(3)
