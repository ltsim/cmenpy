"""Regression tests for the 2026b2 review findings."""

import typing

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.compile.low.fallback import gufunc
from cmenpy.target import TargetFunction


def declared(field: typing.Any) -> tuple[typing.Any, list[typing.Any]]:
    """Return a function model with one field ``v`` and the values it reads."""
    seen: list[typing.Any] = []

    @cm.declare(v=field)
    def function(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        seen.append(args.v)

    return function, seen


def templated(field: typing.Any) -> typing.Any:
    class Model:
        __annotations__ = {"v": field}

        def initialize(self, ctx: typing.Any) -> None: ...

        def evolve(self, e: typing.Any, ctx: typing.Any) -> None: ...

    return cm.template(Model)


def run(model: typing.Any) -> None:
    model.solve(lambda x: 0.0, [(0, 1)], 1, 2)


@pytest.mark.parametrize(
    "default, error", [(1, TypeError), (3.0, ValueError)], ids=["type", "range"]
)
def test_declare_checks_a_default_only_when_it_is_used(
    default: typing.Any, error: type[Exception]
) -> None:
    model, seen = declared(cm.Argument[float, (0.0, 2.0), default])

    run(model(v=0.5))
    run(model(v=0.5)())

    assert seen == [0.5, 0.5]

    with pytest.raises(error):
        run(model())


def test_declare_does_not_share_a_mutable_default_between_runs() -> None:
    seen: list[list[int]] = []

    @cm.declare(v=cm.Argument[list, []])
    def function(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        args.v.append(1)
        seen.append(list(args.v))

    run(function)
    run(function)
    run(function())

    assert seen == [[1], [1], [1]]


def test_template_does_not_share_a_mutable_default_between_instances() -> None:
    field = cm.Argument[list, []]
    values: list[list[int]] = []

    @cm.template
    class Model:
        v: field

        def initialize(self, ctx: typing.Any) -> None:
            self.v.append(1)
            values.append(list(self.v))

        def evolve(self, e: typing.Any, ctx: typing.Any) -> None: ...

    run(Model())
    run(Model())

    assert values == [[1], [1]]


@pytest.mark.parametrize(
    "field, value, kind",
    [
        (cm.Argument[int], np.int64(5), int),
        (cm.Argument[int, 1], np.int64(5), int),
        (cm.Argument[float, 1.0], np.float32(2.5), float),
    ],
)
def test_template_converts_numpy_scalars_without_a_range(
    field: typing.Any, value: typing.Any, kind: type
) -> None:
    seen: list[typing.Any] = []

    @cm.template
    class Model:
        v: field

        def initialize(self, ctx: typing.Any) -> None:
            seen.append(self.v)

        def evolve(self, e: typing.Any, ctx: typing.Any) -> None: ...

    run(Model(v=value))

    assert type(seen[0]) is kind


def test_native_repair_still_orders_equal_values_by_position() -> None:
    space = cm.permutations(5, mode="native")

    assert space.correct(np.zeros(5)).tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("vectorized", [True, False])
def test_compute_accepts_a_column_of_row_indices(vectorized: bool) -> None:
    def block(x: np.ndarray) -> np.ndarray:
        return np.sum(x**2, axis=1)

    def single(x: np.ndarray) -> float:
        return float(np.sum(x**2))

    seen: list[typing.Any] = []

    @cm.declare()
    def function(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << np.zeros((4, 2))
        before = ctx.target.nfe
        pop.compute[np.array([[1], [3]])] << np.array([[1.0, 0.0], [0.0, 0.5]])
        seen.extend([ctx.target.nfe - before, ctx.buff.raw[:4, 0].tolist()])

    target = cm.vectorized_target(block) if vectorized else single
    function.solve(target, [(-1, 1)] * 2, 1, 4)

    assert seen == [2, [0.0, 1.0, 0.0, 0.25]]


@pytest.mark.parametrize("sense, worst", [("min", np.inf), ("max", -np.inf)])
def test_an_infinite_score_next_to_nan_is_recorded(sense: str, worst: float) -> None:
    target = TargetFunction(
        cm.vectorized_target(lambda x: np.array([np.nan, worst])),
        cm.Bounds([(0, 1)]),
        sense=sense,  # type: ignore[arg-type]
    )

    target.evaluate_matrix(np.array([[0.25], [0.75]]))

    assert target.best is not None
    assert target.best[0] == worst
    assert target.best[1].tolist() == [0.75]


def shift_kernel() -> typing.Any:
    @cm.reduce
    def shift(
        row: "Array[float, 'n']",
        r: "Scalar[float]",
        out: "Array[float, 'n']",
    ):
        if r > 1.0:
            out[:] = row + r
        else:
            out[:] = row - r

    return shift


def call_shift(numba: bool, r: typing.Any) -> np.ndarray:
    class Model:
        _compile_options: typing.ClassVar = {"numba": numba}
        shift = shift_kernel()

    return Model().shift(np.arange(6.0).reshape(3, 2), r)


SCALARS = [
    np.array([0.5, 2.0, 3.0]),
    [0.5, 2.0, 3.0],
    2.0,
    np.float64(0.5),
    np.array([[0.5], [2.0]]).reshape(2, 1),
]


@pytest.mark.parametrize("r", SCALARS)
def test_fallback_broadcasts_scalar_arguments(r: typing.Any) -> None:
    rows = np.arange(6.0).reshape(3, 2)
    loop = np.broadcast_shapes((3,), np.shape(r))
    values = np.broadcast_to(r, loop)
    stacked = np.broadcast_to(rows, (*loop, 2))
    expected = np.where(
        values[..., None] > 1.0,
        stacked + values[..., None],
        stacked - values[..., None],
    )

    np.testing.assert_array_equal(call_shift(False, r), expected)


@pytest.mark.skipif(not cm.HAS_NUMBA, reason="needs numba")
@pytest.mark.parametrize("r", SCALARS)
def test_fallback_matches_numba_for_scalar_arguments(r: typing.Any) -> None:
    np.testing.assert_array_equal(call_shift(False, r), call_shift(True, r))


@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_fallback_runs_a_kernel_with_a_scalar_output(
    shape: tuple[int, ...],
) -> None:
    def total(x: np.ndarray, out: np.ndarray) -> None:
        out[0] = x.sum()

    x = np.arange(np.prod(shape), dtype=float).reshape(shape)
    result = gufunc(total, "(n)->()")(x)

    assert np.shape(result) == shape[:-1]
    np.testing.assert_array_equal(result, x.sum(axis=-1))


@pytest.mark.parametrize("word", ["minimize", "MIN", ""])
def test_a_misspelled_sense_is_rejected_before_scoring(word: str) -> None:
    scored: list[float] = []

    def score(x: np.ndarray) -> float:
        scored.append(1.0)
        return 0.0

    model, _ = declared(cm.Argument[float, 1.0])

    with pytest.raises(ValueError, match="sense"):
        model.solve(score, [(-1.0, 1.0)], epochs=1, pop_size=2, sense=word)

    assert not scored
