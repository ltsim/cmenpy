"""Issue #54: ``cm.Argument`` and NumPy scalars; defaults in ``@cm.declare``."""

import typing

import numpy as np
import pytest

import cmenpy as cm

STYLES = pytest.mark.parametrize("style", ["template", "declare"])


def build(style: str, field: typing.Any) -> tuple[typing.Any, list[typing.Any]]:
    """Return a model with one field ``v`` and the list of values it reads."""
    seen: list[typing.Any] = []

    if style == "declare":

        @cm.declare(v=field)
        def function(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
            seen.append(args.v)

        return function, seen

    class Model:
        __annotations__ = {"v": field}

        def initialize(self, ctx: typing.Any) -> None:
            seen.append(self.v)

        def evolve(self, e: typing.Any, ctx: typing.Any) -> None:
            pass

    return cm.template(Model), seen


def read(model: typing.Any, seen: list[typing.Any]) -> typing.Any:
    model.solve(lambda x: 0.0, [(0, 1)], 1, 2)

    return seen[-1]


INT = cm.Argument[int, (0, 9), 1]
FLOAT = cm.Argument[float, (0.0, 10.0), 1.0]


@STYLES
@pytest.mark.parametrize("kind", [np.int8, np.int32, np.int64, np.uint8, np.uint64])
def test_int_fields_accept_numpy_integers(style: str, kind: type) -> None:
    model, seen = build(style, INT)
    value = read(model(v=kind(5)), seen)

    assert isinstance(value, (int, np.integer))
    assert value == 5
    assert len(range(value)) == 5
    assert np.zeros(value).shape == (5,)


@STYLES
@pytest.mark.parametrize("kind", [np.float16, np.float32, np.float64])
def test_float_fields_accept_numpy_floats(style: str, kind: type) -> None:
    model, seen = build(style, FLOAT)
    value = read(model(v=kind(2.5)), seen)

    assert isinstance(value, (float, np.floating))
    assert value == 2.5


@pytest.mark.parametrize("field", [cm.Argument[int], cm.Argument[int, 1]])
def test_declare_checks_unranged_int_fields_the_same_way(field: typing.Any) -> None:
    model, seen = build("declare", field)

    assert read(model(v=np.int64(5)), seen) == 5


@STYLES
@pytest.mark.parametrize(
    "field, value",
    [
        (INT, np.int64(10)),
        (INT, np.int64(-1)),
        (INT, 10),
        (FLOAT, np.float32(10.5)),
        (FLOAT, np.float32(-0.5)),
        (FLOAT, np.float32("nan")),
    ],
)
def test_the_range_still_applies(
    style: str, field: typing.Any, value: typing.Any
) -> None:
    model, _ = build(style, field)

    with pytest.raises(ValueError):
        model(v=value)


@STYLES
@pytest.mark.parametrize(
    "field, value",
    [
        (INT, 5.5),
        (INT, 5.0),
        (INT, np.float32(5.0)),
        (INT, np.float64(5.0)),
        (INT, np.bool_(True)),
        (INT, "5"),
        (INT, np.array([5])),
        # Ints are not widened to float fields today; unchanged.
        (FLOAT, 5),
        (FLOAT, np.int64(5)),
        (FLOAT, True),
        (FLOAT, np.bool_(True)),
    ],
)
def test_the_wrong_kind_still_raises(
    style: str, field: typing.Any, value: typing.Any
) -> None:
    model, _ = build(style, field)

    with pytest.raises(TypeError):
        model(v=value)


@STYLES
def test_a_bool_is_still_accepted_by_an_int_field(style: str) -> None:
    model, seen = build(style, INT)

    assert read(model(v=True), seen) is True


@pytest.mark.parametrize(
    "field", [cm.Argument[int, (0, 3), 2], cm.Argument[int, 2]], ids=["ranged", "plain"]
)
@pytest.mark.parametrize(
    "bind",
    [lambda m: m, lambda m: m(), lambda m: m(seed=3)],
    ids=["unbound", "called", "seeded"],
)
def test_declare_applies_the_field_default(
    field: typing.Any, bind: typing.Callable[[typing.Any], typing.Any]
) -> None:
    model, seen = build("declare", field)

    assert read(bind(model), seen) == 2


def test_declare_bound_value_wins_and_does_not_leak() -> None:
    model, seen = build("declare", cm.Argument[int, (0, 3), 2])

    assert read(model(v=3), seen) == 3
    assert read(model(), seen) == 2


@pytest.mark.parametrize("field", [cm.Argument[int], cm.Argument[int, (0, 3)]])
def test_declare_field_without_default_stays_unset(field: typing.Any) -> None:
    model, seen = build("declare", field)

    with pytest.raises(AttributeError, match="not initialized"):
        read(model(), seen)
