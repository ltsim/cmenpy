"""Binding a model returns a new model; `seed` is keyword-only (issue #41)."""

import warnings

import numpy as np
import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-1, 1)])


def sphere(x):
    return float(np.sum(x**2))


def draws(seed):
    return np.random.default_rng(seed).random(3).tolist()


def template_model(seen):
    @cm.template
    class Model:
        k: cm.Argument[int, (0, 9), 1]

        def initialize(self, ctx) -> None:
            seen.append((self.k, ctx.rng.random(3).tolist()))

        def evolve(self, e, ctx) -> None:
            pass

    return Model


def declare_model(seen):
    @cm.declare(k=cm.Argument[int, (0, 9), 1])
    def model(args, epoch, ctx):
        # None when `k` was never bound.
        seen.append((getattr(args, "k", None), ctx.rng.random(3).tolist()))
        for _ in epoch:  # history is recorded as the epochs are consumed
            pass

    return model


STYLES = pytest.mark.parametrize(
    "make", [template_model, declare_model], ids=["template", "declare"]
)


def run(model, **kwargs):
    model.solve(sphere, BOUNDS, 2, 2, **kwargs)


@STYLES
def test_configurations_built_up_front_keep_their_own_fields_and_seed(make) -> None:
    seen = []
    model = make(seen)

    a = model(k=2, seed=1)
    b = model(k=7, seed=2)

    assert a is not b
    assert a is not model
    assert b is not model

    run(a)
    run(b)
    run(a)

    assert seen == [(2, draws(1)), (7, draws(2)), (2, draws(1))]


@STYLES
def test_calling_a_bound_model_leaves_it_unchanged(make) -> None:
    seen = []
    a = make(seen)(k=2, seed=1)

    b = a(k=7, seed=2)

    assert b is not a

    run(a)
    run(b)

    assert seen == [(2, draws(1)), (7, draws(2))]


def test_binding_leaves_the_template_unbound() -> None:
    model = template_model([])

    model(k=2, seed=1)

    with pytest.raises(NotImplementedError):
        run(model)


def test_binding_does_not_leak_into_the_declared_function_model() -> None:
    seen = []
    model = declare_model(seen)

    model(k=7, seed=2)
    run(model)

    k, values = seen[0]
    assert k != 7
    assert values != draws(2)


@pytest.mark.filterwarnings(
    "ignore:`debug=True`:DeprecationWarning",
    "ignore:`model.tracker`:DeprecationWarning",
)
@STYLES
def test_each_bound_model_keeps_its_own_history(make) -> None:
    model = make([])
    a = model(seed=1)
    b = model(seed=2)

    run(a, debug=True)

    assert b.tracker == []


def test_bound_templates_keep_their_own_compile_options() -> None:
    model = template_model([])

    a = model(seed=1)
    b = model(seed=1, fastmath=True)

    assert a.compile_options["fastmath"] is False
    assert b.compile_options["fastmath"] is True


@STYLES
def test_positional_seed_is_deprecated_but_still_the_seed(make) -> None:
    seen = []
    model = make(seen)

    with pytest.warns(DeprecationWarning, match="seed"):
        bound = model(7)

    run(bound)

    assert seen[0][1] == draws(7)


def test_template_positionals_after_the_seed_are_still_fields() -> None:
    # Template only: `cm.declare` has always ignored positional field values.
    seen = []
    model = template_model(seen)

    with pytest.warns(DeprecationWarning, match="seed"):
        bound = model(7, 4)

    run(bound)

    assert seen == [(4, draws(7))]


@STYLES
def test_seed_cannot_be_given_twice(make) -> None:
    model = make([])

    with pytest.raises(TypeError):
        model(7, seed=1)


@STYLES
def test_keyword_binding_warns_nothing(make) -> None:
    model = make([])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model(seed=1, k=2)
        model(k=2)
        model()


def test_rebinding_a_declare_model_keeps_its_argument_values():
    seen = []

    @cm.declare(x=cm.Argument[int, (0, 3), 2])
    def algo(args, epoch, ctx):
        seen.append(args.x)

    algo(x=3)(seed=2).solve(lambda v: float(v[0]), [(-1, 1)], 1, 2)

    assert seen == [3]
