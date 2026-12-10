"""Custom metrics of `cm.Tracker`: `@cm.metrics`, records and diversity (#57)."""

import math

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.compile import backend

BOUNDS = cm.Bounds([(-100, 100), (-100, 100)])
POP = 4
STEPS = [[9, 5, 7, 3], [8, 2, 8, 8], [6, 6, 1, 6]]
FRONT = [
    [(0, 5), (5, 0), (3, 3), (9, 9)],
    [(1, 4), (4, 1), (8, 8), (9, 9)],
    [(0, 1), (8, 8), (8, 8), (9, 9)],
]
MIN2 = ("min", "min")
BUILTINS = {
    "epoch",
    "nfe",
    "best",
    "mean",
    "std",
    "pop_size",
    "best_index",
    "front_size",
    "wall_time",
    "elapsed",
    "stall",
    "stall_time",
}

both_styles = pytest.mark.parametrize("style", ["declare", "template"])


def first(x):
    return float(x[0])


def two(x):
    return np.array([x[0], x[1]], dtype=float)


def sphere(x):
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def build(style, steps=STEPS, after=None, seed=0):
    """Model writing ``steps[0]`` first, then ``steps[e + 1]`` per epoch.

    A step has one value per active row (copied to every variable) or one
    full row per active row. ``after(i, ctx)`` runs after each write.
    """

    def write(i, ctx):
        block = np.asarray(steps[i], dtype=float)

        if block.ndim == 1:
            block = np.tile(block[:, None], ctx.bounds.ndim)

        cm.PopulationSwarm(ctx.buff).compute << block

        if after is not None:
            after(i, ctx)

    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            write(0, ctx)

            for e in epoch:
                write(e + 1, ctx)

        return scripted(seed=seed)

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            write(0, ctx)

        def evolve(self, e, ctx) -> None:
            write(e + 1, ctx)

    return Scripted(seed=seed)


def run(metrics=None, f=first, steps=STEPS, style="template", after=None, **kwargs):
    """Solve a scripted model with a tracker and return the tracker."""
    tracker = cm.Tracker() if metrics is None else cm.Tracker(metrics=metrics)
    kwargs.setdefault("pop_size", POP)

    if "space" not in kwargs:
        kwargs.setdefault("bounds", BOUNDS)

    model = build(style, steps, after)
    model.solve(f, epochs=len(steps) - 1, history=tracker, **kwargs)

    return tracker


def extra(tracker):
    """The columns that are not built in."""
    return set(tracker.data.dtype.names) - BUILTINS


# --- declaration --------------------------------------------------------------


@pytest.mark.parametrize("form", ["bare", "called"])
def test_metrics_decorator_forms(form):
    class Body:
        @cm.metric
        def pop(self, state):
            return len(state.F)

    cls = cm.metrics(Body) if form == "bare" else cm.metrics()(Body)
    tracker = run(cls())

    assert tracker.data["epoch"].tolist() == [-1, 0, 1]
    assert tracker.data["pop"].tolist() == [4.0, 4.0, 4.0]
    assert tracker.data["pop"].dtype == np.float64


@both_styles
def test_issue_example_single_objective(style):
    @cm.module
    class ErrorMixin:
        f_opt: cm.Argument[float, 0.0]

        def error(self, best):
            return abs(best - self.f_opt)

    @cm.metrics(cm.DiversityMetrics, ErrorMixin)
    class MyMetrics:
        mu_f: cm.Record[float]

        @cm.metric
        def gap(self, state):
            return self.error(state.best)

        @cm.on_target(1e-3)
        def solved(self, event):
            return event.nfe

    def after(i, ctx):
        ctx.record(mu_f=0.5 + i)

    steps = [[9, 5, 7, 3], [8, 2, 8, 8], [6, 0, 1, 6]]
    tracker = run(MyMetrics(), steps=steps, style=style, after=after)

    assert extra(tracker) == {"diversity", "gap", "mu_f"}
    assert tracker.data["gap"].tolist() == [3.0, 2.0, 0.0]
    assert tracker.data["mu_f"].tolist() == [0.5, 1.5, 2.5]
    assert tracker.events.tolist() == [("solved", 10, 10.0)]

    shifted = run(MyMetrics(f_opt=1.0), steps=steps, style=style)

    assert shifted.data["gap"].tolist() == [2.0, 1.0, 1.0]


def test_issue_example_multiobjective():
    @cm.metrics
    class FrontMetrics:
        @cm.metric(per_objective=True)
        def spread(self, state):
            return state.archive.F.max(axis=0) - state.archive.F.min(axis=0)

        @cm.on_target(0.1, 0.2)
        def solved(self, event):
            return event.nfe

    steps = [FRONT[0], FRONT[1], [(8, 8), (0, 0), (8, 8), (9, 9)]]
    tracker = run(FrontMetrics(), f=two, steps=steps, sense=MIN2)

    assert tracker.data["spread"].shape == (3, 2)
    assert tracker.data["spread"].tolist() == [[5.0, 5.0], [5.0, 5.0], [0.0, 0.0]]
    assert tracker.events.tolist() == [("solved", 10, 10.0)]


def test_only_marked_methods_become_columns():
    @cm.module
    class Ops:
        def helper(self, state):
            return 1.0

    @cm.metrics(Ops)
    class Mine:
        def internal(self, state):
            return 2.0

        def initialize(self, state):
            return 3.0

        @cm.on_improve
        def hooked(self, event):
            return 1.0

        @cm.metric
        def total(self, state):
            return self.helper(state) + self.internal(state)

    tracker = run(Mine())

    assert extra(tracker) == {"total"}
    assert tracker.data["total"].tolist() == [3.0, 3.0, 3.0]


def test_class_body_wins_then_leftmost_mixin():
    @cm.module
    class Left:
        @cm.metric
        def both(self, state):
            return 1.0

        @cm.metric
        def shared(self, state):
            return 1.0

        def scale(self):
            return 10.0

        @cm.metric
        def scaled(self, state):
            return self.scale()

    @cm.module
    class Right:
        @cm.metric
        def both(self, state):
            return 2.0

        @cm.metric
        def shared(self, state):
            return 2.0

        @cm.metric
        def only_right(self, state):
            return 2.0

    @cm.metrics(Left, Right)
    class Mine:
        @cm.metric
        def shared(self, state):
            return 3.0

        def scale(self):
            return 30.0

    tracker = run(Mine())

    assert extra(tracker) == {"both", "shared", "scaled", "only_right"}
    assert tracker.data[0]["both"] == 1.0
    assert tracker.data[0]["shared"] == 3.0
    assert tracker.data[0]["scaled"] == 30.0
    assert tracker.data[0]["only_right"] == 2.0


def test_mixins_must_be_operator_modules():
    class Plain:
        pass

    with pytest.raises(TypeError):

        @cm.metrics(Plain)
        class Mine:
            pass


def test_fields_are_bound_and_validated_like_a_template():
    @cm.module
    class Ops:
        offset: cm.Argument[float, 1.0]

    @cm.metrics(Ops)
    class Mine:
        k: cm.Argument[int, (1, 10), 2]
        scale: cm.Constant[float, 100.0]
        calls: cm.Variable[int]
        mu: cm.Record[float]

        @cm.metric
        def value(self, state):
            return self.scale + 10 * self.k + self.offset

    assert run(Mine()).data[0]["value"] == 121.0
    assert run(Mine(k=3, offset=4.0)).data[0]["value"] == 134.0
    assert run(Mine(k=np.int64(4), numba=False)).data[0]["value"] == 141.0

    with pytest.raises(ValueError):
        Mine(k=11)

    with pytest.raises(TypeError):
        Mine(k=2.5)

    with pytest.raises(TypeError):
        Mine(scale=1.0)

    with pytest.raises(TypeError):
        Mine(mu=1.0)


@pytest.mark.parametrize("kind", ["class", "plain", "module", "number"])
def test_metrics_takes_only_an_instance_of_a_metrics_class(kind):
    @cm.metrics
    class Mine:
        pass

    class Plain:
        pass

    # Resolved outside `raises`, so a missing name is not mistaken for a pass.
    tracker_class = cm.Tracker
    value = {
        "class": Mine,
        "plain": Plain(),
        "module": cm.DiversityMetrics(),
        "number": 1,
    }[kind]

    with pytest.raises(TypeError):
        tracker_class(metrics=value)


@pytest.mark.parametrize("name", sorted(BUILTINS))
def test_metric_cannot_take_a_builtin_column_name(name):
    def value(self, state):
        return 1.0

    value.__name__ = name
    decorate = cm.metrics
    body = type("Mine", (), {name: cm.metric(value)})

    with pytest.raises(TypeError):
        decorate(body)


def test_record_cannot_take_a_builtin_column_name():
    decorate, record = cm.metrics, cm.Record

    with pytest.raises(TypeError):

        @decorate
        class Mine:
            nfe: record[float]


def test_record_and_metric_cannot_share_a_name():
    decorate, metric, record = cm.metrics, cm.metric, cm.Record

    @cm.module
    class Ops:
        @metric
        def gap(self, state):
            return 1.0

    with pytest.raises(TypeError):

        @decorate(Ops)
        class Mine:
            gap: record[float]


def test_names_starting_with_underscore_are_rejected():
    decorate, metric, record = cm.metrics, cm.metric, cm.Record

    with pytest.raises(TypeError):

        @decorate
        class Hidden:
            @metric
            def _gap(self, state):
                return 1.0

    with pytest.raises(TypeError):

        @decorate
        class HiddenRecord:
            _mu: record[float]


@pytest.mark.parametrize("order", ["metric_outside", "hook_outside"])
def test_a_method_cannot_be_both_metric_and_hook(order):
    decorate, metric, hook = cm.metrics, cm.metric, cm.on_improve

    def value(self, arg):
        return 1.0

    with pytest.raises(TypeError):
        outer, inner = (metric, hook) if order == "metric_outside" else (hook, metric)
        decorate(type("Mine", (), {"value": outer(inner(value))}))


# --- state --------------------------------------------------------------------


def test_initialize_runs_at_the_start_of_each_run():
    log = []

    @cm.metrics
    class Mine:
        boundaries: cm.Variable[int]

        def initialize(self, state):
            log.append("initialize")
            self.boundaries = 0

        @cm.metric
        def count(self, state):
            log.append("metric")
            self.boundaries += 1

            return self.boundaries

    mine = Mine()

    for _ in range(2):
        assert run(mine).data["count"].tolist() == [1.0, 2.0, 3.0]

    assert log == ["initialize", "metric", "metric", "metric"] * 2


@both_styles
def test_state_describes_the_boundary(style):
    seen = []

    @cm.metrics
    class Mine:
        @cm.metric
        def look(self, state):
            seen.append(
                (
                    state.epoch,
                    state.nfe,
                    state.X.copy(),
                    state.F.copy(),
                    state.best,
                    state.bounds.lows.tolist(),
                    state.space,
                    state.sense,
                    state.archive,
                )
            )

            return 0.0

    run(Mine(), style=style)

    assert [s[0] for s in seen] == [-1, 0, 1]
    assert [s[1] for s in seen] == [4, 8, 12]
    assert [s[4] for s in seen] == [3.0, 2.0, 1.0]

    for (_, _, X, F, _, lows, space, sense, archive), step in zip(seen, STEPS):
        assert F.tolist() == step
        assert X.tolist() == [[v, v] for v in step]
        assert lows == [-100.0, -100.0]
        assert space is None
        assert sense == "min"
        assert archive is None


def test_state_holds_only_the_active_rows():
    seen = []

    @cm.metrics
    class Mine:
        @cm.metric
        def size(self, state):
            seen.append(state.F.tolist())

            return len(state.X)

    @cm.template
    class Shrink:
        def initialize(self, ctx) -> None:
            pop = cm.PopulationSwarm(ctx.buff)
            pop.compute << np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]])
            pop.remove(1)

        def evolve(self, e, ctx) -> None:
            pass

    tracker = cm.Tracker(metrics=Mine())
    Shrink(seed=0).solve(first, BOUNDS, 1, POP, pop_range=(2, 4), history=tracker)

    assert tracker.data["size"].tolist() == [3.0, 3.0]
    assert seen == [[1.0, 3.0, 4.0]] * 2


def test_state_is_read_only_and_hides_the_objective_and_generator():
    rejected = []

    @cm.metrics
    class Mine:
        @cm.metric
        def attack(self, state):
            for array in (state.X, state.F):
                try:
                    array[0] = -50.0
                except ValueError:
                    rejected.append("array")

            try:
                state.nfe = 0
            except (AttributeError, TypeError):
                rejected.append("attribute")

            hidden = ("rng", "objective", "target")

            return float(any(hasattr(state, name) for name in hidden))

    model = build("template")
    tracker = cm.Tracker(metrics=Mine())
    fitness, solution = model.solve(first, BOUNDS, 2, POP, history=tracker)

    assert rejected == ["array", "array", "attribute"] * 3
    assert tracker.data["attack"].tolist() == [0.0, 0.0, 0.0]
    assert (fitness, solution.tolist()) == (1.0, [1.0, 1.0])


def test_state_of_a_multiobjective_run():
    seen = []

    @cm.metrics
    class Mine:
        @cm.metric
        def size(self, state):
            seen.append(
                (
                    state.best,
                    state.F.shape,
                    state.sense,
                    state.archive.F,
                    state.archive.X,
                )
            )

            return len(state.archive.F)

    model = build("template", FRONT)
    tracker = cm.Tracker(metrics=Mine())
    F, X = model.solve(two, BOUNDS, 2, POP, sense=MIN2, history=tracker)

    for best, shape, sense, _, _ in seen:
        assert math.isnan(best)
        assert shape == (POP, 2)
        assert tuple(sense) == MIN2

    np.testing.assert_array_equal(seen[-1][3], F)
    np.testing.assert_array_equal(seen[-1][4], X)
    assert tracker.data["size"][-1] == len(F)


def test_state_carries_the_space():
    space = cm.Binaries(3)
    seen = []

    @cm.metrics
    class Mine:
        @cm.metric
        def same(self, state):
            seen.append(state.space)

            return 0.0

    run(Mine(), steps=[np.full((POP, 3), 0.7)] * 2, space=space)

    assert seen == [space, space]


def test_per_objective_has_one_value_per_objective():
    @cm.metrics
    class Mine:
        @cm.metric(per_objective=True)
        def lowest(self, state):
            return state.F.min(axis=0)

    tracker = run(Mine(), f=two, steps=FRONT, sense=MIN2)

    assert tracker.data["lowest"].shape == (3, 2)
    assert tracker.data["lowest"].tolist() == [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def test_per_objective_is_a_scalar_column_with_one_objective():
    @cm.metrics
    class Mine:
        @cm.metric(per_objective=True)
        def scalar(self, state):
            return state.F.min(axis=0)

        @cm.metric(per_objective=True)
        def vector(self, state):
            return np.atleast_1d(state.best)

    tracker = run(Mine())

    assert tracker.data["scalar"].shape == (3,)
    assert tracker.data["vector"].shape == (3,)
    assert tracker.data["vector"].tolist() == [3.0, 2.0, 1.0]


# --- ctx.record ---------------------------------------------------------------


@both_styles
def test_record_fills_the_row_of_the_next_boundary(style):
    @cm.module
    class Ops:
        cr: cm.Record[float]

    @cm.metrics(Ops)
    class Mine:
        mu: cm.Record[float]
        never: cm.Record[float]

    def after(i, ctx):
        if i == 0:
            ctx.record(mu=1.0, cr=np.float64(0.25))
        elif i == 2:
            ctx.record(mu=2.0)
            ctx.record(mu=3.0)
            ctx.record(cr=4)

    data = run(Mine(), style=style, after=after).data

    assert extra(run(Mine())) == {"mu", "cr", "never"}
    np.testing.assert_array_equal(data["mu"], [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(data["cr"], [0.25, np.nan, 4.0])
    assert np.isnan(data["never"]).all()
    assert data["mu"].dtype == np.float64


@both_styles
@pytest.mark.parametrize("name", ["other", "gap", "nfe"])
def test_record_rejects_an_undeclared_name(style, name):
    @cm.metrics
    class Mine:
        mu: cm.Record[float]

        @cm.metric
        def gap(self, state):
            return 0.0

    def after(i, ctx):
        ctx.record(**{name: 1.0})

    with pytest.raises(ValueError):
        run(Mine(), style=style, after=after)


@both_styles
def test_record_raises_on_a_tracker_without_metrics(style):
    def after(i, ctx):
        ctx.record(mu=1.0)

    with pytest.raises(ValueError):
        run(style=style, after=after)


@both_styles
def test_record_does_nothing_without_a_tracker(style):
    seen = []

    def after(i, ctx):
        seen.append(ctx.recording)
        ctx.record(anything=1.0)

    build(style, after=after).solve(first, BOUNDS, 2, POP)

    assert seen == [False] * 3
    assert all(isinstance(value, bool) for value in seen)


@both_styles
def test_recording_is_true_with_a_tracker(style):
    seen = []

    run(style=style, after=lambda i, ctx: seen.append(ctx.recording))

    assert seen == [True] * 3
    assert all(isinstance(value, bool) for value in seen)


# --- diversity ----------------------------------------------------------------


def diversity(rows, low, up):
    """Mean distance to the centroid after scaling every dimension to [0, 1]."""
    scaled = (np.asarray(rows, dtype=float) - low) / (np.asarray(up) - low)

    return np.linalg.norm(scaled - scaled.mean(axis=0), axis=1).mean()


def diversity_only():
    @cm.metrics(cm.DiversityMetrics)
    class Diversity:
        pass

    return Diversity()


def test_diversity_is_normalized_by_the_bounds():
    low, up = [0.0, -1.0], [10.0, 1.0]
    steps = [
        [[0, -1], [10, 1], [0, 1], [10, -1]],
        [[1, 0], [2, 0.5], [3, -0.5], [9, 1]],
        [[4, 0.5]] * 4,
    ]
    tracker = run(diversity_only(), steps=steps, bounds=cm.Bounds(list(zip(low, up))))

    assert extra(tracker) == {"diversity"}
    assert tracker.data["diversity"] == pytest.approx(
        [diversity(step, low, up) for step in steps]
    )
    assert tracker.data["diversity"][-1] == pytest.approx(0.0, abs=1e-12)


def test_diversity_ignores_inactive_rows():
    rows = np.array([[0.0, 0], [90, 90], [10, 20], [30, 40]])

    @cm.template
    class Shrink:
        def initialize(self, ctx) -> None:
            pop = cm.PopulationSwarm(ctx.buff)
            pop.compute << rows
            pop.remove(1)

        def evolve(self, e, ctx) -> None:
            pass

    tracker = cm.Tracker(metrics=diversity_only())
    Shrink(seed=0).solve(first, BOUNDS, 1, POP, pop_range=(2, 4), history=tracker)

    assert tracker.data["diversity"][0] == pytest.approx(
        diversity(rows[[0, 2, 3]], -100.0, [100.0, 100.0])
    )


def test_diversity_of_native_bits():
    bits = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 1]], dtype=float)
    space = cm.Binaries(3, mode="native")
    tracker = run(diversity_only(), steps=[bits] * 2, space=space)

    assert tracker.data["diversity"][0] == pytest.approx(
        diversity(bits, 0.0, [1.0] * 3)
    )


@pytest.mark.parametrize("kind", ["integers", "binaries", "permutations"])
def test_diversity_is_measured_on_decoded_solutions(kind):
    """Different keys that decode to one solution have no diversity."""
    space, rows = {
        "integers": (cm.Integers(0, 5, n_vars=2), [[1.6, 3], [2, 3.4], [2.4, 2.6]]),
        "binaries": (cm.Binaries(2), [[0.6, 0.1], [0.9, 0.4], [0.7, 0.2]]),
        "permutations": (cm.Permutations(2), [[0.1, 0.2], [0.3, 0.9], [0.0, 1.0]]),
    }[kind]
    rows = [*rows, rows[0]]
    tracker = run(diversity_only(), steps=[rows] * 2, space=space)

    assert tracker.data["diversity"] == pytest.approx([0.0, 0.0], abs=1e-12)


# --- the run is unchanged -----------------------------------------------------


@both_styles
def test_metrics_and_hooks_do_not_change_the_run(style):
    def step(ctx):
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)
        ctx.record(mu=1.0)

    if style == "declare":

        @cm.declare()
        def search(args, epoch, ctx):
            step(ctx)

            for _ in epoch:
                step(ctx)

        model = search(seed=7)
    else:

        @cm.template
        class Search:
            def initialize(self, ctx) -> None:
                step(ctx)

            def evolve(self, e, ctx) -> None:
                step(ctx)

        model = Search(seed=7)

    @cm.metrics(cm.DiversityMetrics)
    class Mine:
        mu: cm.Record[float]

        def initialize(self, state):
            np.random.default_rng().random()

        @cm.metric
        def ranked(self, state):
            return np.sort(state.F)[0] + state.X.copy().sum()

        @cm.on_improve
        def improved(self, event):
            return event.best

        @cm.on_nfe(13)
        def early(self, event):
            return event.best

        @cm.on_target(1e9)
        def solved(self, event):
            return event.nfe

    calls = []

    def counted(x):
        calls.append(1)

        return sphere(x)

    plain = model.solve(counted, BOUNDS, 10, 8)
    plain_calls = len(calls)
    calls.clear()
    tracker = cm.Tracker(metrics=Mine())
    tracked = model.solve(counted, BOUNDS, 10, 8, history=tracker)

    assert tracked.fitness == plain.fitness
    np.testing.assert_array_equal(tracked.solution, plain.solution)
    assert len(calls) == plain_calls == 88
    assert len(tracker.data) == 11


# --- kernels ------------------------------------------------------------------


@pytest.mark.parametrize(
    "numba",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not backend.HAS_NUMBA, reason="needs the numba backend"
            ),
        ),
    ],
)
def test_kernels_work_in_metrics_classes_and_mixins(numba):
    @cm.module
    class Ops:
        @cm.vectorize
        def square(x: "Scalar[float]") -> "Scalar[float]":
            return x * x

        @cm.reduce("(n),()->(n)")
        def scale(
            row: "Array[float, 'n']",
            factor: "Scalar[float]",
            out: "Array[float, 'n']",
        ):
            for i in range(row.shape[0]):
                out[i] = factor * row[i]

    @cm.metrics(Ops)
    class Mine:
        @cm.precompile
        def largest(values: "Array[float, 1]"):
            return values.max()

        @cm.metric
        def biggest_norm(self, state):
            # The state arrays are read-only; kernels get their own copy.
            return self.largest(self.scale(self.square(state.X.copy()), 2.0).ravel())

    tracker = run(Mine(numba=numba))

    assert tracker.data["biggest_norm"].tolist() == [162.0, 128.0, 72.0]
