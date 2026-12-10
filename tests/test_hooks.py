"""Metrics hooks: `cm.on_improve`, `cm.on_nfe` and `cm.on_target` (#57).

One ``pop.compute << rows`` is one evaluated block, whether the target scores
it in one call or row by row.
"""

import math

import numpy as np
import pytest

import cmenpy as cm

BOUNDS = cm.Bounds([(-100, 100), (-100, 100)])
POP = 4
STEPS = [[9, 5, 7, 3], [8, 1, 8, 8], [8, 8, 8, 0]]
FRONT = [
    [(2, 2), (1, 3), (3, 3), (4, 4)],
    [(5, 5), (6, 6), (7, 7), (8, 8)],
    [(9, 9), (0, 0), (9, 9), (9, 9)],
]
MIN2 = ("min", "min")

both_styles = pytest.mark.parametrize("style", ["declare", "template"])
both_kinds = pytest.mark.parametrize("kind", ["row", "block"])


class Counted:
    """Score a solution as its first ``m`` variables and count the rows scored."""

    def __init__(self, kind="row", m=1):
        self.calls = 0
        self.col = 0 if m == 1 else slice(0, m)
        self.target = cm.vectorized_target(self.block) if kind == "block" else self.row

    def row(self, x):
        self.calls += 1

        return np.asarray(x, dtype=float)[self.col]

    def block(self, x):
        self.calls += len(x)

        return np.asarray(x, dtype=float)[:, self.col]


def build(style, steps):
    """Model writing ``steps[0]`` first, then ``steps[e + 1]`` per epoch."""

    def write(i, ctx):
        block = np.asarray(steps[i], dtype=float)

        if block.ndim == 1:
            block = np.tile(block[:, None], ctx.bounds.ndim)

        cm.PopulationSwarm(ctx.buff).compute << block

    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            write(0, ctx)

            for e in epoch:
                write(e + 1, ctx)

        return scripted(seed=0)

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            write(0, ctx)

        def evolve(self, e, ctx) -> None:
            write(e + 1, ctx)

    return Scripted(seed=0)


def run(metrics, steps=STEPS, style="template", kind="row", counted=None, **kwargs):
    """Solve a scripted model with a tracker and return the tracker."""
    m = len(kwargs["sense"]) if isinstance(kwargs.get("sense"), tuple) else 1
    counted = counted or Counted(kind, m)
    tracker = cm.Tracker(metrics=metrics)
    build(style, steps).solve(
        counted.target, BOUNDS, len(steps) - 1, POP, history=tracker, **kwargs
    )

    return tracker


# --- events -------------------------------------------------------------------


def test_events_are_a_structured_array():
    @cm.metrics
    class Mine:
        @cm.on_nfe(1000)
        def late(self, event):
            return 1.0

    events = run(Mine()).events

    assert events.dtype.names == ("name", "nfe", "value")
    assert len(events) == 0


def test_none_stores_nothing_and_zero_is_stored():
    calls = []

    @cm.metrics
    class Mine:
        @cm.on_nfe(2)
        def silent(self, event):
            calls.append(event.nfe)

        @cm.on_nfe(3)
        def zero(self, event):
            return 0

    assert run(Mine()).events.tolist() == [("zero", 3, 0.0)]
    assert calls == [2]


@both_kinds
def test_events_are_sorted_by_nfe_then_declaration_order(kind):
    @cm.metrics
    class Mine:
        @cm.on_nfe(6)
        def later(self, event):
            return 1.0

        @cm.on_nfe(2)
        def zeta(self, event):
            return 2.0

        @cm.on_target(5.0)
        def mid(self, event):
            return 3.0

        @cm.on_nfe(2)
        def alpha(self, event):
            return 4.0

    events = run(Mine(), kind=kind).events

    assert events[["name", "nfe"]].tolist() == [
        ("zeta", 2),
        ("mid", 2),
        ("alpha", 2),
        ("later", 6),
    ]


def test_hooks_fire_again_on_the_next_run():
    @cm.metrics
    class Mine:
        @cm.on_nfe(3)
        def third(self, event):
            return event.best

        @cm.on_target(1.0)
        def solved(self, event):
            return event.nfe

        @cm.on_improve
        def improved(self, event):
            return event.best

    mine = Mine()
    first, second = run(mine).events.tolist(), run(mine).events.tolist()

    assert first == second
    assert [name for name, _, _ in first] == [
        "third",
        "improved",
        "solved",
        "improved",
        "improved",
    ]


def test_hooks_of_mixins_and_the_override_order():
    @cm.module
    class Left:
        @cm.on_nfe(1)
        def shared(self, event):
            return 1.0

        @cm.on_nfe(2)
        def inherited(self, event):
            return 2.0

    @cm.module
    class Right:
        @cm.on_nfe(1)
        def shared(self, event):
            return 3.0

    @cm.metrics(Left, Right)
    class Mine:
        pass

    @cm.metrics(Left)
    class Override:
        @cm.on_nfe(3)
        def shared(self, event):
            return 4.0

    assert run(Mine()).events.tolist() == [("shared", 1, 1.0), ("inherited", 2, 2.0)]
    assert run(Override()).events.tolist() == [
        ("inherited", 2, 2.0),
        ("shared", 3, 4.0),
    ]


def test_hooks_do_not_add_data_columns():
    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            return 1.0

    assert "improved" not in run(Mine()).data.dtype.names


def test_event_is_read_only():
    rejected = []

    @cm.metrics
    class Mine:
        @cm.on_nfe(1)
        def attack(self, event):
            for name in ("epoch", "nfe", "best", "archive"):
                try:
                    setattr(event, name, 0)
                except (AttributeError, TypeError):
                    rejected.append(name)

    run(Mine())

    assert rejected == ["epoch", "nfe", "best", "archive"]


# --- on_improve ---------------------------------------------------------------


@both_styles
@both_kinds
def test_on_improve_fires_once_per_improving_block(style, kind):
    seen = []

    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            seen.append((event.epoch, event.archive))

            return event.best

    # Row 2, row 6, nothing (a tie only), row 15.
    steps = [[9, 3, 7, 5], [4, 2, 6, 6], [2, 2, 5, 5], [8, 8, 1, 9]]
    events = run(Mine(), steps=steps, style=style, kind=kind).events

    assert events.tolist() == [
        ("improved", 2, 3.0),
        ("improved", 6, 2.0),
        ("improved", 15, 1.0),
    ]
    assert seen == [(-1, None), (0, None), (2, None)]


def test_on_improve_follows_the_sense():
    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            return event.best

    events = run(Mine(), sense="max").events

    assert events.tolist() == [("improved", 1, 9.0)]


@both_kinds
def test_hooks_run_after_the_evaluated_block(kind):
    counted = Counted(kind)
    scored = []

    @cm.metrics
    class Mine:
        @cm.on_nfe(2)
        def second(self, event):
            scored.append(counted.calls)

            return event.nfe

        @cm.on_target(5.0)
        def solved(self, event):
            scored.append(counted.calls)

            return event.nfe

    events = run(Mine(), kind=kind, counted=counted).events

    assert scored == [4, 4]
    assert events.tolist() == [("second", 2, 2.0), ("solved", 2, 2.0)]


@both_kinds
def test_on_improve_with_several_objectives_follows_the_archive(kind):
    seen = []

    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            seen.append((math.isnan(event.best), event.epoch, event.archive.F.tolist()))

            return len(event.archive.F)

    events = run(Mine(), steps=FRONT, kind=kind, sense=MIN2).events

    assert events.tolist() == [("improved", 2, 2.0), ("improved", 10, 1.0)]
    assert [s[:2] for s in seen] == [(True, -1), (True, 1)]
    assert sorted(seen[0][2]) == [[1.0, 3.0], [2.0, 2.0]]
    assert seen[1][2] == [[0.0, 0.0]]


@both_kinds
@pytest.mark.parametrize("sense", ["min", MIN2])
def test_each_compute_of_an_epoch_is_its_own_block(kind, sense):
    m = 1 if sense == "min" else 2
    counted = Counted(kind, m)
    improved, scored = [], []

    @cm.metrics
    class Mine:
        @cm.on_improve
        def better(self, event):
            front = None if m == 1 else event.archive.F.tolist()
            improved.append((event.epoch, front))

            return event.nfe

        @cm.on_nfe(5)
        def fifth(self, event):
            scored.append(counted.calls)

    def write(ctx, value):
        cm.PopulationSwarm(ctx.buff).compute << np.full((POP, 2), value)

    @cm.template
    class Twice:
        def initialize(self, ctx) -> None:
            write(ctx, 9.0)

        def evolve(self, e, ctx) -> None:
            write(ctx, 4.0)
            write(ctx, 2.0)

    tracker = cm.Tracker(metrics=Mine())
    Twice(seed=0).solve(counted.target, BOUNDS, 1, POP, sense=sense, history=tracker)

    assert tracker.events["nfe"].tolist() == [1, 5, 9]
    assert scored == [8]
    assert [epoch for epoch, _ in improved] == [-1, 0, 0]

    if m == 2:
        assert [front for _, front in improved] == [[[v, v]] for v in (9, 4, 2)]


# --- on_nfe -------------------------------------------------------------------


@both_styles
@both_kinds
def test_on_nfe_sees_the_best_up_to_that_evaluation(style, kind):
    seen = {}

    @cm.metrics
    class Mine:
        def note(self, event):
            seen[event.nfe] = (event.epoch, event.archive)

            return event.best

        @cm.on_nfe(2)
        def a(self, event):
            return self.note(event)

        @cm.on_nfe(5)
        def b(self, event):
            return self.note(event)

        @cm.on_nfe(6)
        def c(self, event):
            return self.note(event)

        @cm.on_nfe(12)
        def d(self, event):
            return self.note(event)

        @cm.on_nfe(13)
        def never(self, event):
            return self.note(event)

    events = run(Mine(), style=style, kind=kind).events

    assert events.tolist() == [
        ("a", 2, 5.0),
        ("b", 5, 3.0),
        ("c", 6, 1.0),
        ("d", 12, 0.0),
    ]
    assert seen == {2: (-1, None), 5: (0, None), 6: (0, None), 12: (1, None)}


def test_on_nfe_best_follows_the_sense():
    @cm.metrics
    class Mine:
        @cm.on_nfe(2)
        def second(self, event):
            return event.best

    events = run(Mine(), steps=[[3, 5, 9, 1]] * 2, sense="max").events

    assert events.tolist() == [("second", 2, 5.0)]


def test_on_nfe_with_several_objectives():
    @cm.metrics
    class Mine:
        @cm.on_nfe(6)
        def sixth(self, event):
            assert math.isnan(event.best)

            return len(event.archive.F)

    events = run(Mine(), steps=FRONT, kind="block", sense=MIN2).events

    assert events.tolist() == [("sixth", 6, 2.0)]


@both_kinds
def test_hooks_in_a_block_cut_by_the_budget(kind):
    counted = Counted(kind)

    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            return event.best

        @cm.on_nfe(6)
        def last(self, event):
            return event.best

        @cm.on_nfe(7)
        def beyond(self, event):
            return event.best

        @cm.on_target(0.0)
        def unreached(self, event):
            return event.nfe

    events = run(
        Mine(),
        steps=[[9, 5, 7, 3], [8, 1, 0, 0]],
        counted=counted,
        terminator=cm.MaxEvaluation(nfe=6),
    ).events

    assert counted.calls == 6
    assert events.tolist() == [
        ("improved", 4, 3.0),
        ("improved", 6, 1.0),
        ("last", 6, 1.0),
    ]


# --- on_target ----------------------------------------------------------------


@both_styles
@both_kinds
def test_on_target_fires_once_at_the_first_row_reaching_it(style, kind):
    seen = []

    @cm.metrics
    class Mine:
        @cm.on_target(2.0)
        def solved(self, event):
            seen.append((event.epoch, event.archive))

            return event.nfe

    steps = [[9, 5, 7, 3], [8, 2, 1, 8], [0, 0, 0, 0]]
    events = run(Mine(), steps=steps, style=style, kind=kind).events

    assert events.tolist() == [("solved", 6, 6.0)]
    assert seen == [(0, None)]


def test_on_target_during_initialization():
    @cm.metrics
    class Mine:
        @cm.on_target(7.0)
        def solved(self, event):
            return event.epoch

    assert run(Mine()).events.tolist() == [("solved", 2, -1.0)]


@both_kinds
def test_on_target_follows_the_sense(kind):
    @cm.metrics
    class Mine:
        @cm.on_target(7.0)
        def solved(self, event):
            return event.nfe

    steps = [[1, 3, 2, 0], [4, 7, 9, 2]]
    events = run(Mine(), steps=steps, kind=kind, sense="max").events

    assert events.tolist() == [("solved", 6, 6.0)]


@both_kinds
def test_on_target_needs_every_objective_in_one_row(kind):
    @cm.metrics
    class Mine:
        @cm.on_target(1.0, 2.0)
        def solved(self, event):
            assert math.isnan(event.best)
            assert event.archive.F.tolist() == [[0.0, 0.0]]

            return event.nfe

    steps = [
        [(0, 5), (5, 0), (3, 3), (4, 4)],
        [(0.5, 3), (1, 2), (0, 0), (9, 9)],
        [(0, 0), (0, 0), (0, 0), (0, 0)],
    ]
    events = run(Mine(), steps=steps, kind=kind, sense=MIN2).events

    assert events.tolist() == [("solved", 6, 6.0)]


def test_on_target_follows_the_sense_of_each_objective():
    @cm.metrics
    class Mine:
        @cm.on_target(1.0, 8.0)
        def solved(self, event):
            return event.nfe

    steps = [[(0, 5), (2, 9), (1, 8), (0, 9)]] * 2
    events = run(Mine(), steps=steps, sense=("min", "max")).events

    assert events.tolist() == [("solved", 3, 3.0)]


@pytest.mark.parametrize(
    "target, sense",
    [((0.1, 0.2), "min"), ((1e-3,), MIN2), ((1.0, 2.0, 3.0), MIN2)],
)
def test_on_target_needs_one_value_per_objective(target, sense):
    @cm.metrics
    class Mine:
        @cm.on_target(*target)
        def solved(self, event):
            return event.nfe

    counted = Counted(m=1 if sense == "min" else 2)

    with pytest.raises(ValueError):
        run(Mine(), counted=counted, sense=sense)

    assert counted.calls == 0
