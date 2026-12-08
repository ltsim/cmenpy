"""`cm.TargetFitness(value, objective=...)` and `EpochRecord.ideal` (#33).

The objectives of a row are the row itself, so every score is scripted by the
values a model writes. The value `BAD` scores as NaN.
"""

import dataclasses

import numpy as np
import pytest

import cmenpy as cm

BAD = 99.0
MIN_MAX = ("min", "max")

both_styles = pytest.mark.parametrize("style", ["declare", "template"])
both_targets = pytest.mark.parametrize("block", [False, True], ids=["rows", "block"])


class Identity:
    """Score a row as itself and remember every row scored."""

    def __init__(self, block=False):
        self.block = block
        self.scored = []
        self.target = cm.vectorized_target(self) if block else self

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        self.scored.extend(np.atleast_2d(x).tolist())

        values = np.where(x == BAD, np.nan, x)

        # One objective is scored as a number per row, not a vector of one.
        return values[..., 0] if x.shape[-1] == 1 else values


def writes(*steps):
    """Write ``steps[0]`` at initialization, then ``steps[e + 1]`` per epoch.

    The last step repeats once the list runs out.
    """

    def write(i, ctx):
        rows = np.array(steps[min(i, len(steps) - 1)], dtype=float)
        cm.PopulationSwarm(ctx.buff).compute << rows

    return write


def build(style, write):
    """A model that calls ``write(0, ctx)`` once and ``write(e + 1, ctx)`` per epoch."""
    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            write(0, ctx)

            for e in epoch:
                write(e + 1, ctx)

        return scripted()

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            write(0, ctx)

        def evolve(self, e, ctx) -> None:
            write(e + 1, ctx)

    return Scripted()


def solve(
    model, sense=MIN_MAX, epochs=6, pop_size=2, block=False, target=None, **kwargs
):
    """Run ``model`` with one dimension per objective."""
    m = 1 if isinstance(sense, str) else len(sense)
    target = target or Identity(block)

    return model.solve(
        target.target,
        [(-100.0, 100.0)] * m,
        epochs,
        pop_size,
        sense=sense,
        **kwargs,
    )


# Objective 0 (min) improves 9, 5, 1; objective 1 (max) improves 1, 2, 3, 7.
STEPS = (
    [[9, 1], [9, 1]],
    [[5, 2], [9, 1]],
    [[1, 3], [9, 1]],
    [[9, 7], [9, 1]],
)


# --- repr and record -----------------------------------------------------------


def test_repr_shows_objective_only_when_not_zero() -> None:
    assert repr(cm.TargetFitness(5)) == "TargetFitness(value=5)"
    assert repr(cm.TargetFitness(5, objective=0)) == "TargetFitness(value=5)"
    assert repr(cm.TargetFitness(5, objective=1)) == (
        "TargetFitness(value=5, objective=1)"
    )
    assert cm.TargetFitness(5, 1) == cm.TargetFitness(5, objective=1)


def test_ideal_is_the_last_record_field_and_defaults_to_none() -> None:
    last = dataclasses.fields(cm.EpochRecord)[-1]

    assert (last.name, last.default) == ("ideal", None)
    assert cm.EpochRecord(0, 1, 2.0, 3.0, 4.0, 5, 6.0, 7.0, 8, 9.0).ideal is None


@both_styles
@both_targets
def test_ideal_is_the_best_per_objective_so_far(style, block) -> None:
    records = []

    solve(build(style, writes(*STEPS)), epochs=4, block=block, callback=records.append)

    assert [r.ideal for r in records] == [
        (9.0, 1.0),
        (5.0, 2.0),
        (1.0, 3.0),
        (1.0, 7.0),
        (1.0, 7.0),
    ]
    assert all(type(v) is float for r in records for v in r.ideal)
    assert all(np.isnan(r.best) for r in records)


@both_styles
@both_targets
@pytest.mark.parametrize("sense", ["min", "max"])
def test_ideal_is_none_with_one_objective(style, block, sense) -> None:
    records = []
    model = build(style, writes([[3], [4]]))

    solve(
        model,
        sense=sense,
        epochs=2,
        block=block,
        callback=records.append,
    )

    assert [r.ideal for r in records] == [None] * 3
    assert all(np.isfinite(r.best) for r in records)


@pytest.mark.parametrize("suffix", [None, ".jsonl", ".csv", ".npz"])
def test_history_keeps_working_with_ideal(tmp_path, suffix) -> None:
    history = True if suffix is None else tmp_path / f"run{suffix}"
    model = build("declare", writes(*STEPS))

    solve(model, epochs=2, history=history)

    assert [r.ideal for r in model.history] == [(9.0, 1.0), (5.0, 2.0), (1.0, 3.0)]

    if suffix is not None:
        assert [r.nfe for r in cm.history.load(history).records] == [2, 4, 6]


# --- stopping ------------------------------------------------------------------


@both_styles
@both_targets
@pytest.mark.parametrize(
    "value, objective, epochs",
    [(5, 0, 1), (1, 0, 2), (2, 1, 1), (7, 1, 3), (6.5, 1, 3), (9, 0, 0)],
    ids=["min", "min-exact", "max", "max-exact", "max-past", "initialization"],
)
def test_stops_when_the_objective_reaches_the_value(
    style, block, value, objective, epochs
) -> None:
    goal = cm.TargetFitness(value, objective=objective)
    target = Identity(block)
    model = build(style, writes(*STEPS))

    solve(model, target=target, terminator=goal)

    report = model.report
    assert (report.reason, report.epochs) == (repr(goal), epochs)
    # The whole epoch is scored: the stop is at the boundary.
    assert report.nfe == len(target.scored) == 2 * (epochs + 1)
    assert np.isnan(report.best)


@both_styles
@pytest.mark.parametrize(
    "sense, value, objective",
    [
        (("max", "min"), 10, 0),  # STEPS never goes above 9 in objective 0
        (("max", "min"), 0, 1),  # nor below 1 in objective 1
        (MIN_MAX, 0, 0),  # objective 1 passes 0, objective 0 never does
        (MIN_MAX, 8, 1),  # objective 0 passes 8, objective 1 never does
    ],
)
def test_other_objective_and_direction_do_not_stop(
    style, sense, value, objective
) -> None:
    model = build(style, writes(*STEPS))
    goal = cm.TargetFitness(value, objective=objective)

    solve(model, sense=sense, terminator=goal)

    assert (model.report.reason, model.report.epochs) == ("epochs", 6)


@both_styles
def test_default_objective_is_the_first(style) -> None:
    model = build(style, writes(*STEPS))

    solve(model, terminator=cm.TargetFitness(5))

    assert (model.report.reason, model.report.epochs) == ("TargetFitness(value=5)", 1)


@both_styles
@both_targets
def test_ideal_counts_rows_the_thinned_archive_dropped(style, block) -> None:
    # Three extremes and an archive of two: one of them cannot be in the front.
    steps = ([[0, 5, 5], [5, 0, 5]], [[5, 5, 0], [6, 6, 6]], [[6, 6, 6], [6, 6, 6]])
    records = []
    model = build(style, writes(*steps))

    result = solve(
        model,
        sense=("min",) * 3,
        epochs=3,
        block=block,
        pop_range=(2, 2),
        callback=records.append,
    )

    assert result.fitness.min(axis=0).tolist() != [0.0] * 3  # it was thinned
    assert records[-1].ideal == (0.0, 0.0, 0.0)

    for objective in range(3):
        # `&` delays the stop until after the archive was thinned.
        goal = cm.MaxEpoch(3) & cm.TargetFitness(0, objective=objective)
        model = build(style, writes(*steps))

        solve(
            model,
            sense=("min",) * 3,
            block=block,
            pop_range=(2, 2),
            terminator=goal,
        )

        assert model.report.epochs == 3


@both_styles
@both_targets
def test_rows_scored_outside_the_buffer_count(style, block) -> None:
    def write(i, ctx):
        writes([[9, 1], [9, 1]])(i, ctx)

        if i == 2:
            ctx.target.evaluate(np.array([2.0, 8.0]))

    goal = cm.TargetFitness(8, objective=1)
    model = build(style, write)

    solve(model, block=block, terminator=goal)

    assert (model.report.reason, model.report.epochs) == (repr(goal), 2)


# --- NaN -----------------------------------------------------------------------


@both_styles
@both_targets
def test_nan_scores_never_reach_the_value(style, block) -> None:
    records = []
    model = build(style, writes([[BAD, BAD], [BAD, BAD]]))
    goal = cm.TargetFitness(1000, objective=0) | cm.TargetFitness(-1000, objective=1)

    solve(model, epochs=3, block=block, terminator=goal, callback=records.append)

    assert (model.report.reason, model.report.epochs) == ("epochs", 3)
    assert len(records) == 4
    assert all(len(r.ideal) == 2 and np.isnan(r.ideal).all() for r in records)


@both_styles
@both_targets
def test_nan_rows_do_not_hide_the_best(style, block) -> None:
    steps = (
        [[BAD, BAD], [BAD, BAD]],
        [[BAD, BAD], [4, 6]],
        [[BAD, BAD], [BAD, BAD]],
    )
    records = []
    goal = cm.MaxEpoch(3) & cm.TargetFitness(6, objective=1)
    model = build(style, writes(*steps))

    solve(model, block=block, terminator=goal, callback=records.append)

    assert model.report.epochs == 3
    assert records[-1].ideal == (4.0, 6.0)


# --- composition ---------------------------------------------------------------


@both_styles
def test_and_waits_for_both_objectives(style) -> None:
    first = cm.TargetFitness(5)  # reached after epoch 0
    second = cm.TargetFitness(7, objective=1)  # reached after epoch 2
    model = build(style, writes(*STEPS))

    solve(model, terminator=first & second)

    assert model.report.epochs == 3
    assert model.report.reason == f"{first!r} & {second!r}"


@both_styles
@pytest.mark.parametrize("limit, winner", [(1, 0), (5, 1)])
def test_or_stops_at_the_first(style, limit, winner) -> None:
    parts = (cm.MaxEpoch(limit), cm.TargetFitness(3, objective=1))
    model = build(style, writes(*STEPS))

    solve(model, terminator=parts[0] | parts[1])

    assert model.report.reason == repr(parts[winner])
    assert model.report.epochs == (1, 2)[winner]


# --- validation ----------------------------------------------------------------


def wrapped(how, goal):
    if how == "or":
        return cm.MaxEpoch(3) | goal

    if how == "and":
        return cm.MaxEpoch(3) & goal

    return goal


@both_styles
@pytest.mark.parametrize("how", ["alone", "or", "and"])
@pytest.mark.parametrize(
    "sense, objective",
    [(MIN_MAX, 2), (MIN_MAX, -1), ("min", 1), ("max", -1)],
    ids=["past-end", "negative", "single-1", "single-negative"],
)
def test_objective_out_of_range_raises(style, how, sense, objective) -> None:
    target = Identity()
    m = 1 if isinstance(sense, str) else len(sense)
    model = build(style, writes([[1] * m, [2] * m]))

    with pytest.raises(ValueError, match="objective"):
        solve(
            model,
            sense=sense,
            target=target,
            terminator=wrapped(how, cm.TargetFitness(0, objective=objective)),
        )

    assert target.scored == []


@both_styles
def test_objective_zero_is_accepted_with_one_objective(style) -> None:
    goal = cm.TargetFitness(3, objective=0)
    model = build(style, writes([[3], [4]]))

    solve(model, sense="min", terminator=goal)

    assert (model.report.reason, model.report.epochs) == (
        "TargetFitness(value=3)",
        0,
    )


@both_styles
@pytest.mark.parametrize("how", ["or", "and"])
def test_spread_fitness_is_still_rejected(style, how) -> None:
    goal, spread = cm.TargetFitness(0), cm.SpreadFitness(0.1)
    terminator = goal | spread if how == "or" else goal & spread

    with pytest.raises(ValueError, match="SpreadFitness"):
        solve(build(style, writes(*STEPS)), terminator=terminator)
