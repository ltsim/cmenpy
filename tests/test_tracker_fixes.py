"""Regressions of the run tracker (#57): hooks on errors, reuse, trace and rows."""

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.target import MaxNumberOfCalls, TargetFunction

BOUNDS = cm.Bounds([(0, 1), (0, 1)])
MIN2 = ("min", "min")

both_kinds = pytest.mark.parametrize("vectorized", [False, True], ids=["row", "block"])


def sphere(x):
    return float(np.sum(x**2))


def target(score, vectorized):
    """``score`` for one row, as a plain or a vectorized objective."""
    if not vectorized:
        return score

    return cm.vectorized_target(lambda X: np.array([score(x) for x in X]))


def sample(ctx, rows=4):
    ctx.buff.apply(ctx.bounds.sample(ctx.rng, rows))


@cm.template
class Search:
    def initialize(self, ctx) -> None:
        sample(ctx)

    def evolve(self, e, ctx) -> None:
        sample(ctx)


def solve(model, f=sphere, epochs=2, **kwargs):
    return model.solve(f, BOUNDS, epochs, 4, **kwargs)


# --- hooks when a block raises -------------------------------------------------


@cm.metrics
class AtThree:
    @cm.on_nfe(3)
    def third(self, event):
        return 1.0


@cm.metrics
class Broken:
    @cm.on_nfe(1)
    def boom(self, event):
        raise KeyError("hook")


def failing(x):
    raise RuntimeError("objective")


@both_kinds
def test_a_hook_does_not_replace_the_error_of_the_objective(vectorized) -> None:
    tracker = cm.Tracker(metrics=Broken())

    with pytest.raises(RuntimeError, match="objective"):
        solve(Search(seed=0), target(failing, vectorized), history=tracker)


@both_kinds
def test_hooks_do_not_fire_for_a_block_that_raised(vectorized) -> None:
    tracker = cm.Tracker(metrics=AtThree())

    with pytest.raises(RuntimeError, match="objective"):
        solve(Search(seed=0), target(failing, vectorized), history=tracker)

    assert len(tracker.events) == 0


def test_a_budget_of_the_objective_is_an_error_not_a_stop() -> None:
    inner = TargetFunction(sphere, BOUNDS, max_nfe=2)
    tracker = cm.Tracker(metrics=AtThree())

    with pytest.raises(MaxNumberOfCalls):
        solve(Search(seed=0), inner, history=tracker)

    assert len(tracker.events) == 0


def test_hooks_fire_again_after_a_caught_error() -> None:
    @cm.declare()
    def retries(args, epoch, ctx):
        try:
            sample(ctx)
        except RuntimeError:
            pass

        sample(ctx)

    calls = []

    def once(x):
        calls.append(1)

        if len(calls) == 1:
            raise RuntimeError("objective")

        return sphere(x)

    @cm.metrics
    class AtFive:
        @cm.on_nfe(5)
        def fifth(self, event):
            return 1.0

    tracker = cm.Tracker(metrics=AtFive())
    solve(retries(seed=0), once, history=tracker)

    assert tracker.events["nfe"].tolist() == [5]


# --- one run at a time ---------------------------------------------------------


@cm.metrics
class Improved:
    @cm.on_improve
    def improved(self, event):
        return event.best


@pytest.mark.parametrize("shared", ["tracker", "metrics"])
def test_a_nested_run_cannot_share_the_recording(shared) -> None:
    metrics = Improved()
    outer = cm.Tracker(metrics=metrics)
    inner = outer if shared == "tracker" else cm.Tracker(metrics=metrics)

    def nested(x):
        solve(Search(seed=1), history=inner)

        return sphere(x)

    with pytest.raises(RuntimeError, match=f"{shared}.*already recording"):
        solve(Search(seed=0), nested, history=outer)

    # Both are free again.
    for tracker in (outer, inner):
        solve(Search(seed=0), history=tracker)
        assert tracker.data["epoch"].tolist() == [-1, 0, 1]
        assert tracker.meta.nfe == 12


def test_a_caught_nested_error_leaves_the_outer_run_intact() -> None:
    tracker = cm.Tracker()
    plain = cm.Tracker()

    def nested(x):
        with pytest.raises(RuntimeError, match="already recording"):
            solve(Search(seed=1), history=tracker)

        return sphere(x)

    solve(Search(seed=0), nested, history=tracker)
    solve(Search(seed=0), history=plain)

    assert tracker.data["nfe"].tolist() == plain.data["nfe"].tolist()
    assert tracker.trace.tolist() == plain.trace.tolist()


def test_a_tracker_is_free_after_a_run_that_raised() -> None:
    tracker = cm.Tracker(metrics=Improved())

    with pytest.raises(RuntimeError, match="objective"):
        solve(Search(seed=0), failing, history=tracker)

    solve(Search(seed=0), history=tracker)

    assert tracker.meta.nfe == 12


# --- multiobjective trace ------------------------------------------------------


def run_front(vectorized, rows, sense=MIN2):
    @cm.declare()
    def writes(args, epoch, ctx):
        ctx.buff.apply(np.array(rows, dtype=float))

    @cm.metrics
    class Mine:
        @cm.on_improve
        def improved(self, event):
            return 1.0

    tracker = cm.Tracker(metrics=Mine())
    writes(seed=0).solve(
        target(lambda x: x.copy(), vectorized),
        BOUNDS,
        1,
        len(rows),
        sense=sense,
        history=tracker,
    )

    return tracker


@both_kinds
@pytest.mark.parametrize(
    "sense, rows",
    [
        (MIN2, [(0.5, 0.5), (0.4, 0.4), (0.4, 0.4), (np.nan, 0.0)]),
        (("max", "max"), [(0.4, 0.4), (0.5, 0.5), (0.5, 0.5), (np.nan, 1.0)]),
    ],
)
def test_the_trace_lists_the_rows_the_archive_admits(vectorized, sense, rows) -> None:
    tracker = run_front(vectorized, rows, sense)

    # A block is offered whole: its first row is dominated by the second.
    assert tracker.trace["nfe"].tolist() == ([2] if vectorized else [1, 2])
    assert tracker.events["nfe"].tolist() == [2]


# --- the final row -------------------------------------------------------------


def breaking(leave, at=3, after=0):
    @cm.declare()
    def leaves(args, epoch, ctx):
        for e in epoch:
            sample(ctx)

            if e == at:
                if leave == "return":
                    return

                break

        for _ in range(after):
            ctx.target(ctx.bounds.sample(ctx.rng))

    return leaves(seed=0)


@pytest.mark.parametrize("leave", ["break", "return"])
@pytest.mark.parametrize("every", [1, 3, 100])
def test_leaving_the_loop_keeps_the_final_state(leave, every) -> None:
    seen = []
    tracker = cm.Tracker(every=every)

    solve(
        breaking(leave),
        epochs=10,
        history=tracker,
        callback=lambda record: seen.append(record.epoch),
    )

    assert tracker.data[["epoch", "nfe"]][-1].item() == (3, 16)
    assert tracker.data["epoch"].tolist().count(3) == 1
    assert seen == [-1, 0, 1, 2]


def test_a_function_without_a_loop_has_one_row() -> None:
    @cm.declare()
    def direct(args, epoch, ctx):
        sample(ctx)

    tracker = cm.Tracker()
    solve(direct(seed=0), history=tracker)

    assert tracker.data[["epoch", "nfe"]].tolist() == [(-1, 4)]


@cm.metrics
class Noted:
    note: cm.Record[float]


@pytest.mark.parametrize("budget", [None, 15], ids=["returns", "budget"])
def test_work_after_the_loop_replaces_the_last_row(budget) -> None:
    @cm.declare()
    def polishes(args, epoch, ctx):
        sample(ctx)

        for e in epoch:
            sample(ctx)
            ctx.record(note=e)

        for _ in range(5):
            ctx.target(ctx.bounds.sample(ctx.rng))

    records = []
    tracker = cm.Tracker(metrics=Noted(), snapshots=True)
    solve(
        polishes(seed=0),
        history=tracker,
        terminator=None if budget is None else cm.MaxEvaluation(budget),
        callback=records.append,
    )

    data = tracker.data
    assert data["epoch"].tolist() == [-1, 0, 1]
    assert data["nfe"].tolist() == [4, 8, budget or 17]
    assert len(tracker.X) == 3
    # What belongs to the epoch survives the replacement.
    assert data["note"][-1] == 1
    assert data["wall_time"][-1] == records[2].wall_time > 0
    assert data["stall"][-1] <= records[2].stall
    assert len(records) == (3 if budget is None else 4)


# --- hook names ----------------------------------------------------------------


def test_long_hook_names_are_not_cut() -> None:
    name = "h" * 100

    def hook(self, event):
        return 1.0

    mine = cm.metrics(type("Mine", (), {name: cm.on_nfe(1)(hook)}))()
    tracker = cm.Tracker(metrics=mine)
    solve(Search(seed=0), history=tracker)

    assert tracker.events["name"].tolist() == [name]
