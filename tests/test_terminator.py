"""Terminators, callbacks, run reports and the exact evaluation budget (#33)."""

import os
import signal
import sys
import threading
import time

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.target import MaxNumberOfCalls, TargetFunction

BOUNDS = cm.Bounds([(-100, 100)])
POP = 4
STYLES = ["declare", "template"]
IMPROVING = [[9, 9, 9, 9], [8, 8, 8, 8], [7, 7, 7, 7]]

both_styles = pytest.mark.parametrize("style", STYLES)
both_targets = pytest.mark.parametrize("block", [False, True], ids=["rows", "block"])


class Recorder:
    """Score a one-variable solution as itself and remember every score."""

    def __init__(self, block=False):
        self.block = block
        self.scored = []
        self.target = cm.vectorized_target(self) if block else self

    def __call__(self, x):
        values = np.asarray(x)[..., 0]
        self.scored.extend(np.atleast_1d(values).tolist())

        return values.copy() if self.block else float(values)


def build(style, steps=IMPROVING, delay=0.0, buffers=None):
    """Model that writes ``steps[0]`` first, then ``steps[e + 1]`` per epoch.

    The last step repeats once the list runs out.
    """

    def write(i, ctx):
        time.sleep(delay)
        values = steps[min(i, len(steps) - 1)]
        cm.PopulationSwarm(ctx.buff).compute << np.reshape(values, (POP, 1))

    def start(ctx):
        if buffers is not None:
            buffers.append(ctx.buff)

        write(0, ctx)

    if style == "declare":

        @cm.declare()
        def scripted(args, epoch, ctx):
            start(ctx)

            for e in epoch:
                write(e + 1, ctx)

        return scripted()

    @cm.template
    class Scripted:
        def initialize(self, ctx) -> None:
            start(ctx)

        def evolve(self, e, ctx) -> None:
            write(e + 1, ctx)

    return Scripted()


def solve(model, recorder=None, epochs=10, **kwargs):
    recorder = recorder or Recorder()

    return model.solve(recorder.target, BOUNDS, epochs, POP, **kwargs)


def fixed(reason, log=None):
    """A user-written terminator that always answers ``reason``."""

    class Fixed(cm.BaseTerminator):
        def start(self):
            if log is not None:
                log.append(("start", reason))

        def check(self, rec, sense):
            return reason

        def finish(self):
            if log is not None:
                log.append(("finish", reason))

    return Fixed()


# --- evaluation budget -------------------------------------------------------


@both_styles
@both_targets
def test_budget_is_spent_exactly_and_cuts_a_block(style, block) -> None:
    # The third write fits two rows only; the better values sit in the cut tail.
    steps = [[9, 8, 7, 6], [5, 5, 5, 5], [4, 3, -50, -60]]
    recorder, buffers = Recorder(block), []
    model = build(style, steps, buffers=buffers)

    fitness, x = solve(model, recorder, terminator=cm.Terminator(nfe=10))

    assert recorder.scored == [9, 8, 7, 6, 5, 5, 5, 5, 4, 3]
    assert (fitness, x.tolist()) == (3.0, [3.0])
    assert buffers[0].raw.tolist() == [[4, 4], [3, 3], [5, 5], [5, 5]]
    report = model.report
    assert (report.reason, report.epochs, report.nfe, report.best) == (
        "MaxEvaluation(nfe=10)",
        1,
        10,
        3.0,
    )
    assert report.elapsed >= 0


@both_styles
@both_targets
def test_budget_below_population_stops_before_the_first_epoch(style, block) -> None:
    recorder, buffers = Recorder(block), []
    model = build(style, [[9, 8, 1, 1]], buffers=buffers)

    fitness, _ = solve(model, recorder, terminator=cm.MaxEvaluation(2))

    assert recorder.scored == [9, 8]
    assert fitness == 8.0
    assert np.isnan(buffers[0].raw[2:]).all()
    assert (model.report.epochs, model.report.nfe) == (0, 2)


@both_styles
def test_budget_met_on_a_boundary_starts_no_further_epoch(style) -> None:
    recorder = Recorder()
    model = build(style)

    solve(model, recorder, terminator=cm.MaxEvaluation(8))

    assert len(recorder.scored) == 8
    assert (model.report.epochs, model.report.reason) == (1, "MaxEvaluation(nfe=8)")


@both_styles
@both_targets
def test_smallest_cap_of_an_or_applies_and_an_and_adds_none(style, block) -> None:
    both = cm.MaxEvaluation(6) & cm.MaxEpoch(100)
    terminator = (both | cm.MaxEvaluation(18)) | cm.MaxEvaluation(14)
    recorder = Recorder(block)
    model = build(style)

    solve(model, recorder, terminator=terminator)

    # The cap of 6 inside `&` cuts nothing; 14 is the smallest cap under `|`.
    assert len(recorder.scored) == model.report.nfe == 14
    assert model.report.reason == "MaxEvaluation(nfe=14)"


@both_styles
@both_targets
def test_and_does_not_cut_an_epoch(style, block) -> None:
    budget, limit = cm.MaxEvaluation(6), cm.MaxEpoch(1)
    recorder = Recorder(block)
    model = build(style)

    solve(model, recorder, terminator=budget & limit)

    assert len(recorder.scored) == 8
    assert model.report.reason == f"{budget!r} & {limit!r}"


@both_styles
def test_direct_block_scoring_over_the_budget_is_rejected_whole(style) -> None:
    def overshoot(ctx):
        ctx.target.evaluate_matrix(np.zeros((POP, 1)))

    if style == "declare":

        @cm.declare()
        def direct(args, epoch, ctx):
            overshoot(ctx)
            overshoot(ctx)

        model = direct()
    else:

        @cm.template
        class Direct:
            def initialize(self, ctx) -> None:
                overshoot(ctx)

            def evolve(self, e, ctx) -> None:
                overshoot(ctx)

        model = Direct()

    recorder = Recorder(block=True)
    solve(model, recorder, terminator=cm.MaxEvaluation(6))

    assert len(recorder.scored) == model.report.nfe == POP
    assert model.report.reason == "MaxEvaluation(nfe=6)"


@both_styles
@both_targets
def test_a_budget_wrapped_by_the_user_still_raises(style, block) -> None:
    inner = TargetFunction(Recorder(block).target, BOUNDS, max_nfe=6)

    with pytest.raises(MaxNumberOfCalls):
        build(style).solve(inner, BOUNDS, 10, POP, terminator=cm.MaxEvaluation(1000))


def test_invalid_budget_and_missing_epochs_are_rejected() -> None:
    for nfe in (0, -1):
        with pytest.raises(ValueError):
            cm.MaxEvaluation(nfe)

    with pytest.raises(TypeError, match="epochs"):
        build("template").solve(
            Recorder().target, BOUNDS, pop_size=POP, terminator=cm.MaxEvaluation(8)
        )


# --- the other terminators ---------------------------------------------------


@both_styles
def test_max_epoch(style) -> None:
    limit = cm.MaxEpoch(2)
    model = build(style)

    solve(model, terminator=limit)

    assert (model.report.epochs, model.report.reason) == (2, repr(limit))


@both_styles
@pytest.mark.parametrize(
    "sense, steps",
    [
        ("min", [[9, 9, 9, 9], [5, 9, 9, 9], [1, 9, 9, 9]]),
        ("max", [[1, 1, 1, 1], [5, 1, 1, 1], [9, 1, 1, 1]]),
    ],
)
def test_target_fitness_follows_the_sense(style, sense, steps) -> None:
    goal = cm.TargetFitness(5)
    model = build(style, steps)

    fitness, _ = solve(model, sense=sense, terminator=goal)

    assert fitness == 5.0
    assert (model.report.epochs, model.report.reason) == (1, repr(goal))


@both_styles
def test_epoch_stagnation_restarts_after_an_improvement(style) -> None:
    # Best so far per record: 9, 9, 8, 8, 8.
    steps = [[9] * 4, [9] * 4, [8] * 4, [8] * 4]
    stagnation = cm.EpochStagnation(2)
    model = build(style, steps)

    solve(model, terminator=stagnation)

    assert (model.report.epochs, model.report.reason) == (4, repr(stagnation))


@both_styles
def test_spread_fitness_uses_the_current_population(style) -> None:
    steps = [[0, 10, 0, 10], [4, 6, 4, 6]]
    spread = cm.SpreadFitness(2.0)
    model = build(style, steps)

    solve(model, terminator=spread)

    assert (model.report.epochs, model.report.reason) == (1, repr(spread))


@both_styles
@pytest.mark.parametrize(
    "name, limit, measure",
    [
        ("MaxTime", 0.03, lambda rec: rec.elapsed),
        ("MaxPatience", 30, lambda rec: rec.stall_time * 1000),
    ],
    ids=["time", "patience"],
)
def test_time_limits_stop_at_the_first_record_over(style, name, limit, measure) -> None:
    terminator = getattr(cm, name)(limit)
    records = []
    model = build(style, [[1] * 4], delay=0.01)  # sleep lasts at least this long

    solve(model, epochs=50, terminator=terminator, callback=records.append)

    assert model.report.reason == repr(terminator)
    assert measure(records[-1]) >= limit
    assert all(measure(rec) < limit for rec in records[:-1])


# --- composition and lifecycle -----------------------------------------------


@pytest.mark.parametrize("a", [False, True])
@pytest.mark.parametrize("b", [False, True])
@pytest.mark.parametrize("c", [False, True])
def test_and_or_truth_table(a, b, c) -> None:
    terminator = (fixed("A" if a else None) & fixed("B" if b else None)) | fixed(
        "C" if c else None
    )

    expected = "A & B" if a and b else "C" if c else None

    assert terminator.check(None, "min") == expected


@both_styles
def test_every_leaf_is_started_and_finished_even_on_error(style) -> None:
    log = []
    terminator = (fixed(None, log) & fixed(None, log)) | fixed(None, log)

    def broken(x):
        raise RuntimeError("objective failed")

    with pytest.raises(RuntimeError, match="objective failed"):
        build(style).solve(broken, BOUNDS, 3, POP, terminator=terminator)

    assert [event for event, _ in log] == ["start"] * 3 + ["finish"] * 3


@both_styles
def test_one_terminator_serves_two_runs(style) -> None:
    terminator = cm.MaxEvaluation(14) | cm.EpochStagnation(2)
    model = build(style, [[1] * 4])
    reports = []

    for _ in range(2):
        solve(model, terminator=terminator)
        report = model.report
        reports.append((report.reason, report.epochs, report.nfe))

    assert reports[0] == reports[1]
    assert reports[0][1:] == (2, 12)


# --- callback and report -----------------------------------------------------


@both_styles
def test_callback_sees_every_boundary(style) -> None:
    records = []
    model = build(style)

    solve(model, epochs=2, callback=records.append)  # returns None: keep going

    assert [(r.epoch, r.nfe, r.best, r.pop_size) for r in records] == [
        (-1, 4, 9.0, 4),
        (0, 8, 8.0, 4),
        (1, 12, 7.0, 4),
    ]
    assert model.report.reason == "epochs"


@both_styles
@pytest.mark.parametrize("stop_at, epochs", [(-1, 0), (1, 2)])
def test_truthy_callback_stops_the_run(style, stop_at, epochs) -> None:
    recorder = Recorder()
    model = build(style)

    solve(model, recorder, callback=lambda rec: rec.epoch == stop_at)

    assert (model.report.reason, model.report.epochs) == ("callback", epochs)
    assert len(recorder.scored) == model.report.nfe == POP * (epochs + 1)


def test_declare_function_leaving_early_is_reported() -> None:
    @cm.declare()
    def leaves(args, epoch, ctx):
        for e in epoch:
            if e == 1:
                break

    model = leaves()

    model.solve(Recorder().target, BOUNDS, 5, POP)

    assert (model.report.reason, model.report.epochs) == ("returned", 1)


@both_styles
def test_unused_features_leave_the_run_alone(style) -> None:
    plain, watched = Recorder(), Recorder()
    model = build(style)
    assert model.report is None

    first = solve(model, plain, epochs=3)
    report = model.report
    second = solve(
        build(style),
        watched,
        epochs=3,
        terminator=cm.MaxEvaluation(1000) | cm.MaxTime(3600),
        callback=lambda rec: False,
    )

    assert plain.scored == watched.scored
    assert first[0] == second[0]
    assert isinstance(report, cm.RunReport)
    assert (report.reason, report.epochs, report.nfe, report.best) == (
        "epochs",
        3,
        16,
        7.0,
    )


# --- Ctrl-C ------------------------------------------------------------------


@pytest.fixture
def sigint_calls():
    """Install a recording SIGINT handler; yield ``(handler, calls)``."""
    calls = []

    def handler(signum, frame):
        calls.append(signum)

    previous = signal.signal(signal.SIGINT, handler)

    try:
        yield handler, calls
    finally:
        signal.signal(signal.SIGINT, previous)


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill cannot send SIGINT")
@both_styles
def test_user_interrupt_stops_and_restores_the_handler(style, sigint_calls) -> None:
    handler, calls = sigint_calls
    interrupt = cm.UserInterrupt()
    model = build(style)

    def press(rec):
        if rec.epoch == 1:
            os.kill(os.getpid(), signal.SIGINT)

    solve(model, terminator=interrupt, callback=press)

    assert (model.report.reason, model.report.epochs) == (repr(interrupt), 2)
    assert calls == []
    assert signal.getsignal(signal.SIGINT) is handler

    # The earlier Ctrl-C is forgotten by the next run.
    solve(model, epochs=3, terminator=interrupt)

    assert model.report.reason == "epochs"


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill cannot send SIGINT")
def test_second_ctrl_c_reaches_the_previous_handler(sigint_calls) -> None:
    _, calls = sigint_calls

    def press_twice(rec):
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)

    solve(build("template"), terminator=cm.UserInterrupt(), callback=press_twice)

    assert calls == [signal.SIGINT]


def test_user_interrupt_is_harmless_off_the_main_thread() -> None:
    model = build("template")
    worker = threading.Thread(
        target=solve,
        args=(model,),
        kwargs={"epochs": 2, "terminator": cm.UserInterrupt()},
    )

    worker.start()
    worker.join()

    assert model.report.reason == "epochs"


@both_styles
@pytest.mark.parametrize("nfe, epochs", [(2, [-1]), (6, [-1, 0])])
def test_callback_gets_the_record_of_a_budget_stop(style, nfe, epochs) -> None:
    records = []

    solve(
        build(style),
        terminator=cm.MaxEvaluation(nfe=nfe),
        callback=records.append,
    )

    assert [record.epoch for record in records] == epochs
    assert records[-1].nfe == nfe


# --- regressions -------------------------------------------------------------


@pytest.mark.parametrize(
    "combine",
    [
        lambda u: u | cm.MaxEpoch(2) | u,
        lambda u: u | cm.MaxEpoch(2) | cm.UserInterrupt(),
    ],
    ids=["same", "two"],
)
def test_repeated_user_interrupt_restores_the_handler(combine, sigint_calls) -> None:
    handler, _ = sigint_calls

    solve(build("template"), terminator=combine(cm.UserInterrupt()))

    assert signal.getsignal(signal.SIGINT) is handler


@both_styles
def test_a_failing_start_restores_the_handler(style, sigint_calls) -> None:
    handler, _ = sigint_calls

    class Broken(type(fixed(None))):
        def start(self):
            raise RuntimeError("no start")

    recorder = Recorder()

    with pytest.raises(RuntimeError, match="no start"):
        solve(build(style), recorder, terminator=cm.UserInterrupt() | Broken())

    assert recorder.scored == []
    assert signal.getsignal(signal.SIGINT) is handler


def test_user_interrupt_leaves_an_ignored_sigint_alone(sigint_calls) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the fixture restores it
    during = []

    solve(
        build("template"),
        epochs=1,
        terminator=cm.UserInterrupt(),
        callback=lambda rec: during.append(signal.getsignal(signal.SIGINT)),
    )

    assert during == [signal.SIG_IGN] * 2
    assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN


def test_a_float_budget_is_taken_as_an_int() -> None:
    recorder = Recorder(block=True)
    budget = cm.MaxEvaluation(nfe=1e1)

    solve(build("template"), recorder, terminator=budget)

    assert type(budget.nfe) is int
    assert len(recorder.scored) == 10

    for nfe in (10.5, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            cm.MaxEvaluation(nfe)


@both_styles
def test_stagnation_waits_for_a_first_score(style) -> None:
    class Silent(Recorder):
        def __call__(self, x):
            super().__call__(x)

            return float("nan")  # nothing ever becomes the best

    model = build(style)

    solve(model, Silent(), epochs=3, terminator=cm.EpochStagnation(1))

    assert model.report.reason == "epochs"


def test_scoring_after_a_stopped_loop_adds_no_record() -> None:
    @cm.declare()
    def polish(args, epoch, ctx):
        pop = cm.PopulationSwarm(ctx.buff)

        for _ in epoch:
            pop.compute << np.ones((POP, 1))

        pop.compute << np.ones((POP, 1))
        pop.compute << np.ones((POP, 1))

    records = []
    model = polish()

    solve(
        model,
        terminator=cm.MaxEpoch(1) | cm.MaxEvaluation(10),
        callback=records.append,
        history=True,
    )

    assert [record.epoch for record in records] == [-1, 0]
    assert [record.epoch for record in model.history] == [-1, 0]
    assert (model.report.reason, model.report.nfe) == ("MaxEpoch(limit=1)", 10)
