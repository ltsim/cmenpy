"""Multiobjective runs: core plumbing, population ranking and the NSGA-II example.

``sense`` with two or more entries makes a run multiobjective. A scalar run
must behave as before.
"""

import itertools
import pathlib
import sys
import time

import numpy as np
import pytest

import cmenpy as cm
from cmenpy.multiobjective import crowding_distance, non_dominated, non_dominated_sort

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "example/optimizers/nsga2"))

NDIM = 3
POP = 6
BOUNDS = [(0.0, 1.0)] * NDIM
MIN2 = ("min", "min")
STYLES = ["declare", "template"]
KINDS = ["row", "block"]


def two(x):
    """Two conflicting objectives, over a row or a ``(k, ndim)`` block."""
    x = np.asarray(x, dtype=float)

    return np.stack([x[..., 0], 1.0 - x[..., 0] + x[..., 1:].sum(-1)], axis=-1)


def sphere(x):
    return np.sum(np.asarray(x) ** 2, axis=-1)


class Counted:
    """Wraps an objective and keeps every row it was asked to score."""

    def __init__(self, f, kind):
        self.f = f
        self.rows = []
        self.target = cm.vectorized_target(self.block) if kind == "block" else self.row

    def row(self, x):
        self.rows.append(np.array(x))

        return self.f(x)

    def block(self, x):
        self.rows.extend(np.array(x))

        return self.f(x)


def sample(pop, ctx):
    pop.compute << ctx.bounds.sample(ctx.rng, pop.size)


def build(style, init=sample, step=sample):
    """A model that calls ``init`` once and then ``step`` every epoch."""
    if style == "declare":

        @cm.declare()
        def declared(args, epoch, ctx):
            init(cm.PopulationSwarm(ctx.buff), ctx)

            for _ in epoch:
                step(cm.PopulationSwarm(ctx.buff), ctx)

        return declared(seed=1)

    @cm.template
    class Templated:
        def initialize(self, ctx):
            init(cm.PopulationSwarm(ctx.buff), ctx)

        def evolve(self, e, ctx):
            step(cm.PopulationSwarm(ctx.buff), ctx)

    return Templated(seed=1)


def idle(pop, ctx):
    pass


def run(model, target, epochs=4, pop_size=POP, sense=MIN2, **kwargs):
    return model.solve(target, BOUNDS, epochs, pop_size, sense=sense, **kwargs)


def check_front(result, sense=MIN2, ndim=NDIM, capacity=POP):
    assert isinstance(result, tuple)
    fitness, solution = result
    assert result.fitness is fitness and result.solution is solution
    assert result[0] is fitness and result[1] is solution
    k = len(fitness)
    assert 1 <= k <= capacity
    assert fitness.shape == (k, len(sense))
    assert solution.shape == (k, ndim)
    np.testing.assert_array_equal(result.front, solution)
    assert len(non_dominated(fitness, sense)) == k


# Step 2: runs, result type and evaluation count


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_run_returns_the_pareto_front(style, kind):
    counted = Counted(two, kind)
    model = build(style)

    result = run(model, counted.target)

    check_front(result)
    np.testing.assert_allclose(result.fitness, two(result.solution))
    assert len(counted.rows) == model.report.nfe == POP * 5
    assert model.report.epochs == 4
    assert np.isnan(model.report.best)


@pytest.mark.parametrize("kind", KINDS)
def test_front_is_the_archive_of_everything_scored(kind):
    # The capacity is 40 and only 20 rows are scored, so nothing is thinned.
    counted = Counted(two, kind)

    result = run(build("declare"), counted.target, pop_size=4, pop_range=(4, 40))

    scored = two(np.array(counted.rows))
    expected = np.unique(scored[non_dominated(scored)], axis=0)
    np.testing.assert_allclose(np.unique(result.fitness, axis=0), expected)


@pytest.mark.parametrize("kind", KINDS)
def test_mixed_senses(kind):
    result = run(
        build("template"), Counted(two, kind).target, sense=("min", "max"), epochs=3
    )

    check_front(result, sense=("min", "max"))


def test_front_is_decoded_in_a_space():
    def target(perm):
        return np.array([float(perm[0]), float(perm[-1])])

    def generate(pop, ctx):
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    model = build("declare", generate, generate)

    result = model.solve(
        target, epochs=3, pop_size=POP, sense=MIN2, space=cm.permutations(5)
    )

    check_front(result, ndim=5)
    for fitness, perm in zip(result.fitness, result.solution):
        assert sorted(perm.tolist()) == list(range(5))
        np.testing.assert_array_equal(fitness, target(perm))


@pytest.mark.parametrize("kind", KINDS)
def test_nan_rows_are_unscored_and_never_in_the_front(kind):
    def partly_nan(x):
        values = two(x)
        values[..., 1] = np.where(np.asarray(x)[..., 0] > 0.5, np.nan, values[..., 1])

        return values

    seen = {}

    def init(pop, ctx):
        X = np.full((pop.size, NDIM), 0.25)
        X[::2, 0] = 0.75
        pop.compute << X
        seen["scored"] = sorted(int(i) for i in ~pop)
        seen["front"] = sorted(pop.front.tolist())

    result = run(build("declare", init, idle), Counted(partly_nan, kind).target)

    assert seen == {"scored": [1, 3, 5], "front": [1, 3, 5]}
    assert not np.isnan(result.fitness).any()


def test_run_that_scores_only_nan_has_an_empty_front():
    result = run(build("declare"), lambda x: np.array([np.nan, np.nan]))

    assert result.fitness.shape == (0, 2)
    assert result.solution.shape == (0, NDIM)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_budget_stops_exactly_and_rows_stay_whole(style, kind):
    buffers = []

    def init(pop, ctx):
        buffers.append(ctx.buff)
        sample(pop, ctx)

    counted = Counted(two, kind)
    model = build(style, init)

    result = run(model, counted.target, terminator=cm.MaxEvaluation(14))

    check_front(result)
    assert len(counted.rows) == model.report.nfe == 14
    assert model.report.reason == "MaxEvaluation(nfe=14)"
    raw = buffers[0].raw
    np.testing.assert_allclose(raw[:, :2], two(raw[:, 2:]))


# Step 2: buffer and context


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_buffer_and_views_hold_two_objectives(style, kind):
    checked = []

    def init(pop, ctx):
        assert ctx.sense == MIN2
        sample(pop, ctx)
        pop.compute[2] << np.full(NDIM, 0.5)
        buff = ctx.buff

        assert buff.m == 2
        assert buff.shape == (POP, 2 + NDIM)
        assert buff.snapshot.shape == (POP, 2 + NDIM)
        assert buff.fitness.shape == (POP, 2)
        assert buff.solutions.shape == (POP, NDIM)
        assert cm.cast(pop.F).shape == (POP, 2)
        assert cm.cast(pop.X).shape == (POP, NDIM)
        assert (~pop.F).shape == (POP, 2)
        assert (~pop.X).shape == (POP, NDIM)
        assert (~pop.extract).shape == (POP, NDIM)
        assert (~pop.access).shape == (POP, 2 + NDIM)
        assert pop.extract[2].tolist() == [0.5] * NDIM
        np.testing.assert_allclose(pop.F[2], two(np.full(NDIM, 0.5)))
        np.testing.assert_allclose(buff.fitness, two(buff.solutions))
        checked.append(True)

    model = build(style, init, idle)
    run(model, Counted(two, kind).target, sense=list(MIN2))

    assert checked == [True]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_single_objective_ranking_raises(style, kind):
    checked = []

    def init(pop, ctx):
        sample(pop, ctx)

        for owner in (pop, pop.idx):
            for name in ("best", "worst", "sort"):
                with pytest.raises(ValueError, match="multiobjective"):
                    getattr(owner, name)
                checked.append(name)

    run(build(style, init, idle), Counted(two, kind).target)

    assert len(checked) == 6


@pytest.mark.parametrize("style", STYLES)
def test_debug_tracker_records_no_best_row(style):
    model = build(style)

    run(model, two, debug=True)

    assert len(model.tracker) == 5
    assert {(h.best_idx, h.worst_idx) for h in model.tracker} == {(-1, -1)}
    assert model.tracker[-1].all.shape == (POP, 2 + NDIM)


@pytest.mark.parametrize(
    "call",
    [
        lambda a, b: cm.is_best((a, b)),
        lambda a, b: cm.is_worst((a, b)),
        lambda a, b: cm.best_index(a),
        lambda a, b: cm.worst_index(a),
    ],
    ids=["is_best", "is_worst", "best_index", "worst_index"],
)
def test_comparators_reject_2d_input(call):
    with pytest.raises(ValueError, match="multiobjective"):
        call(np.zeros((4, 2)), np.ones((4, 2)))


# Step 2: validation


def per_row(*values):
    """A target returning ``values`` for each row, whatever its input shape."""

    def target(x):
        x = np.asarray(x)
        out = np.asarray(values, dtype=float) if values else np.float64(1.0)

        return out if x.ndim == 1 else np.stack([out] * len(x))

    return target


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("values", [(), (1.0,), (1.0, 2.0, 3.0)], ids=str)
def test_wrong_number_of_objectives_raises(values, style, kind):
    with pytest.raises(ValueError, match="sense"):
        run(build(style), Counted(per_row(*values), kind).target)


def test_transposed_block_raises():
    target = cm.vectorized_target(lambda x: two(x).T)

    with pytest.raises(ValueError, match="sense"):
        run(build("declare"), target)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_scalar_sense_with_two_values_says_how_to_fix_it(style, kind):
    with pytest.raises(ValueError, match=r"2 values.*sense="):
        run(build(style), Counted(two, kind).target, sense="min")


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    "sense, match", [(("min", "up"), "'up'"), ((), "sense")], ids=["word", "empty"]
)
def test_bad_sense_raises(sense, match, style):
    with pytest.raises(ValueError, match=match):
        run(build(style), two, sense=sense)


# Step 2: terminators, callback and history


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_stagnation_fires_when_the_archive_stands_still(style, kind):
    model = build(style)
    limit = cm.EpochStagnation(3)

    run(
        model,
        Counted(per_row(1.0, 2.0), kind).target,
        epochs=20,
        terminator=limit,
        history=True,
    )

    assert (model.report.epochs, model.report.reason) == (3, repr(limit))
    assert [r.stall for r in model.history] == [0, 1, 2, 3]


def trade_off():
    """Every call is a new non-dominated point; the first objective only worsens."""
    calls = itertools.count()

    def target(x):
        c = float(next(calls))

        return np.array([c, -c])

    return target


@pytest.mark.parametrize("style", STYLES)
def test_stagnation_does_not_fire_while_the_archive_changes(style):
    model = build(style)

    run(
        model,
        trade_off(),
        epochs=8,
        terminator=cm.EpochStagnation(2),
        history=True,
    )

    assert (model.report.epochs, model.report.reason) == (8, "epochs")
    assert {r.stall for r in model.history} == {0}


@pytest.mark.parametrize("style", STYLES)
def test_patience_fires_when_the_archive_stands_still(style):
    model = build(style, step=slow(0.002))
    patience = cm.MaxPatience(ms=20)

    run(model, per_row(1.0, 2.0), epochs=200, terminator=patience)

    assert model.report.reason == repr(patience)
    assert model.report.epochs < 200


def slow(seconds):
    def step(pop, ctx):
        time.sleep(seconds)
        sample(pop, ctx)

    return step


def test_patience_restarts_when_the_archive_changes():
    # 30 epochs of at least 10 ms each outlast the patience unless it restarts.
    model = build("declare", step=slow(0.01))

    run(model, trade_off(), epochs=30, terminator=cm.MaxPatience(ms=200))

    assert (model.report.epochs, model.report.reason) == (30, "epochs")


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize(
    "terminator, name",
    [
        (cm.TargetFitness(0.0, objective=2), "objective"),
        (cm.SpreadFitness(0.1), "SpreadFitness"),
        (cm.MaxEpoch(3) | cm.TargetFitness(0.0, objective=2), "objective"),
        (cm.MaxEpoch(3) & cm.SpreadFitness(0.1), "SpreadFitness"),
    ],
    ids=["target", "spread", "target-or", "spread-and"],
)
def test_fitness_terminators_raise(terminator, name, style):
    with pytest.raises(ValueError, match=name):
        run(build(style), two, terminator=terminator)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_history_and_callback_records_have_no_fitness_statistics(style, kind):
    seen = []
    model = build(style)

    run(
        model,
        Counted(two, kind).target,
        epochs=3,
        callback=seen.append,
        history=True,
    )

    for records in (seen, model.history):
        assert [r.epoch for r in records] == [-1, 0, 1, 2]
        assert [r.nfe for r in records] == [6, 12, 18, 24]
        assert all(np.isnan([r.best, r.mean, r.std]).all() for r in records)
        assert {r.pop_size for r in records} == {POP}


@pytest.mark.parametrize("suffix", [".jsonl", ".npz"])
def test_history_file_round_trip(tmp_path, suffix):
    path = tmp_path / f"run{suffix}"

    run(build("declare"), two, epochs=2, history=path)

    saved = cm.history.load(path)
    assert saved.meta["sense"] == ["min", "min"]
    assert saved.column("nfe").tolist() == [6, 12, 18]
    assert np.isnan(saved.column("best")).all()


def test_history_snapshots_split_objectives_from_solutions():
    history = cm.history.History(snapshots=True)

    run(build("declare"), two, epochs=2, history=history)

    saved = history.run
    assert [F.shape for F in saved.F] == [(POP, 2)] * 3
    assert [X.shape for X in saved.X] == [(POP, NDIM)] * 3
    np.testing.assert_allclose(saved.F[-1], two(saved.X[-1]))


# Step 2: a scalar run is unchanged


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_scalar_run_is_unchanged(style, kind):
    checked = []

    def init(pop, ctx):
        sample(pop, ctx)

        assert ctx.sense == "min"
        assert ctx.buff.shape == (POP, 1 + NDIM)
        assert cm.cast(pop.F).shape == (POP,)
        assert (~pop.F).shape == (POP,)
        assert pop.best == np.argmin(cm.cast(pop.F))
        checked.append(True)

    counted = Counted(sphere, kind)
    model = build(style, init)

    result = run(model, counted.target, sense="min", history=True)

    fitness, x = result
    assert checked == [True]
    assert isinstance(result, tuple)
    assert isinstance(fitness, float) and x.shape == (NDIM,)
    assert fitness == min(sphere(row) for row in counted.rows)
    assert len(counted.rows) == model.report.nfe == POP * 5
    assert model.history[-1].best == model.report.best == fitness


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
def test_scalar_buffer_properties_and_result_fields(style, kind):
    checked = []

    def init(pop, ctx):
        sample(pop, ctx)
        buff = ctx.buff

        assert buff.m == 1
        np.testing.assert_array_equal(buff.fitness, buff.raw[:, 0])
        np.testing.assert_array_equal(buff.solutions, buff.raw[:, 1:])
        checked.append(True)

    model = build(style, init, idle)

    result = run(model, Counted(sphere, kind).target, sense="min")

    assert checked == [True]
    assert result.fitness == result[0]
    assert result.solution is result[1]
    assert result.front is result[1]


@pytest.mark.parametrize("word", ["min", "max"])
@pytest.mark.parametrize("style", STYLES)
def test_one_entry_sense_is_the_scalar_run(style, word):
    senses = []

    def init(pop, ctx):
        senses.append(ctx.sense)
        sample(pop, ctx)

    plain = run(build(style, init), sphere, sense=word)
    wrapped = run(build(style, init), sphere, sense=(word,))

    assert senses == [word, word]
    assert wrapped[0] == plain[0]
    np.testing.assert_array_equal(wrapped[1], plain[1])


# Step 3: population ranking


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("sense", [MIN2, ("max", "min")], ids="-".join)
def test_front_pareto_and_crowding_cover_the_active_rows(sense, style, kind):
    checked = []

    def init(pop, ctx):
        sample(pop, ctx)
        pop.remove(1)
        pop.remove(4)
        active = np.flatnonzero(ctx.buff.mask[:])
        F = ctx.buff.fitness[active]
        expected = active[non_dominated_sort(F, sense) == 0]

        np.testing.assert_array_equal(pop.front, expected)
        np.testing.assert_array_equal(pop.pareto, expected)
        np.testing.assert_allclose(pop.crowding, crowding_distance(F))
        assert pop.crowding.shape == (6,)

        row = pop.insert(np.zeros(NDIM))
        assert pop.F[row].shape == (2,)
        assert pop.crowding.shape == (7,)
        checked.append(True)

    run(
        build(style, init, idle),
        Counted(two, kind).target,
        sense=sense,
        pop_size=8,
        pop_range=(2, 8),
    )

    assert checked == [True]


# Step 3: NSGA-II


@cm.declare()
def nsga2_twin(args, epoch, ctx):
    """NSGA-II survival with a plain Gaussian mutation as the offspring step."""
    pop = cm.PopulationSwarm(ctx.buff)
    sample(pop, ctx)

    for _ in epoch:
        trial = cm.PopulationSwarm(ctx.buff.snapshot)
        noise = ctx.rng.normal(0.0, 0.1, (pop.size, ctx.bounds.ndim))
        trial.compute << ctx.bounds.clip(cm.cast(pop.X) + noise)

        rows = np.vstack([~pop.access, ~trial.access])
        F = rows[:, : ctx.buff.m]
        rank = non_dominated_sort(F, ctx.sense)
        crowd = np.empty(len(rows))

        for front in range(rank.max() + 1):
            members = rank == front
            crowd[members] = crowding_distance(F[members])

        pop.assign << rows[np.lexsort((-crowd, rank))[: pop.size]]


@pytest.mark.parametrize("kind", KINDS)
def test_declare_nsga2_scores_each_offspring_once(kind):
    counted = Counted(two, kind)
    model = nsga2_twin(seed=3)

    result = run(model, counted.target, epochs=10, pop_size=20)

    check_front(result, capacity=20)
    np.testing.assert_allclose(result.fitness, two(result.solution))
    assert len(counted.rows) == model.report.nfe == 20 * 11


def zdt1(x):
    f1 = x[:, 0]
    g = 1.0 + 9.0 * x[:, 1:].mean(1)

    return np.stack([f1, g * (1.0 - np.sqrt(f1 / g))], axis=1)


def test_nsga2_example_reaches_the_zdt1_front():
    from nsga2_algorithm import NSGA2

    model = NSGA2(seed=1)

    result = model.solve(
        cm.vectorized_target(zdt1),
        [(0.0, 1.0)] * 10,
        epochs=200,
        pop_size=100,
        sense=MIN2,
    )

    check_front(result, ndim=10, capacity=100)
    np.testing.assert_allclose(result.fitness, zdt1(result.solution))
    f1, f2 = result.fitness.T
    assert np.median(f2 - (1.0 - np.sqrt(f1))) < 0.02
    assert f1.min() < 0.05
    assert f1.max() > 0.95
    assert model.report.nfe == 100 * 201
