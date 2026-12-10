"""Issue #53: a row scored through the buffer is repaired exactly once."""

import typing

import numpy as np
import pytest

import cmenpy as cm

N = 5
#: Invalid native rows: duplicates and out-of-range values.
WILD = np.random.default_rng(0).uniform(-3, 8, (4, N))


class Counting(cm.Permutations):
    """Counts the rows that go through `correct`."""

    repaired = 0

    def correct(self, x: typing.Any) -> typing.Any:
        self.repaired += len(np.atleast_2d(x))

        return super().correct(x)


def cost(tour: typing.Any) -> float:
    return float(tour @ np.arange(N))


@cm.vectorized_target
def costs(tours: typing.Any) -> typing.Any:
    return tours @ np.arange(N)


TARGETS = pytest.mark.parametrize("target", [cost, costs], ids=["rows", "block"])


def run(
    body: typing.Callable[[typing.Any, typing.Any], None],
    target: typing.Any,
    space: cm.BaseDecoder,
    **kwargs: typing.Any,
) -> tuple[float, typing.Any]:
    """Run ``body(ctx, pop)`` once inside a model."""

    @cm.declare()
    def probe(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        body(ctx, cm.PopulationSwarm(ctx.buff))

    options = {"pop_size": 4, **kwargs}

    return probe(seed=1).solve(target, space=space, epochs=1, **options)


WRITES: dict[str, tuple[int, typing.Callable[[typing.Any], None]]] = {
    "block": (4, lambda pop: pop.compute << WILD),
    "X": (4, lambda pop: pop.X << WILD),
    "row": (1, lambda pop: pop.compute[2] << WILD[0]),
    "numpy-int-row": (1, lambda pop: pop.compute[np.intp(1)] << WILD[0]),
    "indices": (2, lambda pop: pop.compute[np.array([0, 3])] << WILD[:2]),
    "slice": (3, lambda pop: pop.compute[1:] << WILD[1:]),
    "one-row-block": (1, lambda pop: pop.compute[[2]] << WILD[:1]),
}


@TARGETS
@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("mode", ["keys", "native"])
def test_each_written_row_is_repaired_once(
    target: typing.Any, write: str, mode: cm.decoder.ModeType
) -> None:
    rows, action = WRITES[write]
    space = Counting(N, mode=mode)

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        action(pop)
        assert space.repaired == rows
        assert ctx.target.nfe == rows

    run(body, target, space)


@TARGETS
def test_insert_repairs_once(target: typing.Any) -> None:
    space = Counting(N, mode="native")

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        i = pop.insert(WILD[0])
        assert space.repaired == 1
        assert np.array_equal(
            ctx.buff.raw[i, 1:], cm.permutations(N, "native").correct(WILD[0])
        )

    run(body, target, space, pop_size=2, pop_range=(2, 4))


@TARGETS
def test_direct_calls_still_repair(target: typing.Any) -> None:
    """Also after a buffer write: skipping the repair must not stick."""
    space = Counting(N, mode="native")
    plain = cm.permutations(N, mode="native")

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        pop.compute << WILD
        space.repaired = 0

        score = ctx.target(WILD[0].copy())

        assert space.repaired == 1
        assert score == cost(plain.correct(WILD[0]).astype(int))

        if ctx.target.vectorized:
            space.repaired = 0
            scores = ctx.target.evaluate_matrix(WILD.copy())

            assert space.repaired == len(WILD)
            assert np.array_equal(scores, costs(plain.correct(WILD).astype(int)))

    run(body, target, space)


def test_direct_calls_repair_after_a_failed_write() -> None:
    space = Counting(N, mode="native")
    fail = [True]

    def flaky(tour: typing.Any) -> float:
        if fail.pop() if fail else False:
            raise RuntimeError("boom")

        assert sorted(tour) == list(range(N))
        return cost(tour)

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        with pytest.raises(RuntimeError):
            pop.compute << WILD

        space.repaired = 0
        ctx.target(WILD[1].copy())
        assert space.repaired == 1

    run(body, flaky, space)


@TARGETS
def test_stored_rows_and_result_are_repaired(target: typing.Any) -> None:
    space = Counting(N, mode="native")
    fixed = cm.permutations(N, mode="native").correct(WILD)

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        pop.compute << WILD
        assert np.array_equal(ctx.buff.raw[:, 1:], fixed)
        assert np.array_equal(ctx.target.best[1], fixed[np.argmin(ctx.buff.raw[:, 0])])

        pop.compute[2] << WILD[0]
        assert np.array_equal(ctx.buff.raw[2, 1:], fixed[0])

    fitness, tour = run(body, target, space)

    assert sorted(tour) == list(range(N))
    assert fitness == cost(tour)


def test_an_objective_that_edits_its_argument_leaves_the_buffer_alone() -> None:
    """Guard: with one repair, the stored copy still has to be private."""

    class Same(cm.Permutations):
        def decode(self, x: typing.Any) -> typing.Any:
            return x  # the objective gets the very array it is given

    def destructive(x: typing.Any) -> float:
        x[...] = -1.0
        return 0.0

    def body(ctx: typing.Any, pop: typing.Any) -> None:
        pop.compute << WILD
        pop.compute[0] << WILD[0]
        assert ctx.buff.raw[:, 1:].min() >= 0

    run(body, destructive, Same(N, mode="native"))
