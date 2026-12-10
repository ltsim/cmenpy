"""Floats, categories, booleans and mixed spaces: ``cm.Space``."""

import typing

import numpy as np
import pytest

import cmenpy as cm

Build = typing.Callable[[], typing.Any]

DIST = np.abs(np.subtract.outer(np.arange(5.0), np.arange(5.0)))
POP = 8
EPOCHS = 5


def parts() -> list[typing.Any]:
    """One part of every flavour the mixed-space tests need."""
    return [
        cm.floats(-1.0, 2.0, 2),
        cm.integers(0, 5, 3, mode="native"),
        cm.strings("a", "b", "c", n_vars=2),
        cm.permutations(4, mode="native"),
        cm.booleans(3),
    ]


def mixed() -> typing.Any:
    return cm.Space(*parts())


DECODERS = [
    pytest.param(lambda: cm.floats(-1.0, 2.0, 4), id="floats"),
    pytest.param(
        lambda: cm.floats([0, 1, 2, 3], 9.5, mode="native"), id="floats-native"
    ),
    pytest.param(lambda: cm.categories(10, 20, 30, n_vars=4), id="categories"),
    pytest.param(
        lambda: cm.categories(1, "a", None, n_vars=4, mode="native"),
        id="categories-native",
    ),
    pytest.param(lambda: cm.strings("x", "yy", n_vars=4), id="strings"),
    pytest.param(lambda: cm.booleans(4), id="booleans"),
    pytest.param(lambda: cm.booleans(4, mode="native"), id="booleans-native"),
    pytest.param(mixed, id="space"),
    pytest.param(
        lambda: cm.Space(
            cm.tours(DIST),
            cm.knapsack([2, 3, 4], [3, 4, 5], 5, mode="native"),
            cm.choose(5, 2),
        ),
        id="space-problems",
    ),
]


def assert_same(a: typing.Any, b: typing.Any) -> None:
    """Compare decoded solutions: arrays, or tuples of arrays."""
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)

        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert np.shape(a) == np.shape(b)
        assert np.asarray(a).tolist() == np.asarray(b).tolist()


@pytest.mark.parametrize("build", DECODERS)
@pytest.mark.parametrize("size", [None, 30], ids=["row", "block"])
def test_encode_inverts_decode(build: Build, size: int | None) -> None:
    space = build()
    rows = space.generate(np.random.default_rng(3), size or 1)
    assert rows.shape == (size or 1, space.n_vars)

    fixed = space.correct(rows if size else rows[0])
    solution = space.decode(fixed)

    assert_same(space.decode(space.encode(solution)), solution)


@pytest.mark.parametrize("build", DECODERS)
def test_correct_is_idempotent_and_does_not_mutate(build: Build) -> None:
    space = build()
    wild = np.random.default_rng(4).normal(0, 5, (30, space.n_vars))
    before = wild.copy()
    fixed = space.correct(wild)

    assert np.array_equal(wild, before)
    assert np.array_equal(space.correct(fixed), fixed)
    space.encode(space.decode(fixed))  # raises if outside the space


@pytest.mark.parametrize("build", DECODERS)
def test_low_and_up_cover_every_variable(build: Build) -> None:
    space = build()

    assert np.shape(space.low) == np.shape(space.up) == (space.n_vars,)
    assert np.array_equal(space.low, space.bounds.lows)
    assert np.array_equal(space.up, space.bounds.ups)


def test_round_half_up() -> None:
    values = np.array([-1.5, -0.5, 0.5, 1.5, 2.5, 2.4])

    assert cm.BaseDecoder.round_half_up(values).tolist() == [-1, 0, 1, 2, 3, 2]


@pytest.mark.parametrize(
    ("build", "name"),
    [
        (lambda: cm.permutations(3), "permutations"),
        (lambda: cm.binaries(3), "binaries"),
        (lambda: cm.integers(0, 3), "integers"),
        (lambda: cm.floats(0, 1), "floats"),
        (lambda: cm.categories(1, 2), "categories"),
        (lambda: cm.booleans(3), "booleans"),
    ],
)
def test_decoders_are_named(build: Build, name: str) -> None:
    space = build()

    assert space.name == type(space).name == name


def test_floats_limits_and_clipping() -> None:
    keys = cm.floats([-1, 0], [1, 5])
    native = cm.floats([-1, 0], [1, 5], mode="native")
    wild = np.array([[-9.0, 9.0], [0.25, 2.5]])
    clipped = [[-1.0, 5.0], [0.25, 2.5]]

    assert isinstance(keys, cm.Floats)
    assert keys.low.tolist() == [-1, 0] and keys.up.tolist() == [1, 5]
    assert np.array_equal(keys.correct(wild), wild)  # keys rows stay continuous
    assert keys.decode(wild).tolist() == clipped
    assert native.correct(wild).tolist() == clipped
    assert native.decode(native.correct(wild)).dtype == float


@pytest.mark.parametrize("mode", ["keys", "native"])
@pytest.mark.parametrize(
    "choices",
    [("red", "green", "blue"), (1, "a", None), (1, "a", 2.5), (3.5, -1.0)],
)
def test_categories_return_the_choices_themselves(
    choices: tuple[typing.Any, ...], mode: str
) -> None:
    space = cm.categories(*choices, n_vars=len(choices), mode=mode)
    row = space.encode(list(choices[::-1]))
    decoded = space.decode(row).tolist()

    assert isinstance(space, cm.Categories) and isinstance(space, cm.Integers)
    assert row.dtype == float
    assert row.tolist() == list(range(len(choices)))[::-1]
    assert decoded == list(choices[::-1])
    # No silent coercion, for instance of a mix of numbers and strings to str.
    assert [type(v) for v in decoded] == [type(v) for v in choices[::-1]]


def test_categories_clip_wild_keys() -> None:
    space = cm.categories("a", "b", "c", n_vars=3)

    assert space.decode(np.array([-7.0, 1.2, 99.0])).tolist() == ["a", "b", "c"]


def test_strings_are_categories_of_str() -> None:
    space = cm.strings("sgd", "adam")

    assert type(space) is cm.Categories
    assert space.n_vars == 1
    assert space.decode(space.encode(["adam"])).tolist() == ["adam"]


@pytest.mark.parametrize("mode", ["keys", "native"])
def test_booleans_decode_to_bool(mode: str) -> None:
    space = cm.booleans(3, mode=mode)
    row = space.encode(np.array([True, False, True]))

    assert isinstance(space, cm.Booleans) and isinstance(space, cm.Binaries)
    assert row.dtype == float and row.tolist() == [1.0, 0.0, 1.0]
    assert space.decode(row).dtype == bool
    assert space.decode(row).tolist() == [True, False, True]
    assert space.decode(np.tile(row, (4, 1))).dtype == bool


@pytest.mark.parametrize(
    "build",
    [
        lambda: cm.floats(2, 1),
        lambda: cm.floats(0, 1, 0),
        lambda: cm.floats(0, 1, mode="bits"),
        lambda: cm.floats(0, 1).encode([2.0]),
        lambda: cm.categories(),
        lambda: cm.categories("a", "b").encode(["c"]),
        lambda: cm.strings("a", 1),
        lambda: cm.booleans(2).encode([0, 2]),
        lambda: cm.Space(),
        lambda: cm.Space(cm.booleans(2), cm.floats(0, 1)).encode(([True, False],)),
    ],
)
def test_invalid_declarations_raise(build: Build) -> None:
    # Make sure the failure is the intended one, not a missing name.
    assert all(hasattr(cm, n) for n in ("floats", "categories", "strings", "Space"))

    with pytest.raises((TypeError, ValueError)):
        build()


def test_space_slices_cover_every_variable_in_order() -> None:
    blocks = parts()
    space = cm.Space(*blocks)

    assert isinstance(space, cm.BaseDecoder)
    assert list(space.parts) == blocks
    assert all(isinstance(s, slice) for s in space.slices)
    assert [list(range(space.n_vars))[s] for s in space.slices] == [
        [0, 1],
        [2, 3, 4],
        [5, 6],
        [7, 8, 9, 10],
        [11, 12, 13],
    ]
    assert space.bounds.ndim == space.n_vars == 14
    assert np.array_equal(space.low, np.concatenate([p.low for p in blocks]))
    assert np.array_equal(space.up, np.concatenate([p.up for p in blocks]))


def test_space_mode_is_native_if_any_part_is() -> None:
    assert cm.Space(cm.floats(0, 1), cm.booleans(2)).mode == "keys"
    assert cm.Space(cm.floats(0, 1), cm.booleans(2, mode="native")).mode == "native"


def test_space_generates_part_by_part() -> None:
    rows = mixed().generate(np.random.default_rng(5), 10)
    rng = np.random.default_rng(5)

    assert np.array_equal(rows, np.hstack([p.generate(rng, 10) for p in parts()]))


@pytest.mark.parametrize("shape", [(14,), (20, 14)], ids=["row", "block"])
def test_space_corrects_and_decodes_each_slice(shape: tuple[int, ...]) -> None:
    space = mixed()
    wild = np.random.default_rng(6).normal(1, 4, shape)
    fixed = space.correct(wild)
    solution = space.decode(fixed)

    assert fixed.shape == shape
    assert isinstance(solution, tuple) and len(solution) == len(space.parts)

    for part, s, value in zip(space.parts, space.slices, solution):
        assert np.array_equal(fixed[..., s], part.correct(wild[..., s]))
        assert value.shape == (*shape[:-1], part.n_vars)
        assert_same(value, part.decode(fixed[..., s]))


def assert_same_space(a: typing.Any, b: typing.Any) -> None:
    assert [type(p) for p in a.parts] == [type(p) for p in b.parts]
    assert a.slices == b.slices
    assert np.array_equal(a.low, b.low)
    assert np.array_equal(a.up, b.up)

    rows = a.generate(np.random.default_rng(7), 10)
    assert np.array_equal(rows, b.generate(np.random.default_rng(7), 10))
    assert_same(a.decode(a.correct(rows)), b.decode(b.correct(rows)))


def test_bracket_form_equals_call_form() -> None:
    a, b, c = cm.floats(0, 1, 2), cm.strings("x", "y"), cm.booleans(2)

    assert isinstance(cm.Space[a, b, c], cm.Space)
    assert_same_space(cm.Space[a, b, c], cm.Space(a, b, c))
    assert_same_space(cm.Space[a], cm.Space(a))


def test_keyword_form_equals_bracket_form() -> None:
    # The keyword order is the part order.
    sugar = cm.Space(
        permutation=4,
        float=(-1.0, 1.0, 2),
        integer=(0, 5, 3),
        string=("a", "b"),
        category=(1, 2, 3),
        binary=2,
        boolean=3,
    )
    explicit = cm.Space[
        cm.permutations(4),
        cm.floats(-1.0, 1.0, 2),
        cm.integers(0, 5, 3),
        cm.strings("a", "b"),
        cm.categories(1, 2, 3),
        cm.binaries(2),
        cm.booleans(3),
    ]

    assert_same_space(sugar, explicit)


def search(ctx: typing.Any) -> None:
    """One step of a space-agnostic search: resample, keep what improves."""
    pop = cm.PopulationSwarm(ctx.buff)
    trial = cm.PopulationSwarm(ctx.buff.snapshot)
    trial.compute << ctx.space.generate(ctx.rng, pop.size)

    better = cm.is_best((trial.F, pop.F), ctx.sense)
    pop.assign[better] << trial.access[better]


def run(style: str, target: typing.Any, space: typing.Any) -> tuple[typing.Any, int]:
    """Solve with one model style; return the result and the run's NFE."""
    nfe = [0]

    def start(ctx: typing.Any) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.space.generate(ctx.rng, pop.size)

    def step(ctx: typing.Any) -> None:
        search(ctx)
        nfe[0] = ctx.target.nfe

    @cm.declare()
    def function_search(args: typing.Any, epoch: typing.Any, ctx: typing.Any) -> None:
        start(ctx)

        for _ in epoch:
            step(ctx)

    @cm.template
    class ClassSearch:
        def initialize(self, ctx: typing.Any) -> None:
            start(ctx)

        def evolve(self, e: int, ctx: typing.Any) -> None:
            step(ctx)

    model = function_search(seed=1) if style == "declare" else ClassSearch(seed=1)
    result = model.solve(target, space=space, epochs=EPOCHS, pop_size=POP)

    return result, nfe[0]


def solve_space() -> typing.Any:
    return cm.Space[
        cm.floats(-1.0, 1.0, 2),
        cm.strings("a", "b", "c"),
        cm.permutations(4, mode="native"),
        cm.booleans(3),
    ]


def assert_valid_solution(solution: typing.Any) -> None:
    x, label, order, bits = solution

    assert x.shape == (2,) and np.all(np.abs(x) <= 1)
    assert label.shape == (1,) and label[0] in ("a", "b", "c")
    assert sorted(order.tolist()) == [0, 1, 2, 3]
    assert bits.shape == (3,) and bits.dtype == bool


def score(solution: typing.Any) -> float:
    x, label, order, bits = solution

    return float(
        np.sum(x**2) + (label[0] != "b") + np.sum(order * [3, 2, 1, 0]) + bits.sum()
    )


@pytest.mark.parametrize("style", ["declare", "template"])
def test_solve_returns_a_decoded_tuple_and_counts_rows(style: str) -> None:
    seen = []

    def target(solution: typing.Any) -> float:
        assert isinstance(solution, tuple)
        assert_valid_solution(solution)
        seen.append(score(solution))

        return seen[-1]

    (fitness, solution), nfe = run(style, target, solve_space())

    assert isinstance(solution, tuple)
    assert_valid_solution(solution)
    assert fitness == min(seen) == score(solution)
    assert nfe == len(seen) == POP * (EPOCHS + 1)


@pytest.mark.parametrize("style", ["declare", "template"])
def test_vectorized_target_receives_a_tuple_of_blocks(style: str) -> None:
    sizes = []
    seen: list[float] = []

    @cm.vectorized_target
    def target(solution: typing.Any) -> typing.Any:
        assert isinstance(solution, tuple)
        assert [b.shape[1] for b in solution] == [2, 1, 4, 3]
        sizes.append(len(solution[0]))
        scores = [score(row) for row in zip(*solution)]
        seen.extend(scores)

        return np.array(scores)

    (fitness, solution), nfe = run(style, target, solve_space())

    assert_valid_solution(solution)
    assert fitness == min(seen) == score(solution)
    assert sizes == [POP] * (EPOCHS + 1)  # one call per block, not per row
    assert nfe == sum(sizes)
