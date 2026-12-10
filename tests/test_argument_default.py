"""A ``cm.Argument[type, default]`` template field stores its default when unbound."""

import typing

import cmenpy as cm


def test_template_default_without_range_is_stored_when_unbound() -> None:
    seen: list[typing.Any] = []

    @cm.template
    class Model:
        k: cm.Argument[int, 5]

        def initialize(self, ctx: typing.Any) -> None:
            seen.append(self.k)

        def evolve(self, e: typing.Any, ctx: typing.Any) -> None: ...

    Model().solve(lambda x: 0.0, [(0, 1)], 1, 2)
    Model(k=3).solve(lambda x: 0.0, [(0, 1)], 1, 2)

    assert seen == [5, 3]
