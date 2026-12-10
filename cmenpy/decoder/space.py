"""Mixed spaces: ``cm.Space``, a row made of several spaces side by side."""

import abc
import itertools
import typing

import numpy as np

from cmenpy.decoder import (
    BaseDecoder,
    ModeType,
    binaries,
    booleans,
    categories,
    floats,
    integers,
    permutations,
    strings,
)
from cmenpy.hints import NDArrayType

# Keyword sugar: the value is the tuple of arguments of the factory ...
_ARGUMENT_KINDS: dict[str, typing.Callable[..., BaseDecoder]] = {
    "float": floats,
    "integer": integers,
    "string": strings,
    "category": categories,
}

# ... or the single ``n`` of the factory.
_COUNT_KINDS: dict[str, typing.Callable[[int], BaseDecoder]] = {
    "binary": binaries,
    "boolean": booleans,
    "permutation": permutations,
}


def _sugar_part(kind: str, value: typing.Any) -> BaseDecoder:
    """Build the part that the keyword ``kind`` stands for."""
    if kind in _COUNT_KINDS:
        return _COUNT_KINDS[kind](value)

    if kind in _ARGUMENT_KINDS:
        return _ARGUMENT_KINDS[kind](*value)

    kinds = [*_ARGUMENT_KINDS, *_COUNT_KINDS]

    raise TypeError(f"Unknown part {kind!r}; use one of {kinds}.")


class _SpaceMeta(abc.ABCMeta):
    """Makes ``Space[a, b, c]`` the same as ``Space(a, b, c)``."""

    def __getitem__(cls, parts: typing.Any) -> "Space":
        items = parts if isinstance(parts, tuple) else (parts,)

        return typing.cast("Space", cls(*items))


class Space(BaseDecoder, metaclass=_SpaceMeta):
    """A row that holds several spaces side by side. Its solution is a tuple.

    Declare the parts positionally, as in ``cm.Space(a, b)``, with brackets,
    as in ``cm.Space[a, b]``, or with keywords. A keyword takes a factory's
    arguments: ``float=(low, up, n_vars)``, ``integer=(low, up, n_vars)``,
    ``string=("a", "b")`` and ``category=(1, "a", None)`` are the factories of
    the same names, and ``binary=n``, ``boolean=n`` and ``permutation=n`` take
    the count. Keyword parts come after the positional ones, in keyword order.

    Keywords cannot repeat, so a space with two parts of the same kind needs the
    positional or bracket form. Typed code should use the call form, since
    mypy does not accept the bracket form.

    Each part owns a block of the row, so `generate` and `correct` act part by
    part. `decode` returns one entry per part, and `encode` takes the same tuple.

    Args:
        *parts: The decoders, one per block of the row.
        **sugar: Parts declared by keyword, as described above.

    Attributes:
        parts: The decoders, in row order.
        slices: The block of each part, as slices of the row.

    Raises:
        ValueError: If there are no parts.
        TypeError: If a keyword is not a part kind.
    """

    name = "space"

    def __init__(self, *parts: BaseDecoder, **sugar: typing.Any) -> None:
        """Declare the parts of the row."""
        blocks = [*parts, *(_sugar_part(k, v) for k, v in sugar.items())]

        if not blocks:
            raise ValueError("A space needs at least one part.")

        self.__parts = tuple(blocks)

        ends = itertools.accumulate((p.n_vars for p in blocks), initial=0)
        self.__slices = [slice(a, b) for a, b in itertools.pairwise(ends)]

        mode: ModeType = "native" if any(p.mode == "native" for p in blocks) else "keys"

        super().__init__(
            np.concatenate([p.low for p in blocks]),
            np.concatenate([p.up for p in blocks]),
            mode,
        )

    @property
    def parts(self) -> tuple[BaseDecoder, ...]:
        """The decoders, in row order."""
        return self.__parts

    @property
    def slices(self) -> list[slice]:
        """The block of each part, as slices of the row."""
        return list(self.__slices)

    def generate(self, rng: np.random.Generator, size: int) -> NDArrayType:
        """Sample ``size`` rows, each part drawing its own block in turn."""
        return np.hstack([p.generate(rng, size) for p in self.__parts])

    def correct(self, x: NDArrayType) -> NDArrayType:
        """Return a copy of ``x`` with each part correcting its own block."""
        rows = np.array(x, dtype=float)

        for part, s in zip(self.__parts, self.__slices):
            rows[..., s] = part.correct(rows[..., s])

        return rows

    def decode(self, x: NDArrayType) -> typing.Any:
        """Return a tuple with the decoded solution of each part."""
        return tuple(p.decode(x[..., s]) for p, s in zip(self.__parts, self.__slices))

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the tuple ``solution``.

        Raises:
            ValueError: If ``solution`` does not have one entry per part.
        """
        if len(solution) != len(self.__parts):
            raise ValueError(f"Need one entry per part, {len(self.__parts)} in all.")

        return np.concatenate(
            [p.encode(v) for p, v in zip(self.__parts, solution)], axis=-1
        )

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        return self.generate(rng, size)

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        return self.correct(rows)
