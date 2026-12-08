"""Decoders: the combinatorial search spaces accepted by ``solve(space=...)``.

The population buffer stays a flat ``float64`` array. A decoder says what its
rows mean: how to sample them, how to repair them, and how to turn them into
the solution handed to the objective.
"""

import abc
import operator
import typing

import numpy as np

from cmenpy.bounds import Bounds
from cmenpy.hints import NDArrayType

ModeType = typing.Literal["keys", "native"]


class BaseDecoder(abc.ABC):
    """A search space whose rows are decoded before they are scored.

    Every method works on one row of shape ``(n_vars,)`` or on a block of
    shape ``(pop, n_vars)``.

    The ``mode`` picks what the buffer holds:

    * ``"keys"`` (default): rows stay continuous and are only decoded, so
      optimizers written for continuous problems work unchanged.
    * ``"native"``: rows hold the solution itself (the permutation, the bits
      or the integers), repaired before every evaluation, so moves can act on
      it directly.

    Override `correct` to enforce a problem constraint. Whatever it returns is
    what gets scored and stored. It must be idempotent: a stored row is
    corrected once when it is written, but it can be corrected again when it
    is read back, for instance by a direct call to the target or by `result`.

    Args:
        low: Lower limit of each row entry, one per variable.
        up: Upper limit of each row entry, one per variable.
        mode: ``"keys"`` or ``"native"``.

    Attributes:
        name: Short name of the space, such as ``"permutations"``.
        n_vars: Length of a row.
        mode: ``"keys"`` or ``"native"``.
        bounds: Limits of the stored rows.

    Raises:
        ValueError: If there are no variables or ``mode`` is unknown.
    """

    name: typing.ClassVar[str]

    def __init__(self, low: NDArrayType, up: NDArrayType, mode: ModeType) -> None:
        """Store the row limits and the mode. See class docstring."""
        if mode not in ("keys", "native"):
            raise ValueError(f"Unknown mode {mode!r}; use 'keys' or 'native'.")

        if not len(low):
            raise ValueError("A search space needs at least one variable.")

        self.__mode: ModeType = mode
        self.__bounds = Bounds(list(zip(low.tolist(), up.tolist())))

    @property
    def n_vars(self) -> int:
        """Length of a row."""
        return self.__bounds.ndim

    @property
    def mode(self) -> ModeType:
        """``"keys"`` or ``"native"``."""
        return self.__mode

    @property
    def bounds(self) -> Bounds:
        """Limits of the stored rows."""
        return self.__bounds

    @property
    def low(self) -> NDArrayType:
        """Lower limit of every row entry, one per variable.

        Unlike ``Bounds.low``, which is the first dimension only.
        """
        return self.__bounds.lows

    @property
    def up(self) -> NDArrayType:
        """Upper limit of every row entry, one per variable.

        Unlike ``Bounds.up``, which is the first dimension only.
        """
        return self.__bounds.ups

    @staticmethod
    def round_half_up(x: typing.Any) -> NDArrayType:
        """Round to the nearest integer, halves upwards: ``-0.5`` gives ``0``."""
        return np.floor(np.asarray(x, dtype=float) + 0.5)

    def generate(self, rng: np.random.Generator, size: int) -> NDArrayType:
        """Sample ``size`` random rows.

        Args:
            rng: The generator to draw from, usually ``ctx.rng``.
            size: Number of rows.

        Returns:
            A ``(size, n_vars)`` float block.
        """
        if self.__mode == "native":
            return self._sample(rng, size)

        low, up = np.array(list(self.__bounds), dtype=float).T

        return rng.uniform(low, up, (size, self.n_vars))

    def correct(self, x: NDArrayType) -> NDArrayType:
        """Return a valid copy of the row or block ``x``.

        In ``"keys"`` mode every real row is already valid, so it is copied
        as it is.
        """
        rows = np.array(x, dtype=float)

        return self._repair(rows) if self.__mode == "native" else rows

    @abc.abstractmethod
    def decode(self, x: NDArrayType) -> typing.Any:
        """Turn a corrected row or block into the solution handed to the objective.

        The solution is an array for most spaces and a tuple of arrays for `Space`.
        """

    @abc.abstractmethod
    def encode(self, solution: typing.Any) -> NDArrayType:
        """Turn a solution back into a row, for example to seed a population.

        Raises:
            ValueError: If ``solution`` does not belong to this space.
        """

    @abc.abstractmethod
    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        """Sample ``size`` native rows."""

    @abc.abstractmethod
    def _repair(self, rows: NDArrayType) -> NDArrayType:
        """Make native rows valid, leaving valid rows unchanged."""


_TIE_SEED = 52


def _tie_order(n: int) -> NDArrayType:
    """Return the fixed pseudo-random ranking of ``n`` items used to break ties."""
    return np.random.default_rng(_TIE_SEED).permutation(n)


class Permutations(BaseDecoder):
    """Orderings of ``0 .. n-1``: tours, schedules, assignments.

    In ``"keys"`` mode a row is a vector of random keys and the solution lists
    the items in ascending key order. Equal keys are not ordered by item
    number: they follow a fixed pseudo-random ranking of the items that depends
    only on ``n``, so the result is reproducible and does not favour the input
    order. Keys that differ decode exactly like a plain argsort. In
    ``"native"`` mode a row is the permutation, and a broken row is repaired by
    ranking its values.

    Args:
        n: Number of items.
        mode: ``"keys"`` (default) or ``"native"``.
    """

    name = "permutations"

    def __init__(self, n: int, mode: ModeType = "keys") -> None:
        """Declare the orderings of ``n`` items."""
        n = operator.index(n)
        up = 1.0 if mode == "keys" else n - 1.0

        super().__init__(np.zeros(n), np.full(n, up), mode)

        self.__tie = _tie_order(n)

    def decode(self, x: NDArrayType) -> NDArrayType:
        """Return the permutation held (or ranked) by ``x``."""
        if self.mode == "keys":
            keys = np.asarray(x)
            ties = np.broadcast_to(self.__tie, keys.shape)

            return np.lexsort((ties, keys), axis=-1)

        return np.rint(x).astype(np.intp)

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the permutation ``solution``."""
        order = np.asarray(solution)

        if order.shape[-1] != self.n_vars or np.any(
            np.sort(order, axis=-1) != np.arange(self.n_vars)
        ):
            raise ValueError(f"Not a permutation of 0..{self.n_vars - 1}.")

        if self.mode == "native":
            return order.astype(float)

        return (np.argsort(order, axis=-1) + 0.5) / self.n_vars

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        identity = np.tile(np.arange(self.n_vars, dtype=float), (size, 1))

        return rng.permuted(identity, axis=1)

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        ranks = np.argsort(np.argsort(rows, axis=-1, kind="stable"), axis=-1)

        return ranks.astype(float)


class Binaries(BaseDecoder):
    """Vectors of ``n`` bits: subset selection such as the knapsack problem.

    A row entry above ``0.5`` means 1.

    Args:
        n: Number of bits.
        mode: ``"keys"`` (default) or ``"native"``.
    """

    name = "binaries"

    def __init__(self, n: int, mode: ModeType = "keys") -> None:
        """Declare the vectors of ``n`` bits."""
        n = operator.index(n)

        super().__init__(np.zeros(n), np.ones(n), mode)

    def decode(self, x: NDArrayType) -> NDArrayType:
        """Return the bits (0 or 1) of ``x``."""
        return (np.asarray(x) > 0.5).astype(np.intp)

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the bit vector ``solution``."""
        bits = np.asarray(solution)

        if bits.shape[-1] != self.n_vars or not np.all((bits == 0) | (bits == 1)):
            raise ValueError(f"Not a vector of {self.n_vars} bits.")

        return bits.astype(float)

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        return rng.integers(0, 2, (size, self.n_vars)).astype(float)

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        return (rows > 0.5).astype(float)


class Integers(BaseDecoder):
    """Integer vectors with inclusive limits.

    ``low`` and ``up`` are a number or one number per variable. In ``"keys"``
    mode the stored rows range over ``[low - 0.5, up + 0.5]``, so every
    integer, the ends included, gets an interval of the same width.

    Args:
        low: Smallest value (inclusive).
        up: Largest value (inclusive).
        n_vars: Number of variables, when ``low`` and ``up`` are numbers.
        mode: ``"keys"`` (default) or ``"native"``.

    Raises:
        ValueError: If a limit is not an integer or ``low > up``.
    """

    name = "integers"

    def __init__(
        self,
        low: typing.Any,
        up: typing.Any,
        n_vars: int = 1,
        mode: ModeType = "keys",
    ) -> None:
        """Declare the integer vectors between ``low`` and ``up``."""
        shape = np.broadcast_shapes(np.shape(low), np.shape(up), (n_vars,))
        self.__low = np.array(np.broadcast_to(low, shape), dtype=float)
        self.__up = np.array(np.broadcast_to(up, shape), dtype=float)

        limits = np.concatenate([self.__low, self.__up])

        if np.any(limits != np.floor(limits)) or np.any(self.__low > self.__up):
            raise ValueError("Limits must be integers with low <= up.")

        margin = 0.5 if mode == "keys" else 0.0

        super().__init__(self.__low - margin, self.__up + margin, mode)

    def __round(self, x: NDArrayType) -> NDArrayType:
        values = self.round_half_up(x)
        values = np.where(np.isnan(values), self.__low, values)

        return np.clip(values, self.__low, self.__up)

    def decode(self, x: NDArrayType) -> NDArrayType:
        """Return ``x`` rounded half up and clipped to the limits."""
        return self.__round(x).astype(np.intp)

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the integer vector ``solution``."""
        values = np.asarray(solution, dtype=float)

        if values.shape[-1] != self.n_vars or np.any(values != self.__round(values)):
            raise ValueError("Not an integer vector inside the limits.")

        return values.copy()

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        low, up = self.__low.astype(np.int64), self.__up.astype(np.int64)

        return rng.integers(low, up + 1, (size, self.n_vars)).astype(float)

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        return self.__round(rows)


class Booleans(Binaries):
    """Vectors of ``n`` bits that decode to ``bool``. See `Binaries`.

    Args:
        n: Number of bits.
        mode: ``"keys"`` (default) or ``"native"``.
    """

    name = "booleans"

    def decode(self, x: NDArrayType) -> typing.Any:
        """Return the bits of ``x`` as a boolean array."""
        return np.asarray(x) > 0.5


class Floats(BaseDecoder):
    """Real vectors between ``low`` and ``up``.

    ``low`` and ``up`` are a number or one number per variable. In ``"keys"``
    mode the rows are continuous, and `decode` clips them to the limits. In
    ``"native"`` mode `correct` clips the stored rows.

    Args:
        low: Smallest value of each variable.
        up: Largest value of each variable.
        n_vars: Number of variables, when ``low`` and ``up`` are numbers.
        mode: ``"keys"`` (default) or ``"native"``.

    Raises:
        ValueError: If some ``low`` is above its ``up`` or a limit is NaN, or
            ``mode`` is unknown.
    """

    name = "floats"

    def __init__(
        self,
        low: typing.Any,
        up: typing.Any,
        n_vars: int = 1,
        mode: ModeType = "keys",
    ) -> None:
        """Declare the real vectors between ``low`` and ``up``."""
        shape = np.broadcast_shapes(np.shape(low), np.shape(up), (n_vars,))
        self.__low = np.array(np.broadcast_to(low, shape), dtype=float)
        self.__up = np.array(np.broadcast_to(up, shape), dtype=float)

        # Written so that NaN fails the check.
        if not np.all(self.__low <= self.__up):
            raise ValueError("Limits must satisfy low <= up.")

        super().__init__(self.__low, self.__up, mode)

    def decode(self, x: NDArrayType) -> typing.Any:
        """Return ``x`` clipped to the limits."""
        return np.clip(np.asarray(x, dtype=float), self.low, self.up)

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the vector ``solution``."""
        values = np.asarray(solution, dtype=float)

        # Written so that NaN fails the check.
        if (
            values.ndim == 0
            or values.shape[-1] != self.n_vars
            or not np.all((values >= self.low) & (values <= self.up))
        ):
            raise ValueError("Not a vector inside the limits.")

        return values.copy()

    def _sample(self, rng: np.random.Generator, size: int) -> NDArrayType:
        return rng.uniform(self.__low, self.__up, (size, self.n_vars))

    def _repair(self, rows: NDArrayType) -> NDArrayType:
        return np.clip(rows, self.low, self.up)


class Categories(Integers):
    """A choice among fixed values of any type. See `Integers`.

    Each variable holds the index of one choice. `decode` returns the choices
    themselves, so numbers, strings and ``None`` keep their types: the solution
    is an object array. `encode` finds a choice that is equal to the value and
    of the same type, where a NumPy scalar counts as the Python value it holds.

    Args:
        *choices: The values to choose from. There must be at least one.
        n_vars: Number of variables, each one choice.
        mode: ``"keys"`` (default) or ``"native"``.

    Raises:
        ValueError: If there are no choices, or ``mode`` is unknown.
    """

    name = "categories"

    def __init__(
        self,
        *choices: typing.Any,
        n_vars: int = 1,
        mode: ModeType = "keys",
    ) -> None:
        """Declare the vectors whose entries are picked from ``choices``."""
        if not choices:
            raise ValueError("Give at least one choice.")

        super().__init__(0, len(choices) - 1, n_vars, mode)

        self.__choices = np.empty(len(choices), dtype=object)

        for i, choice in enumerate(choices):
            self.__choices[i] = choice

    def decode(self, x: NDArrayType) -> typing.Any:
        """Return the chosen values, an object array of ``x``'s shape."""
        return self.__choices[super().decode(x)]

    def encode(self, solution: typing.Any) -> NDArrayType:
        """Return the row whose decoding is the values ``solution``.

        Raises:
            ValueError: If a value is not one of the choices.
        """
        # NumPy would split a tuple choice into its items, so then the
        # nesting is walked by hand.
        if any(isinstance(choice, tuple) for choice in self.__choices):
            index = np.array(self.__nested(solution, top=True), dtype=float)
        else:
            values = np.asarray(solution, dtype=object)
            found = [self.__index(value) for value in values.reshape(-1)]
            index = np.array(found, dtype=float).reshape(values.shape)

        if index.ndim == 0 or index.shape[-1] != self.n_vars:
            raise ValueError(f"Need {self.n_vars} choices per row.")

        return index

    def __nested(self, value: typing.Any, top: bool = False) -> typing.Any:
        # The outermost level is a row or a block, never a choice.
        if not top:
            found = self.__find(value)

            if found is not None:
                return found

        if isinstance(value, (list, tuple, np.ndarray)):
            return [self.__nested(item) for item in value]

        raise ValueError(f"{value!r} is not one of the choices.")

    def __find(self, value: typing.Any) -> int | None:
        if isinstance(value, np.generic):
            value = value.item()

        for i, choice in enumerate(self.__choices):
            if isinstance(choice, np.generic):
                choice = choice.item()

            if type(choice) is type(value) and choice == value:
                return i

        return None

    def __index(self, value: typing.Any) -> int:
        found = self.__find(value)

        if found is None:
            raise ValueError(f"{value!r} is not one of the choices.")

        return found


def floats(
    low: typing.Any, up: typing.Any, n_vars: int = 1, mode: ModeType = "keys"
) -> Floats:
    """Declare a space of real vectors between ``low`` and ``up``. See `Floats`."""
    return Floats(low, up, n_vars, mode)


def categories(
    *choices: typing.Any, n_vars: int = 1, mode: ModeType = "keys"
) -> Categories:
    """Declare a space of vectors whose entries are picked from ``choices``.

    Examples:
        ::

            optimizer = cm.categories("sgd", "adam", "rmsprop", n_vars=2)
    """
    return Categories(*choices, n_vars=n_vars, mode=mode)


def strings(
    *choices: typing.Any, n_vars: int = 1, mode: ModeType = "keys"
) -> Categories:
    """Declare a space of vectors whose entries are picked from ``str`` choices.

    Raises:
        TypeError: If a choice is not a ``str``. Use `categories` for other values.
    """
    if not all(isinstance(choice, str) for choice in choices):
        raise TypeError("strings() takes str choices only; use categories().")

    return Categories(*choices, n_vars=n_vars, mode=mode)


def booleans(n: int, mode: ModeType = "keys") -> Booleans:
    """Declare a space of vectors of ``n`` booleans. See `Booleans`."""
    return Booleans(n, mode)


def permutations(n: int, mode: ModeType = "keys") -> Permutations:
    """Declare a space of orderings of ``n`` items. See `Permutations`.

    Examples:
        ::

            space = cm.permutations(len(cities), mode="native")
            best, tour = model.solve(
                length, space=space, epochs=500, pop_size=40
            )
    """
    return Permutations(n, mode)


def binaries(n: int, mode: ModeType = "keys") -> Binaries:
    """Declare a space of vectors of ``n`` bits. See `Binaries`."""
    return Binaries(n, mode)


def integers(
    low: typing.Any, up: typing.Any, n_vars: int = 1, mode: ModeType = "keys"
) -> Integers:
    """Declare a space of integer vectors. See `Integers`."""
    return Integers(low, up, n_vars, mode)


__all__ = [
    "BaseDecoder",
    "Binaries",
    "Booleans",
    "Categories",
    "Floats",
    "Integers",
    "ModeType",
    "Permutations",
    "binaries",
    "booleans",
    "categories",
    "floats",
    "integers",
    "permutations",
    "strings",
]
