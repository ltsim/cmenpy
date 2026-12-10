"""Run data of a `Tracker` (`Meta`): read-only values, read as attributes."""

import copy
import functools
import typing

import numpy as np

from cmenpy.target import TargetFunction, VectorizedTarget

#: Version of the recorded layout.
SCHEMA = 2


class Meta:
    """Read-only run data, read as attributes (``meta.seed``).

    Args:
        values: Name and value of each attribute.
    """

    def __init__(self, values: typing.Mapping[str, typing.Any]) -> None:
        """Store ``values`` as the attributes."""
        self.__dict__.update(values)

    def __getattr__(self, name: str) -> typing.Any:
        """Reject a name that was not stored."""
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Reject any assignment."""
        raise AttributeError("Run data is read-only.")

    def __delattr__(self, name: str) -> None:
        """Reject any deletion."""
        raise AttributeError("Run data is read-only.")

    def __repr__(self) -> str:
        """Return a ``Meta(name=value, ...)`` representation."""
        values = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())

        return f"Meta({values})"


def plain(value: typing.Any) -> typing.Any:
    """Detach a value from the run: NumPy scalars become Python ones.

    Arrays, lists, dicts and sets are copied; anything else is kept as it is.

    Args:
        value: The value to store.

    Returns:
        The value to keep in the run data.
    """
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (np.ndarray, list, dict, set)):
        return copy.copy(value)

    return value


def objective_name(f: typing.Any) -> str:
    """Name of the objective: its function name, or else its class name.

    The wrappers of `cm.vectorized_target`, `TargetFunction` and
    ``functools.partial`` are looked through.

    Args:
        f: The objective passed to `solve`.

    Returns:
        The name.
    """
    while True:
        if isinstance(f, functools.partial):
            f = f.func
        elif isinstance(f, (VectorizedTarget, TargetFunction)):
            f = f.wrapped
        else:
            return str(getattr(f, "__name__", type(f).__name__))
