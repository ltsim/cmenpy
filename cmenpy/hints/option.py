"""Literal option types (e.g. the optimization sense)."""

import typing

#: Optimization direction: ``"min"`` or ``"max"``.
SenseType = typing.Literal["min", "max"]

#: What `solve` accepts for ``sense``: one direction, or one per objective.
SenseSpec: typing.TypeAlias = SenseType | typing.Sequence[SenseType]

#: The ``sense`` of a run: a string, or a tuple for two or more objectives.
RunSense: typing.TypeAlias = SenseType | tuple[SenseType, ...]
