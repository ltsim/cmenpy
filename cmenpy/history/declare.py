"""Declaring custom metrics: `metrics`, `metric`, the hooks and `DiversityMetrics`."""

import math
import typing

import numpy as np

from cmenpy.fields import bind_fields, install_constants, is_record
from cmenpy.history.views import State
from cmenpy.mixin import module

#: Columns every data row has; a metric or record cannot take these names.
BUILTIN_COLUMNS = (
    "epoch",
    "nfe",
    "best",
    "mean",
    "std",
    "pop_size",
    "best_index",
    "front_size",
    "wall_time",
    "elapsed",
    "stall",
    "stall_time",
)

_MethodT = typing.TypeVar("_MethodT", bound=typing.Callable[..., typing.Any])
_ClassT = typing.TypeVar("_ClassT", bound=type)


class Hook(typing.NamedTuple):
    """A declared hook: its method name, kind and arguments."""

    name: str
    kind: str
    args: tuple[typing.Any, ...]


class Declaration(typing.NamedTuple):
    """What a metrics class records.

    Attributes:
        records: Names of the ``cm.Record`` fields.
        metrics: ``(name, per_objective)`` of every metric.
        hooks: The hooks, in declaration order.
    """

    records: tuple[str, ...]
    metrics: tuple[tuple[str, bool], ...]
    hooks: tuple[Hook, ...]


def declaration_of(instance: typing.Any) -> Declaration | None:
    """Return the declaration of a metrics instance, or ``None`` if it is not one."""
    found: Declaration | None = type(instance).__dict__.get("__cm_metrics__")

    return found


def count(name: str, value: typing.Any) -> int:
    """Return ``value`` as an ``int`` of 1 or more, rejecting anything else.

    Args:
        name: Name of the argument, for the error message.
        value: The value to check.

    Returns:
        The value.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If it is below 1.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"`{name}` must be an integer, not {value!r}.")

    if value < 1:
        raise ValueError(f"`{name}` must be at least 1, not {value}.")

    return int(value)


def _mark(method: _MethodT, kind: str, args: tuple[typing.Any, ...]) -> _MethodT:
    """Tag ``method`` as a metric or hook; it can only be one of them."""
    if hasattr(method, "__cm_mark__"):
        raise TypeError(f"'{method.__name__}' is already a metric or a hook.")

    typing.cast(typing.Any, method).__cm_mark__ = (kind, args)

    return method


@typing.overload
def metric(method: _MethodT) -> _MethodT: ...


@typing.overload
def metric(*, per_objective: bool = ...) -> typing.Callable[[_MethodT], _MethodT]: ...


def metric(
    method: typing.Callable[..., typing.Any] | None = None,
    *,
    per_objective: bool = False,
) -> typing.Any:
    """Record a method of a metrics class as a data column.

    The method receives a `cm.history.State` at every kept boundary and
    returns a number.

    Args:
        method: The method, when used as ``@cm.metric``.
        per_objective: The method returns one value per objective.

    Returns:
        The method, or a decorator when called with options only.

    Raises:
        TypeError: If the method is already a metric or a hook.
    """

    def wrapper(func: _MethodT) -> _MethodT:
        return _mark(func, "metric", (bool(per_objective),))

    return wrapper if method is None else wrapper(method)


def on_improve(method: _MethodT) -> _MethodT:
    """Call the method after a block that improves the best or the Pareto archive.

    A hook receives a `cm.history.Event` and returns a number to store in
    ``tracker.events``, or ``None``.

    Args:
        method: A method of a metrics class.

    Returns:
        The method.

    Raises:
        TypeError: If the method is already a metric or a hook.
    """
    return _mark(method, "improve", ())


def on_nfe(n: int) -> typing.Callable[[_MethodT], _MethodT]:
    """Call the method once, after the block that holds evaluation ``n``.

    Args:
        n: The evaluation count, 1 or more.

    Returns:
        The decorator of a hook; see `on_improve`.

    Raises:
        TypeError: If ``n`` is not an integer.
        ValueError: If ``n`` is below 1.
    """
    n = count("n", n)

    return lambda method: _mark(method, "nfe", (n,))


def on_target(*values: float) -> typing.Callable[[_MethodT], _MethodT]:
    """Call the method once, when a solution first reaches the target.

    A solution reaches it when every objective is at least as good as its
    value, following the ``sense`` of the run.

    Args:
        *values: One value per objective; `solve` raises ``ValueError``
            otherwise.

    Returns:
        The decorator of a hook; see `on_improve`.
    """
    goal = tuple(float(value) for value in values)

    return lambda method: _mark(method, "target", goal)


def _collect(cls: type, sources: tuple[type, ...]) -> Declaration:
    """Gather and check the records, metrics and hooks of ``cls``.

    ``sources`` give the declaration order: the mixins, then the class body.
    """
    hints = typing.get_type_hints(cls, include_extras=True)
    records = tuple(name for name, hint in hints.items() if is_record(hint))
    names = dict.fromkeys(
        name
        for source in sources
        for klass in reversed(source.__mro__)
        for name in vars(klass)
    )
    metrics: list[tuple[str, bool]] = []
    hooks: list[Hook] = []

    for name in names:
        # The definition that wins in the MRO decides.
        owner = next(klass for klass in cls.__mro__ if name in vars(klass))
        mark = getattr(vars(owner)[name], "__cm_mark__", None)

        if mark is None:
            continue

        kind, args = mark

        if name == "initialize" or name.startswith("_") or name in records:
            raise TypeError(f"'{name}' cannot be the name of a metric or hook.")

        if kind == "metric":
            metrics.append((name, args[0]))
        else:
            hooks.append(Hook(name, kind, args))

    for name in (*records, *(name for name, _ in metrics)):
        if name in BUILTIN_COLUMNS or name.startswith("_"):
            raise TypeError(f"'{name}' cannot be the name of a data column.")

    return Declaration(records, tuple(metrics), tuple(hooks))


def _declare(body: type, mixins: tuple[type, ...]) -> type:
    """Build the metrics class of ``body`` and its ``mixins``."""
    for mixin in mixins:
        if not (isinstance(mixin, type) and "__cm_module__" in vars(mixin)):
            raise TypeError(f"Metrics mixin {mixin!r} is not a cm.module class.")

    # A subclass, so the class body wins over the mixins, then the leftmost one.
    cls = type(
        body.__name__,
        (body, *mixins),
        {
            "__module__": body.__module__,
            "__qualname__": body.__qualname__,
            "__doc__": body.__doc__,
        },
    )
    install_constants(cls)
    declaration = _collect(cls, (*mixins, body))
    # The class gets new attributes the type checker knows nothing about.
    built = typing.cast(typing.Any, cls)
    original_init = built.__init__

    def __init__(self: typing.Any, *args: typing.Any, **kwargs: typing.Any) -> None:
        # Imported here: the model package imports this one while being built.
        from cmenpy.compile.prepare import kernels
        from cmenpy.model import pop_compile_options

        options, prepare = pop_compile_options(kwargs)
        self._compile_options = options
        bound = bind_fields(cls, self, args, kwargs, ())

        if original_init is not object.__init__:
            original_init(self, *args, **kwargs)
        elif len(args) > len(bound):
            raise TypeError(f"{cls.__name__} got too many positional arguments.")

        if prepare:
            kernels(cls, options)

    built.__init__ = __init__
    built.__cm_metrics__ = declaration

    return cls


@typing.overload
def metrics(body: _ClassT, /) -> _ClassT: ...


@typing.overload
def metrics(*mixins: type) -> typing.Callable[[_ClassT], _ClassT]: ...


def metrics(*mixins: type) -> typing.Any:
    """Declare a class of custom metrics for ``cm.Tracker(metrics=...)``.

    Methods marked with `cm.metric` become data columns and methods marked
    with a hook fill ``tracker.events``; ``cm.Record`` fields are columns
    filled by ``ctx.record``. Fields are declared and bound as in
    `cm.template`. An optional ``initialize(self, state)`` runs at the start
    of each run, before any evaluation.

    Args:
        *mixins: `cm.module` classes to include. A single class that is not
            one is the class being declared (``@cm.metrics``).

    Returns:
        The metrics class, or a decorator.

    Raises:
        TypeError: If a mixin is not a `cm.module` class, or a name is not
            allowed for a column or hook.

    Examples:
        ::

            @cm.metrics(cm.DiversityMetrics)
            class MyMetrics:
                mu_f: cm.Record[float]

                @cm.metric
                def gap(self, state):
                    return abs(state.best)

            tracker = cm.Tracker(metrics=MyMetrics())
    """
    only = mixins[0] if len(mixins) == 1 else None

    if isinstance(only, type) and "__cm_module__" not in vars(only):
        return _declare(only, ())

    return lambda body: _declare(body, mixins)


@module
class DiversityMetrics:
    """Mixin recording ``diversity``, the spread of the active population."""

    @metric
    def diversity(self, state: State) -> float:
        """Mean distance to the centroid, each variable scaled by its bounds.

        In a combinatorial space the rows of the decoded solutions are
        measured, so rows that decode to one solution count as equal.

        Args:
            state: The run at the boundary.

        Returns:
            The diversity, or NaN when no row has been written.
        """
        X = state.X
        X = X[~np.isnan(X).any(axis=1)]

        if not len(X):
            return math.nan

        space = state.space

        if space is not None:
            X = space.encode(space.decode(space.correct(X)))

        span = state.bounds.ups - state.bounds.lows
        scaled = (X - state.bounds.lows) / np.where(span > 0, span, 1.0)

        return float(np.linalg.norm(scaled - scaled.mean(axis=0), axis=1).mean())
