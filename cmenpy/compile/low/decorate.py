"""Shared decorator factory machinery for the kernel decorators."""

import functools
import typing

import numpy as np

from cmenpy.casting import cast
from cmenpy.compile.kernel import _Kernel, _link
from cmenpy.compile.low.annotate import _annotation_specs, _uses_annotations
from cmenpy.compile.low.cast import _autocast
from cmenpy.hints.primitives import CasterType
from cmenpy.hints.spec import _ArraySpec, _ScalarSpec, _Signature

_SPECS = (_ArraySpec, _ScalarSpec, _Signature)


def _split(
    args: tuple[typing.Any, ...],
) -> tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]:
    """Separate leading cast markers from the numba options."""
    if args and all(isinstance(a, _SPECS) for a in args):
        return args, ()

    return (), args


def _resolve(
    specs: tuple[typing.Any, ...],
) -> tuple[typing.Callable[[], tuple[typing.Any, ...]], list[CasterType | None]]:
    """Turn cast markers into lazy numba arguments and per-parameter casters.

    The numba types are built by the returned factory, *not* eagerly, so
    declaring a kernel never requires numba to be installed.
    """
    if not specs:
        return (lambda: ()), []

    if len(specs) == 1 and isinstance(specs[0], _Signature):
        signature = specs[0]
        signature_casters: list[CasterType | None] = [
            functools.partial(cast, dtype=arg.dtype) for arg in signature.args
        ]

        return (lambda: (signature.numba_signature(),)), signature_casters

    parameter_casters: list[CasterType | None] = [
        spec.caster() if spec is not None else None for spec in specs
    ]

    if all(spec is not None and spec.typed for spec in specs):
        types = tuple(spec for spec in specs if spec is not None)

        def make_types() -> tuple[typing.Any, ...]:
            return (tuple(type_.numba_type() for type_ in types),)

        return make_types, parameter_casters

    return (lambda: ()), parameter_casters


def _writeable(caster: CasterType) -> CasterType:
    """Make ``caster`` copy an array that is still read-only after casting."""

    def convert(value: typing.Any) -> typing.Any:
        array = caster(value)

        return array if array.flags.writeable else array.copy()

    return convert


def _python_flavor(
    func: typing.Callable[..., typing.Any],
    casters: typing.Sequence[CasterType | None],
    vectorize_mode: bool,
) -> typing.Callable[[], typing.Any]:
    """Build the factory of the uncompiled (pure-Python) kernel."""

    def make_python() -> typing.Any:
        linked = _link(func, lambda callee: callee._python_for_caller(), compiled=False)

        if vectorize_mode:
            return _autocast(np.vectorize(linked), casters, func)

        return _autocast(linked, casters, func)

    return make_python


def _apply(
    func: typing.Callable[..., typing.Any],
    specs: tuple[typing.Any, ...],
    options: tuple[typing.Any, ...],
    options_map: dict[str, typing.Any],
    compiler: typing.Callable[..., typing.Any],
    *,
    vectorize_mode: bool = False,
    parallel_mode: str | None = None,
    parallel: bool = False,
) -> "_Kernel":
    """Build a deferred kernel, resolving the specs from arguments/annotations."""
    resolved: tuple[typing.Any, ...] = specs

    if not resolved and not options:
        annotated = _annotation_specs(func)

        if vectorize_mode and _uses_annotations(annotated):
            from cmenpy.compile.vectorize.signature import _vectorize_signature

            resolved = _vectorize_signature(func, annotated)
        else:
            resolved = annotated

    numba_args, casters = _resolve(resolved)

    # A fully typed `precompile` kernel is compiled for writable arrays only, so
    # a read-only one (the views of a metric or hook) is passed as a copy.
    # A `_Signature` has no ``typed`` and takes no arrays.
    if parallel_mode == "njit" and all(getattr(s, "typed", False) for s in resolved):
        casters = [
            _writeable(caster) if caster and isinstance(spec, _ArraySpec) else caster
            for spec, caster in zip(resolved, casters)
        ]

    caller = getattr(func, "__name__", "kernel")

    def make(
        resolved_options: dict[str, typing.Any], config: dict[str, typing.Any] | None
    ) -> typing.Any:
        linked = _link(
            func,
            lambda callee: callee._for_caller(caller, config),
            compiled=True,
        )
        compiled = compiler(*numba_args(), *options, **resolved_options)(linked)

        return _autocast(compiled, casters, func)

    return _Kernel(
        func,
        make,
        _python_flavor(func, casters, vectorize_mode),
        options_map,
        parallel,
        parallel_mode,
    )


def _template(
    compiler: typing.Callable[..., typing.Any],
    *,
    vectorize_mode: bool = False,
    parallel_mode: str | None = None,
    parallel: bool = False,
    **defaults: typing.Any,
) -> typing.Callable[..., typing.Any]:
    """Build a decorator for ``compiler`` supporting bare, option and spec calls."""

    def decorator(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        specs, options = _split(args)
        options_map = {**defaults, **kwargs}

        if len(options) == 1 and not kwargs and callable(options[0]):
            return _apply(
                options[0],
                specs,
                (),
                options_map,
                compiler,
                vectorize_mode=vectorize_mode,
                parallel_mode=parallel_mode,
                parallel=parallel,
            )

        def wrap(func: typing.Callable[..., typing.Any]) -> typing.Any:
            return _apply(
                func,
                specs,
                options,
                options_map,
                compiler,
                vectorize_mode=vectorize_mode,
                parallel_mode=parallel_mode,
                parallel=parallel,
            )

        return wrap

    return decorator
