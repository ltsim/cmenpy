"""Argument declaration exceptions and the bound-values holder."""

import typing

import numpy as np

from cmenpy.model.optimizer.variables import convert_scalar, field_default

ANNOTATED_KIND = typing.get_origin(typing.Annotated[int, int])


class ExceptionValueParams(Exception):
    """Raised when an argument value falls outside its declared range."""


class ExceptionTypeParams(Exception):
    """Raised when an argument value does not match its declared type."""


def _validate_range_and_type(
    value: typing.Any, field_type: typing.Any, field_name: str
) -> typing.Any:
    """Check ``value`` against the declared type and range of ``field_name``.

    NumPy scalars are converted to Python ``int`` / ``float`` first, see
    `cmenpy.model.optimizer.variables.convert_scalar`.

    Args:
        value: The value being assigned.
        field_type: The declared type; ``Annotated`` metadata may carry
            ``min``/``max``.
        field_name: The field name, used in error messages.

    Returns:
        The value to store: ``value`` itself, or its Python scalar form.

    Raises:
        ExceptionTypeParams: If the type does not match the declaration.
        ExceptionValueParams: If the value falls outside the declared range.
    """
    if typing.get_origin(field_type) is ANNOTATED_KIND:
        type_args = typing.get_args(field_type)
        base_type, metadata = type_args[0], type_args[1]
    else:
        base_type, metadata = field_type, {}

    actual_origin = typing.get_origin(base_type) or base_type
    value = convert_scalar(value, actual_origin)
    if not isinstance(value, actual_origin):
        raise ExceptionTypeParams(
            f"Invalid type for '{field_name}'. "
            f"Expected {actual_origin.__name__}, got {type(value).__name__}"
        )

    min_val = metadata.get("min")
    max_val = metadata.get("max")

    if min_val is not None and max_val is not None:
        if isinstance(value, np.ndarray):
            if not np.all((value >= min_val) & (value <= max_val)):
                raise ExceptionValueParams(
                    f"Array elements in '{field_name}' out of range [{min_val}, {max_val}]."
                )
            return value

        if isinstance(value, (list, tuple, set)):
            for item in value:
                if not (min_val <= item <= max_val):
                    raise ExceptionValueParams(
                        f"Element {item} in collection '{field_name}' out of range [{min_val}, {max_val}]."
                    )
            return value

        if not (min_val <= value <= max_val):
            raise ExceptionValueParams(
                f"Value {value} for '{field_name}' out of range [{min_val}, {max_val}]."
            )

    return value


class FunctionParamsArguments:
    """Holds the declared ``cm.Argument`` fields and their bound values.

    Args:
        type_dict: Mapping of field name to declared type (``Annotated``
            metadata carries the range/default).

    Raises:
        AttributeError: On loading a name that was never declared, or
            reading an uninitialized declared field.
        ExceptionValueParams: If a value falls outside its declared range.
        ExceptionTypeParams: If a value does not match its declared type.
    """

    def __init__(self, type_dict: dict[str, type[typing.Any]]) -> None:
        """Store the declared field names and types."""
        self._fields = dict(type_dict)
        self._defaults: dict[str, typing.Any] = {}

    def load(self, values_dict: dict[str, typing.Any]) -> None:
        """Bind ``values_dict`` into the declared fields.

        Args:
            values_dict: Mapping of field name to value.

        Raises:
            AttributeError: If a name was never declared.
        """
        for name, value in values_dict.items():
            if name not in self._fields:
                raise AttributeError(
                    f"Cannot initialize '{name}': It was not declared in MyArguments."
                )
            setattr(self, name, value)

    def __setattr__(self, name: str, value: typing.Any) -> None:
        """Validate and store ``value`` for the declared field ``name``."""
        field_type = getattr(self, "_fields", {}).get(name)

        if field_type is not None:
            value = _validate_range_and_type(value, field_type, name)

        super().__setattr__(name, value)

    def __getattr__(self, name: str) -> typing.Any:
        """Read an unbound field's default, or raise for unknown/unset names.

        The default is checked here, on first use, so a bad one never rejects
        a model that binds its own value.
        """
        if name in self.__dict__.get("_fields", {}):
            if name in self._defaults:
                return self._defaults[name]

            field_type = self._fields[name]
            default = field_default(field_type)

            if default is not None:
                try:
                    value = _validate_range_and_type(default, field_type, name)
                except ExceptionValueParams as e:
                    raise ValueError(f"Invalid default in arguments: {e!s}")
                except ExceptionTypeParams as e:
                    raise TypeError(f"Invalid default in arguments: {e!s}")

                self._defaults[name] = value
                return value

            raise AttributeError(
                f"Attribute '{name}' has been declared but not initialized yet."
            )
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )
