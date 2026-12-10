"""Field declaration markers, re-exported from `cmenpy.fields` (kept for compatibility)."""

from cmenpy.fields import (
    ANNOTATED_KIND,
    Argument,
    Constant,
    Record,
    Variable,
    _check_constant_type,
    _ConstantValue,
    _field_metadata,
    bind_fields,
    convert_scalar,
    field_default,
    install_constants,
    is_constant,
    is_record,
)

__all__ = [
    "ANNOTATED_KIND",
    "Argument",
    "Constant",
    "Record",
    "Variable",
    "_ConstantValue",
    "_check_constant_type",
    "_field_metadata",
    "bind_fields",
    "convert_scalar",
    "field_default",
    "install_constants",
    "is_constant",
    "is_record",
]
