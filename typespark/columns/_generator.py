"""Generator (explode) support for typed array columns.

A generator such as ``explode`` produces a column that can't be referenced in
the ``select`` that creates it. ``TypedArrayType.explode()`` therefore returns
an ordinary typed column pointing at a unique internal alias, with the
``Explode`` that produces it attached as ``_generator``. ``BaseDataFrame._resolve``
materializes attached generators in a first ``select`` and evaluates the final
columns in a second one.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

from pyspark.sql import Column
from pyspark.sql.functions import explode

if TYPE_CHECKING:
    from typespark.columns.columns import TypedColumn

ALIAS_PREFIX = "__ts_explode_"

_ids = itertools.count()


class Explode:
    """One ``explode`` of a source array column, under a unique internal alias."""

    def __init__(self, source: TypedColumn[Any]) -> None:
        self.source = source
        self.alias = f"{ALIAS_PREFIX}{next(_ids)}"

    def column_operation(self) -> Column:
        return explode(self.source.to_spark()).alias(self.alias)

    def __repr__(self) -> str:
        return f"Explode<{self.alias}>"


def explode_of(source: TypedColumn[Any]) -> Explode:
    """The ``Explode`` of ``source``, shared by every ``explode()`` call on it."""
    existing = source.__dict__.get("_explode")
    if existing is None:
        existing = Explode(source)
        object.__setattr__(source, "_explode", existing)  # Circumventing frozen
    return existing


def attach[C: "TypedColumn[Any]"](column: C, generator: Explode | None) -> C:
    """Mark ``column`` as depending on ``generator``."""
    object.__setattr__(column, "_generator", generator)  # Circumventing frozen
    return column
