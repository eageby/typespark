from typing import ClassVar, Self, dataclass_transform

import attr
import attrs
from pyspark.sql import Column
from pyspark.sql.functions import from_json, lit, struct
from pyspark.sql.types import StringType, StructType

from typespark._base import _Base
from typespark._exceptions import UnnamedColumnError
from typespark.columns import TypedColumn
from typespark.columns.utils import is_typed_column_type
from typespark.metadata import decimal, field, foreign_key, primary_key
from typespark.utils import get_field_name, unwrap_origin


@dataclass_transform(
    field_specifiers=(attrs.field, attr.ib, decimal, foreign_key, primary_key, field),
    frozen_default=True,
    eq_default=False,
)
class Struct(TypedColumn[StructType], _Base, eq=False):
    # Keep TypedColumn's ==, which compares the whole struct in Spark. attrs'
    # field-wise __eq__ compared only the last field. eq=False tells type checkers
    # (Struct is dataclass-like through _Base); _attrs_eq carries it to subclasses.
    _attrs_eq: ClassVar[bool] = False

    @classmethod
    def wrap(cls, c: Column) -> "Self":
        self = cls._build(c)
        object.__setattr__(self, "_col", c)  # Circumventing frozen
        object.__setattr__(self, "_name", None)  # Circumventing frozen
        return self

    @classmethod
    def _set_column(cls, col: Column, name: str):
        new = cls._build(col)
        object.__setattr__(new, "_col", col)  # Circumventing frozen
        object.__setattr__(new, "_name", name)  # Circumventing frozen
        return new

    def __attrs_post_init__(self):
        metadata = attrs.fields_dict(self.__class__)
        object.__setattr__(
            self,
            "_col",
            struct(
                *[
                    self.__getattribute__(k)._col.alias(k)
                    if issubclass(unwrap_origin(metadata[k].type or object), Struct)
                    else v._col.alias(get_field_name(metadata[k]))
                    for k, v in self.fields().items()
                ]
            ),
        )

    def fields(self) -> dict[str, TypedColumn]:
        return attrs.asdict(self, filter=lambda f, _: is_typed_column_type(f.type))

    @classmethod
    def null(cls) -> Self:
        return cls.wrap(lit(None).cast(cls.generate_schema()))

    @classmethod
    def from_json(
        cls, json: TypedColumn[StringType], options: dict[str, str] | None = None
    ) -> Self:
        if json._name is None:
            raise UnnamedColumnError(column_type=json.__class__, operation="from_json")
        return cls._set_column(
            from_json(json.to_spark(), cls.generate_schema(), options), json._name
        )
