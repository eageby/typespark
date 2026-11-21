"""Tests for class-based column types: explicit subclasses, Array[T] caching, and casting."""

import pyspark.sql.functions as F
import pytest
from pyspark.sql.types import IntegerType, LongType, StringType

import typespark as ts
from typespark import UnnamedColumnError
from typespark.columns.array import TypedArrayType
from typespark.columns.columns import TypedColumn
from typespark.columns.primitives import Integer, String

# ── Primitive subclassing ─────────────────────────────────────────────────────


def test_primitive_has_data_type():
    assert String._data_type is StringType
    assert Integer._data_type is IntegerType


def test_primitive_is_subclass_of_typed_column():
    assert issubclass(String, TypedColumn)
    assert issubclass(Integer, TypedColumn)


def test_explicit_subclass_inherits_data_type():
    class MyString(String):
        pass

    assert MyString._data_type is StringType
    assert issubclass(MyString, String)
    assert issubclass(MyString, TypedColumn)


def test_explicit_subclass_with_override():
    class MyInteger(Integer):
        _data_type = IntegerType  # explicit, same value

    assert MyInteger._data_type is IntegerType
    assert issubclass(MyInteger, Integer)


# ── Array[T] class caching ────────────────────────────────────────────────────


def test_array_of_is_deprecated_alias_of_array():
    with pytest.warns(DeprecationWarning, match=r"use ts\.Array\[T\]"):
        cls = ts.ArrayOf(String)
    assert cls is ts.Array[String]


def test_array_of_sets_elem_type():
    assert ts.Array[String]._elem_type is String


def test_array_of_is_cached():
    assert ts.Array[String] is ts.Array[String]
    assert ts.Array[Integer] is ts.Array[Integer]


def test_array_class_getitem_delegates_to_array_of():
    assert ts.Array[String] is ts.Array[String]
    assert ts.Array[Integer] is ts.Array[Integer]


def test_array_of_different_types_are_distinct():
    assert ts.Array[String] is not ts.Array[Integer]


def test_array_of_is_subclass_of_typed_array_type():
    assert issubclass(ts.Array[String], TypedArrayType)
    assert issubclass(ts.Array[String], TypedColumn)


# ── __init__ casting and wrap ─────────────────────────────────────────────────


def test_init_casts_to_declared_type(spark):
    raw = spark.range(1)  # id: LongType
    col = String(raw["id"])
    df = raw.select(col.to_spark().alias("v"))
    assert df.schema["v"].dataType == StringType()


def test_wrap_preserves_original_type(spark):
    raw = spark.range(1)  # id: LongType
    col = String.wrap(raw["id"])
    df = raw.select(col.to_spark().alias("v"))
    assert df.schema["v"].dataType == LongType()


def test_base_typed_column_init_does_not_cast(spark):
    # TypedColumn base has no _data_type, so no cast should happen
    raw = spark.range(1)  # id: LongType
    col = TypedColumn(raw["id"])
    df = raw.select(col.to_spark().alias("v"))
    assert df.schema["v"].dataType == LongType()


# ── Unnamed column guards ─────────────────────────────────────────────────────


def test_column_repr_shows_expression(spark):
    assert repr(String.wrap(F.col("x"))) == "String<'x'>"


def test_cast_returns_target_class(spark):
    casted = String.wrap(F.col("x")).cast(IntegerType())
    assert isinstance(casted, Integer)


def test_alias_keeps_column_class(spark):
    aliased = String.wrap(F.col("x")).alias("y")
    assert type(aliased) is String
    assert str(aliased.to_spark()) == "Column<'x AS y'>"


def test_unnamed_columns_hash_by_identity(spark):
    a, b = String.wrap(F.col("x")), String.wrap(F.col("y"))
    assert len({a, b}) == 2
    assert a in {a}


def test_explode_unnamed_needs_no_name():
    col = ArrayOf(String)(F.col("tags"))
    assert col.explode()._generator is not None


# ── Cooperative __init_subclass__ ─────────────────────────────────────────────


def test_dataframe_subclass_runs_mixin_init_subclass():
    from typespark.dataframe import BaseDataFrame

    class Hooked:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            cls.hooked = True

    class Frame(BaseDataFrame, Hooked):
        a: String

    assert Frame.hooked is True  # type: ignore[attr-defined]
