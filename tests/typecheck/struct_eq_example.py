# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Struct equality is a typed column, checked with pyright and mypy by tests/test_typecheck.py.

Regression: Struct models got a dataclass-style __eq__ (``-> bool``) from attrs and from
dataclass_transform, shadowing TypedColumn's ``==`` that builds a Spark comparison.
"""

from typing import assert_type

import typespark as ts


class Area(ts.Struct):
    id: ts.String
    value: ts.Int


class Pair(ts.BaseDataFrame):
    a: Area
    b: Area


def compare(df: Pair) -> None:
    assert_type(df.a == df.b, ts.Bool)
    assert_type(df.a != df.b, ts.Bool)
    df.filter(df.a == df.b)
