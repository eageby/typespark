# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Nested data examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:struct]
import typespark as ts


class Address(ts.Struct):
    city: ts.String
    zip_: ts.String = ts.field(df_alias="zip")


class Customer(ts.DataFrame):
    name: ts.String
    address: Address


# --8<-- [end:struct]


# --8<-- [start:array]
class Area(ts.Struct):
    id: ts.String
    value: ts.Double


class Building(ts.DataFrame):
    building_id: ts.String
    areas: ts.Array[Area]
    tags: ts.Array[ts.String]


# --8<-- [end:array]
