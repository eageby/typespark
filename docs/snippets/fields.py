# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Models and columns examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

from pyspark.sql import DataFrame

# isort: split
# --8<-- [start:field-alias]
import typespark as ts


class T(ts.DataFrame):
    n: ts.Integer = ts.field(
        converter=lambda x: x + 1, df_alias="raw_n"
    )


# --8<-- [end:field-alias]


class Person(ts.DataFrame):
    name: ts.String
    age: ts.Int


def construct(df: DataFrame) -> None:
    # --8<-- [start:construct]
    ts.Int(df.raw_count)  # cast an existing column to Integer
    ts.Decimal(3.14)  # DecimalType(10, 0) by default
    ts.Decimal(3.14, 12, 4)  # DecimalType(precision=12, scale=4)
    # --8<-- [end:construct]


# --8<-- [start:specifiers]
class Invoice(ts.DataFrame):
    invoice_id: ts.String = ts.field(nullable=False)
    total: ts.Decimal = ts.decimal(12, 2)  # -> DecimalType(12, 2)
    note: ts.String = ts.field(df_alias="invoice_note")


# --8<-- [end:specifiers]


def errors(raw_df: DataFrame) -> Person | None:
    person = None
    # --8<-- [start:errors]
    try:
        person = Person.from_df(raw_df)
    except ts.MissingColumnError as e:
        print(e.field_name, e.available_columns)
    # --8<-- [end:errors]
    return person
