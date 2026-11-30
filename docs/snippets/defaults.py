# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Schemas and defaults examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:literal]
import attrs
import pyspark.sql.functions as F

import typespark as ts


class T(ts.DataFrame):
    surname: ts.String = ts.field(default="Doe")
    nickname: ts.String = ts.field(default=None)
    tags: ts.Array[ts.String] = ts.field(default=None)


# --8<-- [end:literal]


# --8<-- [start:factory]
class U(ts.DataFrame):
    age: ts.Int
    next_age: ts.Int = ts.field(
        factory=attrs.Factory(
            lambda self: self.age + 1, takes_self=True
        )
    )
    created: ts.Date = ts.field(
        factory=lambda: ts.Date(F.current_date())
    )


# --8<-- [end:factory]


# --8<-- [start:converter]
def to_long(x: ts.Integer) -> ts.Long:
    return ts.Long(x)


class V(ts.DataFrame):
    # 5 is built as an Integer, then converted
    total: ts.Long = ts.field(converter=to_long, default=5)


# --8<-- [end:converter]


class Props(ts.Struct):
    kind: ts.String = ts.field(default="none")


# --8<-- [start:struct-default]
class W(ts.DataFrame):
    props: Props = ts.field(factory=lambda: Props())


# --8<-- [end:struct-default]
