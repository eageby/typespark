# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Columns examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

import pyspark.sql.functions as F

import typespark as ts


class Person(ts.DataFrame):
    name: ts.String
    age: ts.Int


def operations(person: Person) -> None:
    # --8<-- [start:operations]
    age = person.age  # Int
    next_age = person.age + 1  # Int
    adult = person.age >= 18  # Bool
    starts_with_a = person.name.like("A%")  # Bool
    # --8<-- [end:operations]
    print(age, next_age, adult, starts_with_a)


def wrap() -> None:
    # --8<-- [start:wrap]
    # wrap, keep Spark's type
    upper = ts.String.wrap(F.upper(F.col("name")))
    as_text = ts.String(F.col("age"))  # wrap and cast to string
    # unwrap: the plain pyspark Column
    spark_col = upper.to_spark()
    # --8<-- [end:wrap]
    print(as_text, spark_col)


# --8<-- [start:custom]
import typespark.functions as tsf


class Email(ts.String):
    def domain(self) -> ts.String:
        return tsf.substring_index(self, "@", -1)


class Contact(ts.DataFrame):
    name: ts.String
    email: Email


# --8<-- [end:custom]


def use_custom(contacts: Contact) -> None:
    # --8<-- [start:custom-use]
    contacts.filter(contacts.email.domain() == "example.com")
    # --8<-- [end:custom-use]
