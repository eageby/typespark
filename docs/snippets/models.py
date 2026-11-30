# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Models examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

from typing import Any

from pyspark.sql import DataFrame, SparkSession

# isort: split
# --8<-- [start:define]
import typespark as ts


class Person(ts.DataFrame):
    name: ts.String
    """Full name"""
    age: ts.Int


# --8<-- [end:define]


def wrap(raw_df: DataFrame) -> Person:
    # --8<-- [start:wrap]
    person = Person.from_df(raw_df)  # wrap: a Person DataFrame

    older = person.filter(person.age > 21)  # still a Person
    names = person.select(person.name)  # a plain ts.DataFrame
    # --8<-- [end:wrap]
    print(names)
    # --8<-- [start:unwrap]
    # unwrap: the plain pyspark DataFrame
    spark_df = older.to_spark()
    # --8<-- [end:unwrap]
    print(spark_df)
    return older


# --8<-- [start:report]
class Report(ts.DataFrame):
    number: ts.Integer
    greeting: ts.String


# --8<-- [end:report]


def build(person: Person) -> Report:
    # --8<-- [start:build]
    report = Report(
        person,
        number=person.age * person.age,  # aliased to "number"
        greeting=ts.String("Hello"),  # aliased to "greeting"
    )
    # --8<-- [end:build]
    return report


def create(spark: SparkSession, pandas_df: Any) -> None:
    # --8<-- [start:create]
    # tuples, positional
    Person.create([("Alice", 30), ("Bob", 25)])
    # dicts / Rows, by column name
    Person.create([{"name": "Alice", "age": 30}], spark)
    Person.create(pandas_df)  # pandas DataFrame
    # --8<-- [end:create]


# --8<-- [start:methods]
from typing import Self


class Validity(ts.DataFrame):
    valid_from: ts.Timestamp
    valid_to: ts.Timestamp

    @property
    def is_current(self) -> ts.Bool:  # (1)!
        return self.valid_to.isNull()

    def current(self) -> Self:  # (2)!
        return self.filter(self.is_current)

    def overlaps(self, other: "Validity") -> ts.Bool:  # (3)!
        return (self.valid_from < other.valid_to) & (
            other.valid_from < self.valid_to
        )


# --8<-- [end:methods]


# --8<-- [start:inheritance]
class Customer(ts.DataFrame):
    customer_id: ts.String
    name: ts.String


class CustomerHistory(Customer, Validity):
    pass


# --8<-- [end:inheritance]


def use_history(history: CustomerHistory) -> CustomerHistory:
    # --8<-- [start:inheritance-use]
    # a column from Customer
    a_names = history.filter(history.name.like("A%"))
    current = a_names.current()  # a method from Validity
    # --8<-- [end:inheritance-use]
    return current


# --8<-- [start:generic]
def dedupe[T: ts.DataFrame](df: T, *keys: ts.Column) -> T:
    return df.dropDuplicates(list(keys))


# --8<-- [end:generic]


def lazy() -> ts.Bool:
    # --8<-- [start:lazy]
    a = CustomerHistory.lazy("a")
    b = CustomerHistory.lazy("b")
    same = (a.customer_id == b.customer_id) & a.overlaps(b)
    # Column<'((a.customer_id = b.customer_id) AND ...)'>
    # --8<-- [end:lazy]
    return same
