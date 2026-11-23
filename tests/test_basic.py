import datetime
import subprocess
import sys

import pytest
from pyspark.sql import SparkSession

import typespark.functions as tsf
from tests.conftest import Id, Person, Range
from tests.utils import collect_column, collect_values
from typespark import (
    Array,
    DataFrame,
    ExplodeAccessError,
    Int,
    InvalidDefaultColumnError,
    MissingColumnError,
    String,
    Timestamp,
)
from typespark.metadata import field


def test_wrap_dataframe(dataframe):
    wrapped = Person.from_df(dataframe)

    wrapped_values = collect_values(wrapped)

    assert wrapped_values[0]["name"] == "Alice"
    assert wrapped_values[0]["age"] == 30
    assert wrapped_values[1]["name"] == "Bob"
    assert wrapped_values[1]["age"] == 25

    # Ensure no extra columns are present
    assert len(wrapped_values[0]) == 2


def test_select_dataframe(person: Person):
    df = person.select(person.name)

    wrapped_values = collect_values(df)

    assert wrapped_values[0]["name"] == "Alice"
    assert wrapped_values[1]["name"] == "Bob"

    # Ensure no extra columns are present
    assert len(wrapped_values[0]) == 1
    assert list(wrapped_values[0].keys()) == ["name"]


def test_drop_by_typed_column(person: Person):
    result = person.drop(person.age)
    assert result.to_df().columns == ["name"]


def test_drop_by_name(person: Person):
    result = person.drop("age")
    assert result.to_df().columns == ["name"]


def test_drop_multiple_typed_columns(person: Person):
    result = person.drop(person.name, person.age)
    assert result.to_df().columns == []


def test_aliasing(person: Person):
    class A(DataFrame):
        n: String
        age: Int

    a1 = A(person, n=person.name, age=person.age).alias("a1")
    a2 = A(person, n=person.name, age=person.age).alias("a2")

    result = a1.join(a2, a1.n == a2.n).select(a1.n, a2.age)

    result_values = collect_values(result)

    assert result_values[0]["n"] == "Alice"
    assert result_values[0]["age"] == 30
    assert result_values[1]["n"] == "Bob"
    assert result_values[1]["age"] == 25


def test_aliasing_with_column_alias(person: Person):
    class A(DataFrame):
        n: String = field(df_alias="n2")
        age: Int

    a1 = A(person, n=person.name, age=person.age).alias("a1")
    a2 = A(person, n=person.name, age=person.age).alias("a2")

    result = a1.join(a2, a1.n == a2.n).select(a1.n, a2.age)

    result_values = collect_values(result)

    assert result_values[0]["n2"] == "Alice"
    assert result_values[0]["age"] == 30
    assert result_values[1]["n2"] == "Bob"
    assert result_values[1]["age"] == 25


def test_broadcast(id: Id, small_range: Range):
    sm = small_range.broadcast()

    df = id.join(sm, id.value == sm.id)

    result = collect_values(df)

    assert result[0]["value"] == 1
    assert result[1]["value"] == 2
    assert result[0]["id"] == 1
    assert result[1]["id"] == 2


def test_cross_join(person: Person, small_range: Range):
    result = person.crossJoin(small_range)

    assert isinstance(result, DataFrame)
    assert result.to_df().columns == ["name", "age", "id"]
    assert result.count() == person.count() * small_range.count()


def test_cross_join_raw_dataframe(person: Person, small_range: Range):
    result = person.crossJoin(small_range.to_df())

    assert result.to_df().columns == ["name", "age", "id"]
    assert sorted(collect_column(result, "id")) == [0, 0, 1, 1, 2, 2]


def test_leftsemi_filters_rows(id: Id, small_range: Range):
    # id has [1, 2, 3, 3, 4], small_range has [0, 1, 2]
    result = id.leftsemi(small_range, id.value == small_range.id)

    assert isinstance(result, Id)
    assert sorted(collect_column(result, "value")) == [1, 2]


def test_leftsemi_preserves_schema(person: Person):
    result = person.leftsemi(person, person.name == person.name)

    assert isinstance(result, Person)
    assert result.to_df().columns == ["name", "age"]


def test_leftsemi_no_match_returns_empty(id: Id, small_range: Range):
    empty_range = Range.from_df(small_range.to_df().filter("id > 100"))
    result = id.leftsemi(empty_range, id.value == empty_range.id)

    assert isinstance(result, Id)
    assert result.count() == 0


def test_leftanti_filters_rows(id: Id, small_range: Range):
    # id has [1, 2, 3, 3, 4], small_range has [0, 1, 2]
    result = id.leftanti(small_range, id.value == small_range.id)

    assert isinstance(result, Id)
    assert sorted(collect_column(result, "value")) == [3, 3, 4]


def test_leftanti_preserves_schema(person: Person):
    result = person.leftanti(person, person.name == person.name)

    assert isinstance(result, Person)
    assert result.to_df().columns == ["name", "age"]


def test_leftanti_no_match_returns_all(id: Id, small_range: Range):
    empty_range = Range.from_df(small_range.to_df().filter("id > 100"))
    result = id.leftanti(empty_range, id.value == empty_range.id)

    assert isinstance(result, Id)
    assert result.count() == 5


def test_with_watermark(spark: SparkSession):
    class Dates(DataFrame):
        date: Timestamp

    data = [
        (datetime.datetime(2025, 1, 1),),
        (datetime.datetime(2026, 4, 3),),
        (datetime.datetime(2028, 4, 3),),
    ]

    df = Dates.from_df(spark.createDataFrame(data, schema=Dates.generate_schema()))

    values = collect_column(df.withWatermark(df.date, "10 minutes"), "date")

    assert values == [
        datetime.datetime(2025, 1, 1),
        datetime.datetime(2026, 4, 3),
        datetime.datetime(2028, 4, 3),
    ]


def test_with_watermark_alias(spark: SparkSession):
    class Dates(DataFrame):
        date: Timestamp = field(df_alias="dt")

    data = [
        (datetime.datetime(2025, 1, 1),),
        (datetime.datetime(2026, 4, 3),),
        (datetime.datetime(2028, 4, 3),),
    ]

    df = Dates.from_df(spark.createDataFrame(data, schema=Dates.generate_schema()))

    values = collect_column(df.withWatermark(df.date, "10 minutes"), "dt")

    assert values == [
        datetime.datetime(2025, 1, 1),
        datetime.datetime(2026, 4, 3),
        datetime.datetime(2028, 4, 3),
    ]


# ── from_df: column validation and defaults ──────────────────────


def test_disable_select_keeps_extra_columns(dataframe):
    class MinimalPerson(DataFrame):
        name: String

    df = MinimalPerson.from_df(dataframe, disable_select=True)

    assert df.to_df().columns == ["name", "age"]


def test_select_typed_subset(dataframe):
    class MinimalPerson(DataFrame):
        name: String

    df = MinimalPerson.from_df(dataframe)

    assert df.to_df().columns == ["name"]


def test_from_df_missing_col(dataframe):
    class ExtendedPerson(DataFrame):
        name: String
        age: Int
        surname: String

    with pytest.raises(MissingColumnError) as exc_info:
        ExtendedPerson.from_df(dataframe)

    assert exc_info.value.expected_column == "surname"
    assert exc_info.value.available_columns == ["age", "name"]


def test_from_df_missing_col_with_default(dataframe):
    class ExtendedPerson(DataFrame):
        name: String
        age: Int
        surname: String = field(default="Doe")

    df = ExtendedPerson.from_df(dataframe)

    assert df.to_df().columns == ["name", "age", "surname"]
    assert collect_column(df, "surname") == ["Doe", "Doe"]


def test_from_df_default_any_order(dataframe):
    """Default field before non-default field — ordering is free with kw_only."""

    class Reordered(DataFrame):
        name: String
        surname: String = field(default="Doe")
        age: Int

    df = Reordered.from_df(dataframe)

    assert set(df.to_df().columns) == {"name", "surname", "age"}
    assert collect_column(df, "surname") == ["Doe", "Doe"]
    assert collect_column(df, "age") == [30, 25]


def test_from_df_missing_col_with_factory_default(dataframe):
    class ExtendedPerson(DataFrame):
        name: String
        age: Int
        surname: String = field(factory=lambda: String("Doe"))

    df = ExtendedPerson.from_df(dataframe)

    assert df.to_df().columns == ["name", "age", "surname"]
    assert collect_column(df, "surname") == ["Doe", "Doe"]


def test_factory_default_not_used_when_column_exists(dataframe):
    calls = []

    def default_name() -> String:
        calls.append(1)
        return String("Doe")

    class P(DataFrame):
        name: String = field(factory=default_name)
        age: Int

    df = P.from_df(dataframe)

    assert collect_column(df, "name") == ["Alice", "Bob"]
    assert calls == []


def test_default_not_used_when_column_exists(dataframe):
    class P(DataFrame):
        name: String = field(default="Doe")
        age: Int

    df = P.from_df(dataframe)

    assert collect_column(df, "name") == ["Alice", "Bob"]


def test_factory_default_must_return_typed_column(dataframe):
    class ExtendedPerson(DataFrame):
        name: String
        age: Int
        surname: String = field(factory=lambda: "Doe")  # type: ignore  # invalid on purpose

    with pytest.raises(InvalidDefaultColumnError):
        ExtendedPerson.from_df(dataframe)


def test_factory_default_needs_no_spark_session_at_definition():
    """Defining a class with a factory default must not touch Spark."""
    code = (
        "from typespark import DataFrame, String, field\n"
        "class P(DataFrame):\n"
        "    surname: String = field(factory=lambda: String('Doe'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_drop_duplicates_no_subset(spark: SparkSession):
    data = [("Alice", 30), ("Alice", 30), ("Bob", 25)]
    df = Person.from_df(spark.createDataFrame(data, ["name", "age"]))
    result = df.drop_duplicates()
    assert len(collect_values(result)) == 2


def test_drop_duplicates_with_subset(spark: SparkSession):
    data = [("Alice", 30), ("Alice", 25), ("Bob", 25)]
    df = Person.from_df(spark.createDataFrame(data, ["name", "age"]))
    result = df.drop_duplicates(subset=[df.name])
    assert len(collect_values(result)) == 2
    assert isinstance(result, Person)


def test_with_column_accepts_typed_column(spark: SparkSession):
    df = Person.from_df(spark.createDataFrame([("Alice", 30)], ["name", "age"]))
    result = df.withColumn("age_next", df.age + 1)
    assert collect_column(result, "age_next") == [31]


def test_with_column_accepts_spark_column(spark: SparkSession):
    df = Person.from_df(spark.createDataFrame([("Alice", 30)], ["name", "age"]))
    result = df.withColumn("age_next", df.age.to_spark() + 1)
    assert collect_column(result, "age_next") == [31]


class _Tags(DataFrame):
    id: Int
    tags: Array[String]


@pytest.fixture
def tags(spark: SparkSession) -> _Tags:
    return _Tags.create([(1, ["a", "b"])], spark)


@pytest.mark.parametrize(
    "column",
    [lambda t: t.tags.explode(), lambda t: t.tags.explode(lambda x: x)],
    ids=["explode()", "explode(access)"],
)
def test_with_column_rejects_explode_access(tags: _Tags, column):
    """explode() builds model columns; withColumn adds columns outside the model."""
    with pytest.raises(ExplodeAccessError, match=r"tsf\.explode"):
        tags.withColumn("tag", column(tags))


def test_with_column_takes_tsf_explode(tags: _Tags):
    result = tags.withColumn("tag", tsf.explode(tags.tags))
    assert collect_column(result, "tag") == ["a", "b"]


def test_drop_duplicates_subset_from_filtered_copy(spark: SparkSession):
    """A column of an earlier instance of the same frame still resolves."""
    data = [("Alice", 30), ("Alice", 25), ("Bob", 25)]
    df = Person.from_df(spark.createDataFrame(data, ["name", "age"]))
    adults = df.filter(df.age > 18)
    result = adults.dropDuplicates(subset=[df.name])
    assert len(collect_values(result)) == 2


def test_drop_duplicates_subset_uses_field_alias(spark: SparkSession):
    class Aliased(DataFrame):
        name: String = field(df_alias="full_name")

    df = Aliased.from_df(spark.createDataFrame([("Alice",), ("Alice",)], ["full_name"]))
    assert len(collect_values(df.drop_duplicates(subset=[df.name]))) == 1


def test_drop_duplicates_subset_computed_column_raises(spark: SparkSession):
    df = Person.from_df(spark.createDataFrame([("Alice", 30)], ["name", "age"]))
    with pytest.raises(ValueError, match="not a column of Person"):
        df.dropDuplicates(subset=[df.age + 1])


def test_drop_duplicates_subset_on_untyped_frame_raises(spark: SparkSession):
    df = Person.from_df(spark.createDataFrame([("Alice", 30)], ["name", "age"]))
    untyped = df.select(df.name, df.age)
    with pytest.raises(ValueError, match="from_df"):
        untyped.dropDuplicates(subset=[df.name])


def test_with_watermark_computed_column_raises(spark: SparkSession):
    class Dates(DataFrame):
        date: Timestamp

    df = Dates.from_df(
        spark.createDataFrame(
            [(datetime.datetime(2025, 1, 1),)], schema=Dates.generate_schema()
        )
    )
    with pytest.raises(ValueError, match="not a column of Dates"):
        df.withWatermark(Timestamp(tsf.current_timestamp()), "10 minutes")
