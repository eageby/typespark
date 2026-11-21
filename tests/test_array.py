import warnings

import pytest
from pyspark.sql import Row, types
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DecimalType, StringType

import typespark as ts
import typespark.functions as tsf
from tests.utils import collect_column, collect_values
from typespark import ExplodeAccessError, Integer, String
from typespark.columns.array import TypedArrayType
from typespark.columns.struct import Struct
from typespark.dataframe import BaseDataFrame
from typespark.metadata import field


def test_array(array_dataframe):
    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Integer]

    df = DataClass.from_df(array_dataframe)

    array_values = collect_values(df.select(df.elements))

    assert len(array_values) == 2
    assert array_values[0]["elements"] == [1, 2]
    assert array_values[1]["elements"] == [3, 4]


def test_array_explode(array_dataframe):
    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Integer]

    df = DataClass.from_df(array_dataframe)

    result = df.select(df.elements.explode().alias("elements"))
    result_values = collect_values(result)

    assert len(result_values) == 4
    assert result_values[0]["elements"] == 1
    assert result_values[1]["elements"] == 2
    assert result_values[2]["elements"] == 3
    assert result_values[3]["elements"] == 4


def test_array_struct(array_struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: Integer

    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Nested]

    df = DataClass.from_df(array_struct_dataframe)

    ages = df.elements.explode(lambda x: x.age)

    struct_values = collect_values(df.select(ages.alias("age")))

    assert struct_values[0]["age"] == 30
    assert struct_values[1]["age"] == 25


def test_array_struct_multiple(array_struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: Integer

    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Nested]

    df = DataClass.from_df(array_struct_dataframe)

    struct_values = collect_values(
        df.select(
            df.elements.explode(lambda x: x.age).alias("age"),
            df.elements.explode(lambda x: x.name_).alias("name"),
        )
    )

    assert struct_values[0]["age"] == 30
    assert struct_values[0]["name"] == "Alice"
    assert struct_values[1]["age"] == 25
    assert struct_values[1]["name"] == "Bob"


def test_array_struct_to_new(array_struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: Integer

    class New(BaseDataFrame):
        n: String = field(df_alias="name")
        age: Integer

    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Nested]

    df = DataClass.from_df(array_struct_dataframe)

    result = New(
        df,
        n=df.elements.explode(lambda x: x.name_),
        age=df.elements.explode(lambda x: x.age),
    )
    result_values = collect_values(result)

    assert result_values[0]["name"] == "Alice"
    assert result_values[0]["age"] == 30
    assert result_values[1]["name"] == "Bob"
    assert result_values[1]["age"] == 25


def test_array_struct_to_new_with_cast(array_struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: Integer

    class New(BaseDataFrame):
        n: String = field(df_alias="name")
        age: String

    class DataClass(BaseDataFrame):
        elements: TypedArrayType[Nested]

    df = DataClass.from_df(array_struct_dataframe)

    result = New(
        df,
        n=df.elements.explode(lambda x: x.name_),
        age=df.elements.explode(lambda x: x.age.cast(StringType())),
    )

    result_values = collect_values(result)

    assert result_values[0]["name"] == "Alice"
    assert result_values[0]["age"] == "30"  # After casting
    assert result_values[1]["name"] == "Bob"
    assert result_values[1]["age"] == "25"  # After casting


@pytest.fixture(scope="function")
def id_array_struct_dataframe(spark):
    """A scalar column alongside an array of structs, for mixed selects."""
    schema = types.StructType(
        [
            types.StructField("id", types.IntegerType()),
            types.StructField(
                "elements",
                types.ArrayType(
                    types.StructType(
                        [
                            types.StructField("name", types.StringType()),
                            types.StructField("age", types.IntegerType()),
                        ]
                    )
                ),
            ),
        ]
    )

    data = [
        Row(
            id=1,
            elements=[
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25},
            ],
        )
    ]

    yield spark.createDataFrame(data, schema=schema)


class _Nested(Struct):
    # `name` would shadow Column.name(); keep the Spark column via df_alias.
    name_: String = field(df_alias="name")
    age: Integer


class _IdArray(BaseDataFrame):
    id: Integer
    elements: TypedArrayType[_Nested]


def test_explode_with_plain_column(id_array_struct_dataframe):
    """Exploded column selected alongside an ordinary typed column."""
    df = _IdArray.from_df(id_array_struct_dataframe)

    values = collect_values(
        df.select(df.elements.explode(lambda x: x.age).alias("age"), df.id)
    )

    assert [v["age"] for v in values] == [30, 25]
    assert [v["id"] for v in values] == [1, 1]


def test_explode_with_calculated_column(id_array_struct_dataframe):
    """Exploded column alongside an aliased calculated column."""
    df = _IdArray.from_df(id_array_struct_dataframe)

    values = collect_values(
        df.select(
            df.elements.explode(lambda x: x.age).alias("age"),
            (df.id + 1).alias("id_plus"),
        )
    )

    assert [v["age"] for v in values] == [30, 25]
    assert [v["id_plus"] for v in values] == [2, 2]


def test_explode_calculation_in_access(id_array_struct_dataframe):
    """Arithmetic and comparisons on the element go inside access."""
    df = _IdArray.from_df(id_array_struct_dataframe)

    values = collect_values(
        df.select(
            df.elements.explode(lambda x: x.age + 1).alias("age_plus"),
            df.elements.explode(lambda x: x.age > 26).alias("is_older"),
        )
    )

    assert [v["age_plus"] for v in values] == [31, 26]
    assert [v["is_older"] for v in values] == [True, False]


def test_explode_function_in_access(id_array_struct_dataframe):
    """typespark functions work on the element inside access."""
    df = _IdArray.from_df(id_array_struct_dataframe)

    values = collect_values(
        df.select(df.elements.explode(lambda x: tsf.upper(x.name)).alias("name"))
    )

    assert [v["name"] for v in values] == ["ALICE", "BOB"]


def test_explode_whole_element_in_select(id_array_struct_dataframe):
    """Without access the result is the element itself; select needs an alias."""
    df = _IdArray.from_df(id_array_struct_dataframe)

    values = collect_values(df.select(df.elements.explode().alias("elements"), df.id))

    assert [v["elements"] for v in values] == [
        Row(name="Alice", age=30),
        Row(name="Bob", age=25),
    ]
    assert [v["id"] for v in values] == [1, 1]


def test_explode_whole_struct_into_constructor(id_array_struct_dataframe):
    class Out(BaseDataFrame):
        id: Integer
        person: _Nested

    df = _IdArray.from_df(id_array_struct_dataframe)
    result = Out(df, id=df.id, person=df.elements.explode())

    assert [v["person"] for v in collect_values(result)] == [
        Row(name="Alice", age=30),
        Row(name="Bob", age=25),
    ]


def test_explode_mixed_accesses_share_one_explode(id_array_struct_dataframe):
    """Several explode() calls on one array produce one row per element."""

    class Out(BaseDataFrame):
        id: Integer
        name: String
        age: Integer
        person: _Nested

    df = _IdArray.from_df(id_array_struct_dataframe)
    result = Out(
        df,
        id=df.id,
        name=df.elements.explode(lambda x: x.name),
        age=df.elements.explode(lambda x: x.age),
        person=df.elements.explode(),
    )

    values = collect_values(result)
    assert [(v["id"], v["name"], v["age"]) for v in values] == [
        (1, "Alice", 30),
        (1, "Bob", 25),
    ]


def test_explode_computed_array(id_array_struct_dataframe):
    """A computed (unnamed) array explodes without naming it first."""

    class Out(BaseDataFrame):
        id: Integer
        n: Integer

    df = _IdArray.from_df(id_array_struct_dataframe)
    numbers = tsf.array(df.id, df.id + 1)
    result = Out(df, id=df.id, n=numbers.explode())

    assert [v["n"] for v in collect_values(result)] == [1, 2]


def test_explode_access_outside_lambda_raises(id_array_struct_dataframe):
    df = _IdArray.from_df(id_array_struct_dataframe)

    with pytest.raises(ExplodeAccessError, match="explode\\(lambda x: x.id\\)"):
        df.select(df.elements.explode().age)


def test_explode_two_arrays_raises(spark):
    class Two(BaseDataFrame):
        a: TypedArrayType[Integer]
        b: TypedArrayType[Integer]

    df = Two.from_df(spark.createDataFrame([([1], [2])], "a array<int>, b array<int>"))

    with pytest.raises(ExplodeAccessError, match="Only one array"):
        df.select(df.a.explode(), df.b.explode())


def test_bare_typed_array_type_no_error(spark):
    """Regression: bare TypedArrayType(col) must not raise AttributeError."""
    col = F.array(F.lit(1), F.lit(2))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        instance = TypedArrayType(col)
    assert instance is not None
    assert any(issubclass(warning.category, UserWarning) for warning in w), (
        "Expected a UserWarning when constructing bare TypedArrayType"
    )


@pytest.fixture
def decimal_strings(spark):
    return spark.createDataFrame(
        [(["1.2345", "2.5"], [["1.2345"], ["2.5"]])],
        "flat array<string>, nested array<array<string>>",
    )


class _Raw(BaseDataFrame):
    flat: ts.Array[ts.String]
    nested: ts.Array[ts.Array[ts.String]]


class _Amounts(BaseDataFrame):
    amounts: ts.Array[ts.Decimal] = ts.decimal(18, 4)


def test_array_decimal_default_precision(decimal_strings):
    raw = _Raw.from_df(decimal_strings)
    result = _Amounts(raw, amounts=ts.Array[ts.Decimal](raw.flat))

    assert result.to_df().schema["amounts"].dataType == ArrayType(DecimalType(10, 0))


def test_array_decimal_precision_scale_matches_target_schema(decimal_strings):
    raw = _Raw.from_df(decimal_strings)
    result = _Amounts(
        raw, amounts=ts.Array[ts.Decimal](raw.flat, precision=18, scale=4)
    )

    assert result.to_df().schema == _Amounts.generate_schema()
    assert [str(v) for v in collect_column(result, "amounts")[0]] == [
        "1.2345",
        "2.5000",
    ]


def test_nested_array_decimal_precision_scale(decimal_strings):
    class Nested(BaseDataFrame):
        nested: ts.Array[ts.Array[ts.Decimal]] = ts.decimal(18, 4)

    raw = _Raw.from_df(decimal_strings)
    result = Nested(
        raw, nested=ts.Array[ts.Array[ts.Decimal]](raw.nested, precision=18, scale=4)
    )

    assert result.to_df().schema == Nested.generate_schema()


def test_array_precision_on_non_decimal_raises():
    with pytest.raises(TypeError):
        ts.Array[ts.String](F.col("flat"), precision=18, scale=4)  # type: ignore


def test_array_decimal_explode_and_get_item(decimal_strings):
    class Amount(BaseDataFrame):
        amount: ts.Decimal = ts.decimal(18, 4)

    raw = _Raw.from_df(decimal_strings)
    amounts = ts.Array[ts.Decimal](raw.flat, precision=18, scale=4)

    first = amounts.getItem(0)
    assert isinstance(first, ts.Decimal)
    assert [str(v) for v in collect_column(Amount(raw, amount=first), "amount")] == [
        "1.2345"
    ]

    exploded = raw.select(amounts.explode().alias("flat"))
    assert exploded.to_df().schema["flat"].dataType == DecimalType(18, 4)
    assert [str(v) for v in collect_column(exploded, "flat")] == ["1.2345", "2.5000"]


def test_cast_to_array_decimal_keeps_element_type(decimal_strings):
    raw = _Raw.from_df(decimal_strings)
    amounts = raw.flat.cast(ArrayType(DecimalType(18, 4)))

    assert isinstance(amounts, TypedArrayType)
    assert isinstance(amounts.getItem(0), ts.Decimal)
    exploded = raw.select(amounts.explode().alias("flat"))
    assert [str(v) for v in collect_column(exploded, "flat")] == ["1.2345", "2.5000"]
