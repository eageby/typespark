import datetime
import json

import pytest
from pyspark.sql import Row, SparkSession
from pyspark.sql import functions as F

import typespark as ts
import typespark.functions as tsf
from tests.conftest import Person
from tests.utils import collect_values
from typespark import Int, Integer, MissingColumnError, String
from typespark.columns.struct import Struct
from typespark.dataframe import DataFrame
from typespark.metadata import field


def test_struct_access(struct_dataframe):
    class Nested(Struct):
        age: String
        name_: String = field(df_alias="name")

    class DataClass(DataFrame):
        struct: Nested

    df = DataClass.from_df(struct_dataframe)

    struct_values = [i["struct"] for i in collect_values(df)]

    assert struct_values[0]["name"] == "Alice"
    assert struct_values[0]["age"] == "30"
    assert struct_values[1]["name"] == "Bob"
    assert struct_values[1]["age"] == "25"


def test_struct_access_with_alias(struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: String

    class DataClass(DataFrame):
        struct: Nested

    df = DataClass.from_df(struct_dataframe).alias("a")

    struct_values = [i["struct"] for i in collect_values(df)]

    assert struct_values[0]["name"] == "Alice"
    assert struct_values[0]["age"] == "30"
    assert struct_values[1]["name"] == "Bob"
    assert struct_values[1]["age"] == "25"


def test_struct_select(struct_dataframe):
    class Nested(Struct):
        name_: String = field(df_alias="name")
        age: String

    class DataClass(DataFrame):
        struct: Nested

    df = DataClass.from_df(struct_dataframe).alias("a")

    struct_values = [i["struct"] for i in collect_values(df)]

    assert struct_values[0]["age"] == "30"
    assert struct_values[0]["name"] == "Alice"
    assert struct_values[1]["age"] == "25"
    assert struct_values[1]["name"] == "Bob"


def test_init_struct_in_struct(person: Person):
    class Nested(Struct):
        n: String
        age: Integer

    class Main(Struct):
        info: Nested

    class Data(DataFrame):
        person: Main

    result = Data(
        person, person=Main(info=Nested(n=person.name, age=person.age))
    ).alias("r")

    result_values = collect_values(result)

    assert result_values[0]["person"]["info"]["n"] == "Alice"
    assert result_values[0]["person"]["info"]["age"] == 30
    assert result_values[1]["person"]["info"]["n"] == "Bob"
    assert result_values[1]["person"]["info"]["age"] == 25


def test_struct_init(person: Person):
    class PersonStruct(Struct):
        name_: String = field(df_alias="name")
        age: Integer

    class Container(DataFrame):
        person: PersonStruct

    result = Container(
        person, person=PersonStruct(name_=person.name, age=person.age)
    ).alias("r")

    result_values = collect_values(result)

    assert result_values[0]["person"]["name"] == "Alice"
    assert result_values[0]["person"]["age"] == 30
    assert result_values[1]["person"]["name"] == "Bob"
    assert result_values[1]["person"]["age"] == 25


def test_struct_init_alias(person: Person):
    class PersonStruct(Struct):
        n: String = field(df_alias="name")
        a: Integer

    class Container(DataFrame):
        person: PersonStruct

    result = Container(person, person=PersonStruct(n=person.name, a=person.age)).alias(
        "r"
    )

    result_values = collect_values(result)

    assert result_values[0]["person"]["name"] == "Alice"
    assert result_values[0]["person"]["a"] == 30
    assert result_values[1]["person"]["name"] == "Bob"
    assert result_values[1]["person"]["a"] == 25


def test_missing_struct_subfield_raises(spark: SparkSession):
    from pyspark.sql import Row
    from pyspark.sql.types import StringType
    from pyspark.sql.types import StructField as SF
    from pyspark.sql.types import StructType as ST

    schema = ST(
        [SF("address", ST([SF("street", StringType()), SF("zip", StringType())]))]
    )
    data = [Row(address=Row(street="Main St", zip="12345"))]
    df = spark.createDataFrame(data, schema=schema)

    class Address(Struct):
        street: String
        zip: String
        city: String  # not present in the DataFrame

    class DataClass(DataFrame):
        address: Address

    with pytest.raises(MissingColumnError) as exc_info:
        DataClass.from_df(df)

    err = exc_info.value
    assert err.parent_field == "address"
    assert err.expected_column == "city"
    assert err.model is Address
    assert "city" in str(err)
    assert "address" in str(err)


def test_array_of_struct_from_json(spark: SparkSession):
    class Raw(DataFrame):
        data: String

    class Item(Struct):
        id: Int
        name_: String = field(df_alias="name")

    class Normalized(DataFrame):
        first_id: Int
        first_name: String

    rows = [
        {"data": json.dumps([{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}])}
    ]
    df = Raw.from_df(spark.createDataFrame(rows))

    import typespark as ts

    parsed = ts.Array[Item].from_json(df.data)
    first = parsed.getItem(0)

    result = Normalized(df, first_id=first.id, first_name=first.name_)
    values = collect_values(result)

    assert values[0]["first_id"] == 1
    assert values[0]["first_name"] == "Alice"


def test_struct_null(spark: SparkSession):
    class Address(Struct):
        street: String
        city: String

    class Container(DataFrame):
        address: Address

    raw_df = spark.createDataFrame([Row(x=1)])
    result_df = raw_df.select(Address.null().to_spark().alias("address"))
    container = Container.from_df(result_df)

    assert isinstance(container.address, Address)
    values = collect_values(container)
    assert values[0]["address"] is None


def test_struct_wrap(spark: SparkSession):
    class Address(Struct):
        street: String
        city: String

    class Container(DataFrame):
        address: Address

    raw_df = spark.createDataFrame([Row(street="Main St", city="Springfield")])
    result_df = raw_df.select(F.struct(F.col("street"), F.col("city")).alias("address"))
    container = Container.from_df(result_df)

    assert isinstance(container.address, Address)
    assert isinstance(container.address.street, String)
    assert isinstance(container.address.city, String)

    values = collect_values(container)
    assert values[0]["address"]["street"] == "Main St"
    assert values[0]["address"]["city"] == "Springfield"


def test_struct_wrap_sets_sub_columns(spark: SparkSession):
    class Address(Struct):
        street: String
        city: String

    col = F.struct(F.col("street"), F.col("city"))
    wrapped = Address.wrap(col)

    assert isinstance(wrapped, Address)
    assert isinstance(wrapped.street, String)
    assert isinstance(wrapped.city, String)


def test_struct_null_uses_wrap(spark: SparkSession):
    class Tag(Struct):
        key: String
        value: String

    null_col = Tag.null()

    assert isinstance(null_col, Tag)
    assert isinstance(null_col.key, String)


def test_struct_from_json(spark: SparkSession):
    class Raw(DataFrame):
        data: String

    class Data(Struct):
        id: Int
        name_: String = field(df_alias="name")

    class Normalized(DataFrame):
        id: Int
        n: String

    data = [{"data": json.dumps({"id": 1, "name": 2})}]

    df = Raw.from_df(spark.createDataFrame(data))

    parsed = Data.from_json(df.data)
    tf = Normalized(df, id=parsed.id, n=parsed.name_)

    result_values = collect_values(tf)
    assert result_values[0]["id"] == 1
    assert result_values[0]["n"] == "2"


def test_missing_struct_subfield_error_points_at_struct_field(spark: SparkSession):
    """Subfield defaults don't apply on read; the hint must not suggest one."""

    class Address(Struct):
        city: String
        country: String = field(factory=lambda: String("SE"))

    class Customer(DataFrame):
        name: String
        address: Address

    raw = spark.createDataFrame(
        [("Ada", ("Lund",))], "name string, address struct<city:string>"
    )
    with pytest.raises(MissingColumnError) as exc:
        Customer.from_df(raw)

    msg = str(exc.value)
    assert "set a default for 'country'" not in msg
    assert "default on the struct field 'address'" in msg


def test_from_json_on_unnamed_column(spark: SparkSession):
    """from_json no longer needs a named source column."""

    class Point(Struct):
        x: Int
        y: Int

    df = spark.createDataFrame([('{"x": 1, "y": 2}',)], ["raw"])
    parsed = Point.from_json(String.wrap(F.trim(F.col("raw"))))
    values = df.select(parsed.x.to_spark().alias("x")).collect()
    assert values[0]["x"] == 1


def test_struct_aggregate_can_be_assigned_to_field(spark: SparkSession):
    """Regression: aliasing a struct aggregate raised FrozenInstanceError."""

    class Rank(Struct):
        valid: ts.Bool
        last_modified: ts.Timestamp

    class Src(ts.DataFrame):
        key: String
        name: String
        modified: ts.Timestamp

    class Latest(ts.DataFrame):
        key: String
        rank: Rank

    src = Src.create(
        [
            ("a", "x", datetime.datetime(2025, 1, 1)),
            ("a", None, datetime.datetime(2025, 2, 1)),
        ]
    )
    rank = Rank(valid=src.name.isNotNull(), last_modified=src.modified)
    out = Latest(src, key=src.key.group(), rank=tsf.max(rank))

    assert collect_values(out)[0]["rank"] == Row(
        valid=True, last_modified=datetime.datetime(2025, 1, 1)
    )


class _Area(Struct):
    id: String
    value: Int


class _AreaPair(DataFrame):
    a: _Area
    b: _Area


@pytest.fixture
def area_pairs(spark: SparkSession) -> _AreaPair:
    # Rows: equal, differ only in the first field, differ only in the last field.
    return _AreaPair.create(
        [
            (("x", 1), ("x", 1)),
            (("x", 1), ("y", 1)),
            (("x", 1), ("x", 2)),
        ]
    )


def test_struct_eq_compares_every_field(area_pairs: _AreaPair) -> None:
    # Regression: attrs generated __eq__ for struct models, which compared only the
    # last field, so rows differing in `id` alone came out equal.
    eq = area_pairs.to_spark().select(
        (area_pairs.a == area_pairs.b).to_spark().alias("eq")
    )
    assert [row.eq for row in eq.collect()] == [True, False, False]


def test_struct_ne_compares_every_field(area_pairs: _AreaPair) -> None:
    ne = area_pairs.to_spark().select(
        (area_pairs.a != area_pairs.b).to_spark().alias("ne")
    )
    assert [row.ne for row in ne.collect()] == [False, True, True]


def test_struct_columns_stay_hashable(area_pairs: _AreaPair) -> None:
    assert len({area_pairs.a, area_pairs.b}) == 2
