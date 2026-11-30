# Columns

??? info "API Documentation"

    [`typespark.Column`][typespark.Column]<br>
    [`typespark.StringOf`][typespark.StringOf]<br>
    [`typespark.IntOf`][typespark.IntOf]<br>

A **typed column** wraps a `pyspark.sql.Column` and records its Spark type in its Python
class: `ts.String` holds a string column, `ts.Int` an integer column. On a typed DataFrame, each
model attribute is a typed column.

Operations on typed columns return typed columns, so the type follows the expression:

```python
--8<-- "columns.py:operations"
```

## Column types

| Type | Spark type |
|---|---|
| `ts.String` | `StringType` |
| `ts.Bool` | `BooleanType` |
| `ts.Binary` | `BinaryType` |
| `ts.Short` | `ShortType` |
| `ts.Integer` (alias `ts.Int`) | `IntegerType` |
| `ts.Long` | `LongType` |
| `ts.Float` | `FloatType` |
| `ts.Double` | `DoubleType` |
| `ts.Decimal` | `DecimalType` (precision and scale set with [`ts.decimal`](fields.md)) |
| `ts.Date` | `DateType` |
| `ts.Timestamp` | `TimestampType` |
| `ts.TimestampNTZ` | `TimestampNTZType` |
| `ts.Array[T]` | `ArrayType` of `T` (see [Nested data](nested.md)) |
| a `ts.Struct` subclass | `StructType` (see [Nested data](nested.md)) |
| `ts.StringOf[Literal[...]]`, `ts.IntOf[Literal[...]]` | `StringType`, `IntegerType` (see [Enums](#enums)) |

## Wrap and unwrap

`wrap()` wraps a Spark column and keeps Spark's type; calling the type (`ts.String(col)`)
wraps and casts it. `to_spark()` gives the Spark column back:

```python
--8<-- "columns.py:wrap"
```

Use `to_spark()` to pass a column to PySpark code that TypeSpark doesn't cover.

## Custom column types

Column types are classes too. Subclass one to give a column domain behaviour; the Spark
type stays the parent's:

```python
--8<-- "columns.py:custom"
```

```python
--8<-- "columns.py:custom-use"
```

## Casting

Calling a type constructs (and casts) a typed column from a literal or expression:

```python
--8<-- "fields.py:construct"
```

## Enums

`StringOf[T]` and `IntOf[T]` restrict a column to a fixed set of `Literal` values.
Comparisons and `isin()` only accept those values, so a typo is a type error:

```python
--8<-- "enums.py:model"
--8<-- "enums.py:filters"
tickets.filter(tickets.status == "opne")  # type error
tickets.filter(tickets.priority.isin(1, 4))  # type error
```

Comparing with a plain `String` / `Integer` column is also a type error, since a
plain column may hold any value. To compare anyway, wrap the plain column to
vouch for its values:

```python
tickets.filter(tickets.priority == raw.priority_code)  # type error
--8<-- "enums.py:vouch"
```

The schema is plain `StringType` / `IntegerType`. Values are not validated at
runtime. Arithmetic on an `IntOf` returns a plain `Integer`, since the result can
fall outside the allowed values.

## Literal types

Function arguments that only take a fixed set of strings (units, formats, days, join
types) are `Literal` types too: see [Units, formats and days](functions.md#units-formats-and-days).
