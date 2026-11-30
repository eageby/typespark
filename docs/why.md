# Why TypeSpark

PySpark code refers to columns by string. Nothing checks those strings until Spark runs
the query, every output column needs a hand-written `.alias()`, and a function that takes
and returns `DataFrame` says nothing about what's inside. TypeSpark puts the schema in a
class, so your editor and type checker can see it.

## Classes you already know how to write

A model is declared like a dataclass. The difference is the scale: a dataclass instance
is one record, while a model instance is a whole DataFrame, and each attribute is a
column of it.

=== "TypeSpark"

    ```python
    --8<-- "why_typespark.py:model-syntax"
    ```

=== "dataclass"

    ```python
    --8<-- "why_dataclass.py:dataclass"
    ```

Models are [attrs](https://www.attrs.org/) classes, so what you know from attrs and
dataclasses carries over:

- **Field options** go through `ts.field`: `default=`, `factory=` (including
  `attrs.Factory(..., takes_self=True)`), `converter=`, `alias=`.
  See [Fields](concepts/fields.md) and [Defaults](concepts/defaults.md).
- **Docstrings** under an attribute become [column comments](concepts/schema.md#column-comments).
- **Inheritance** and mixins combine columns and behaviour. See
  [Models](concepts/models.md#inheritance).
- **Frozen**: assigning to a column raises `FrozenInstanceError`. Operations return new
  DataFrames.
- **Editor and type checker support** comes from `dataclass_transform`
  ([PEP 681](https://peps.python.org/pep-0681/)), the same mechanism dataclass-like
  libraries use, so the constructor's keywords and types are checked.

## Typed functions

`typespark.functions` mirrors `pyspark.sql.functions`, with typed arguments and results:
`tsf.sum` of a `Double` is a `Double`, `tsf.date_trunc` takes a `Timestamp` and only the
units Spark knows, and returns a `Timestamp`. Types flow from function to function, so
the target model checks the end result.

=== "TypeSpark"

    ??? models "Models"

        ```python
        --8<-- "why_typespark.py:functions-models"
        ```

    ```python
    --8<-- "why_typespark.py:functions"
    ```

    Wrong arguments are type errors:

    ```python
    tsf.date_trunc("DAYS", events.ordered_at)  # type error: not a unit
    tsf.upper(events.amount)  # type error: amount is a Double
    ```

=== "PySpark"

    ```python
    --8<-- "why_pyspark.py:function-mistakes"
    ```

    Both run without an error, even with ANSI mode on. Spark returns `null` for the
    unknown unit, and turns the number into a string. You find out from the data.

See [Functions](concepts/functions.md) and the
[API Documentation](api/functions/aggregates.md) for the full list.

## Revenue per customer

Join orders to customers, group, aggregate:

=== "TypeSpark"

    ```python
    --8<-- "why_typespark.py:revenue"
    ```

=== "PySpark"

    ```python
    --8<-- "why_pyspark.py:revenue"
    ```

Both produce the same rows, and `CustomerRevenue.generate_schema()` equals
`CUSTOMER_REVENUE_SCHEMA`.

| | TypeSpark | PySpark |
|---|---|---|
| Column references | Attributes: `orders.amount`, autocompleted | Strings: `"o.amount"`, `F.col("c.name")` |
| Output column names | [Aliased automatically](#automatic-aliasing) from the keywords | An `.alias()` per column, easy to forget |
| Output schema | Generated from the model: `generate_schema()` | Written again by hand, free to drift |
| Function signature | `Order` and `Customer` in, `CustomerRevenue` out | `DataFrame` in, `DataFrame` out |
| Same-named columns in a join | Each DataFrame's columns know their side | `alias("o")` + `"o.customer_id"` strings |
| A typo is found | In your editor | When Spark runs the query |
| Function arguments | [Type checked](#typed-functions), units included | Wrong types are cast, unknown units give `null` |
| Finding where a column is used | [Find references](#symbolic-references), exact | Text search for a string |
| Finding where a model is used | Find references on the class | Every function says `DataFrame` |
| Renaming a column | Rename refactor | Search and replace strings |

## Automatic aliasing

Every keyword passed to a model's constructor is aliased to that column's name: no
`.alias()` calls, and the names come from the model.

=== "TypeSpark"

    ??? models "Model"

        ```python
        --8<-- "why_typespark.py:aliasing-models"
        ```

    ```python
    --8<-- "why_typespark.py:aliasing"
    ```

    A misspelled or missing keyword is a type error.

=== "PySpark"

    ```python
    --8<-- "why_pyspark.py:aliasing"
    ```

    Forget one `.alias()` and nothing complains. Spark names the column after the
    expression, and the mistake shows up downstream, as a missing column or a table
    with the wrong column names:

    ```python
    --8<-- "why_pyspark.py:forgot"
    ```

## A typo

=== "TypeSpark"

    ```python
    tsf.sum(orders.amont)
    ```

    Found by the type checker, before anything runs:

    ```text
    pyright: Cannot access attribute "amont" for class "Order"
    mypy:    "Order" has no attribute "amont"; maybe "amount"?
    ```

=== "PySpark"

    ```python
    --8<-- "why_pyspark.py:typo"
    ```

    Found at runtime, when Spark analyses the query: in a pipeline, only once that step is
    reached.

    ```text
    AnalysisException:
    [UNRESOLVED_COLUMN.WITH_SUGGESTION] A column, variable,
    or function parameter with name `amont` cannot be
    resolved. Did you mean one of the following? [`amount`,
    `order_id`, `customer_id`].
    ```

The same goes for a missing output column, a misspelled keyword, or a value of the wrong
type: the constructor's signature comes from the model, so the type checker knows it.

## Symbolic references

Columns are attributes and models are classes, so your editor's code navigation works on
them like on any other Python code: **go to definition**, **find all references**,
**rename**.

=== "TypeSpark"

    ??? models "Model"

        ```python
        --8<-- "why_typespark.py:symbols-models"
        ```

    ```python
    --8<-- "why_typespark.py:symbols"
    ```

    - **Find references on `Order.amount`** lists `large_orders`, and only that:
      `Refund.amount` is a different attribute.
    - **Find references on `Order`** lists every transform that takes or returns orders,
      across modules: the model's lineage through your code.
    - **Rename `Order.amount`** updates every use of it and none of `Refund`'s. To keep
      the Spark column name while renaming the attribute, use
      [`df_alias=`](concepts/aliases.md#field-aliases).

=== "PySpark"

    ```python
    --8<-- "why_pyspark.py:symbols"
    ```

    - **Searching for `"amount"`** finds both functions, plus every other `"amount"` in
      the codebase, in any DataFrame, comment or log message. Nothing says which table a
      string belongs to.
    - **Finding where orders are used** means reading the code: every function takes and
      returns `DataFrame`.
    - **Renaming the column** is a search and replace over strings, hoping the matches are
      the right ones.

## Self-joins

=== "TypeSpark"

    ??? models "Models"

        ```python
        --8<-- "joins.py:self-models"
        ```

    ```python
    --8<-- "joins.py:self-typed"
    ```

=== "PySpark"

    ```python
    --8<-- "joins.py:self-raw"
    ```

See [Joins](concepts/joins.md).

## Nested data

Reading fields of an exploded array takes two steps in PySpark. In TypeSpark it's one
constructor call:

=== "TypeSpark"

    ??? models "Models"

        ```python
        --8<-- "generators.py:models"
        ```

    ```python
    --8<-- "generators.py:typed"
    ```

=== "PySpark"

    ```python
    --8<-- "generators.py:raw"
    ```

See [Generators](concepts/generators.md).

## Typed layer or models?

TypeSpark isn't the only way to put types on PySpark. The best-known alternative,
[typedspark](https://github.com/kaiko-ai/typedspark), is a **typed layer**: a schema class
lists the columns, and `DataSet[Order]` is a PySpark DataFrame annotated with that schema.
You keep writing PySpark, and reference columns through the schema class.

TypeSpark makes the class the DataFrame itself: a **model** whose instances hold the data,
whose columns belong to an instance, and whose expressions are typed. The same summary
from [Automatic aliasing](#automatic-aliasing), both ways:

=== "TypeSpark"

    ```python
    --8<-- "why_typespark.py:aliasing-models"
    --8<-- "why_typespark.py:aliasing"
    ```

=== "typedspark"

    ```python
    from pyspark.sql import functions as F
    from pyspark.sql.types import BooleanType, DoubleType, StringType
    from typedspark import Column, DataSet, Schema, transform_to_schema


    class Order(Schema):
        order_id: Column[StringType]
        amount: Column[DoubleType]


    class OrderSummary(Schema):
        order_id: Column[StringType]
        amount_rounded: Column[DoubleType]
        is_large: Column[BooleanType]


    def summarize(orders: DataSet[Order]) -> DataSet[OrderSummary]:
        return transform_to_schema(
            orders,
            OrderSummary,
            {
                OrderSummary.amount_rounded: F.round(Order.amount, 2),
                OrderSummary.is_large: Order.amount > 1000,
            },
        )
    ```

What the model approach adds:

- **Typed expressions.** `orders.amount > 1000` is a `Bool`, and `is_large=orders.amount`
  is a type error in your editor. In a typed layer, expressions are plain PySpark columns:
  the mistake surfaces when the result is validated at runtime.
- **Columns that belong to a DataFrame.** `orders.amount` is bound to `orders`, so joining
  two DataFrames that share column names needs no extra step (a [self-join](#self-joins)
  takes one `.alias()`). With columns on the schema class, `Order.amount` is just a name,
  and such joins need the schema registered to each DataFrame first.
- **Classes with behaviour.** Models carry methods, inherit and mix in columns, and work
  with generics. See [Models](concepts/models.md).
- **Transforms built in.** Aggregation, [explode](concepts/generators.md) and
  [windows](concepts/windows.md) are typed parts of the model's constructor and functions.

What a typed layer does well: a `DataSet` *is* a PySpark DataFrame, so every PySpark API
accepts it without unwrapping, and typedspark validates a DataFrame's columns and types
at runtime and has tooling for loading schemas from a catalog.

## No runtime cost

TypeSpark doesn't run your data through Python. Every operation calls the PySpark
operation it wraps, and Spark runs the same plan it would for the hand-written version.
The typing exists for your editor and type checker. See
[Generators → How it runs](concepts/generators.md#how-it-runs) for the one place
TypeSpark shapes the query itself, and the optimized plan it ends up with.
