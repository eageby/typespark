# Joins

??? info "API Documentation"

    [`typespark.DataFrame.join`][typespark.DataFrame.join]<br>
    [`typespark.DataFrame.leftsemi`][typespark.DataFrame.leftsemi]<br>
    [`typespark.DataFrame.leftanti`][typespark.DataFrame.leftanti]<br>
    [`typespark.JoinType`][typespark.JoinType]<br>

A join takes two typed DataFrames and returns a plain `ts.DataFrame`: its columns come from
both sides, so no single model describes it. Build the target model from it, taking each
column from the side it belongs to:

=== "TypeSpark"

    ??? models "Models"

        ```python
        --8<-- "joins.py:models"
        ```

    ```python
    --8<-- "joins.py:typed"
    ```

=== "PySpark"

    ```python
    --8<-- "joins.py:raw"
    ```

The columns of `orders` and `customers` stay valid on the joined DataFrame. Each column is
bound to the DataFrame it came from, so `orders.customer_id` and `customers.customer_id`
are different columns even though both are named `customer_id`: no `alias("o")` and no
`"o.customer_id"` strings. Every keyword is checked against `OrderDetail`, and the function
signature says exactly what goes in and comes out.

## Self-joins

When both sides are the same DataFrame, the columns can't tell the sides apart on their
own. Give each side an alias with `.alias()`: every column taken from it carries the
alias.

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

## Join types

`join`'s `how` takes a `ts.JoinType`: a `Literal` of every join type Spark accepts, in all
its spellings. A misspelled join type is a type error instead of a failure when Spark
runs:

```python
--8<-- "joins.py:how"
orders.join(customers, on, "left_outr")  # type error
```

| Join | Accepted spellings |
|---|---|
| inner | `"inner"` |
| cross | `"cross"` |
| full outer | `"outer"`, `"full"`, `"fullouter"`, `"full_outer"` |
| left outer | `"left"`, `"leftouter"`, `"left_outer"` |
| right outer | `"right"`, `"rightouter"`, `"right_outer"` |
| left semi | `"semi"`, `"leftsemi"`, `"left_semi"` |
| left anti | `"anti"`, `"leftanti"`, `"left_anti"` |

`join` returns a plain `ts.DataFrame`, since its columns come from both sides: build the
target model from it. Semi and anti joins only filter, so they have their own methods that
keep the model:

```python
--8<-- "joins.py:semi-anti"
```

Use `ts.JoinType` in your own signatures to pass a join type through:

```python
--8<-- "joins.py:own"
```
