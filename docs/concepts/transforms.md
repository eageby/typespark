# Transforms

??? info "API Documentation"

    [`typespark.DataFrame`][typespark.DataFrame]<br>

A **transform** is a function from one model to another:

??? models "Models"

    ```python
    --8<-- "transforms.py:transform-models"
    ```

```python
--8<-- "transforms.py:transform"
```

The signature is the contract. `report` takes an `Order` and returns an
`OrderReport`, and the type checker holds it to that: a missing or misspelled target
column, a wrong column type, or a column the source doesn't have is an error before
Spark runs.

## The constructor is the mapping

Calling a model with a source DataFrame and one keyword per column builds the target
from the source. Each keyword is aliased to its target column name, and the result is
checked against the model as it's built. The raw PySpark equivalent needs a manual
`.alias()` per column, and nothing checks the names or types:

```python
orders.select(
    orders["order_id"].alias("order_id"),
    F.round(orders["amount"], 2).alias("amount_rounded"),
    (orders["amount"] > 1000).alias("is_large"),
)
```

The split keeps the two sides decoupled:

- The **target model** says *what*: the columns, their types, defaults and metadata. It
  doesn't mention any source.
- The **constructor call** says *how*, from this particular source. It is the only
  place that knows both models.

When a source column is renamed or retyped, the error points at the mapping line, and the
target schema, and everything downstream of it, stays as it is. One target can be built
from several sources, each with its own mapping.

The source can be any typed DataFrame, including a filtered or joined one:
`OrderReport(orders.filter(...), ...)`.

## Depend on the columns you use

A transform only needs the columns it reads. Type its input with a model that has
just those, and any model that inherits from it fits:

```python
--8<-- "transforms.py:contract"
```

```python
--8<-- "transforms.py:contract-use"
```

The base model works as an interface: `mailing_list` doesn't know about customers or
suppliers, and a new source only has to inherit `Contact`.

A model doesn't have to describe the whole table. Wrapping a wide DataFrame with
`from_df()` keeps only the model's columns, so the transform never sees the rest:

```python
--8<-- "transforms.py:narrow"
```

With columnar sources such as Parquet or Delta, Spark then only reads those columns. If
one of them is missing from the data, `from_df()` raises [`MissingColumnError`](../errors.md#missingcolumnerror).

## Keep I/O at the edges

Read and wrap at the start, write at the end, and keep the transform itself free of
I/O:

```python
--8<-- "transforms.py:edges"
```

The model also gives the target table its schema, so the table can be declared before
anything is written:

```python
--8<-- "transforms.py:schema"
```

## Compose

Transforms chain because their types line up. A step that keeps the columns
returns the same model:

```python
--8<-- "transforms.py:compose"
```

`filter` also takes a function of the DataFrame, as above, which is handy when there is
no variable to refer to.

## Test

A transform is a plain function, so a test builds the input with
[`create()`](models.md#create-from-local-data), calls it, and checks the result:

```python
--8<-- "transforms.py:test"
```
