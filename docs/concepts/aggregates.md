# Aggregates

??? info "API Documentation"

    [`typespark.Column.group`][typespark.Column.group]<br>
    [`typespark.functions.aggregates`][typespark.functions.aggregates]<br>

Aggregation is a [transform](transforms.md) like any other: build the target
model with its constructor. Mark the group keys with `.group()` and give every other
column an aggregate function; the constructor runs it as `groupBy(...).agg(...)`.

??? models "Models"

    ```python
    --8<-- "aggregates.py:models"
    ```

```python
--8<-- "aggregates.py:grouped"
```

Aggregate functions return typed columns, so the target types are checked: `tsf.sum` of
an `Int` is a `Long`, `tsf.avg` is a `Double`, `tsf.collect_set` of a `String` is an
`Array[String]`. `tsf.max` and `tsf.min` work on structs too.

## Global aggregates

Without any `.group()`, the aggregates run over the whole DataFrame and the result has
one row:

??? models "Model"

    ```python
    --8<-- "aggregates.py:global-model"
    ```

```python
--8<-- "aggregates.py:global"
```

## Expressions

A group key can be any expression: transform the column, then call `.group()` on the
result. Aggregates can be wrapped in functions such as `tsf.round` or `tsf.coalesce`:

```python
--8<-- "aggregates.py:expressions"
```

A group column itself is only a marker: arithmetic or comparisons on it raise
`TypeError`. Once the DataFrame is built, its columns are regular typed columns.

## Rules

- Every column is either a group key or an aggregate. A plain column in an aggregating
  constructor is not part of the result, and the constructor reports it as missing
  (`MissingColumnError`).
- Group keys need at least one aggregate: `.group()` alone raises `ValueError`.
- Grouping and [exploding an array](generators.md) can't happen in one constructor.

To derive a column from several aggregates, such as a ratio, aggregate first and compute
it in a second step:

??? models "Models"

    ```python
    --8<-- "aggregates.py:ratio-models"
    ```

```python
--8<-- "aggregates.py:ratio"
```

## Aggregates over a window

An aggregate with `.over(window)` is a regular column: it keeps every row instead of
grouping. See [Window functions](windows.md).
