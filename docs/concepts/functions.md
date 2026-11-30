# Functions

`typespark.functions` mirrors `pyspark.sql.functions` (aggregates, string, math,
date/time, array, higher-order, window) but takes and returns typed columns, so the
result type is tracked:

```python
--8<-- "functions.py:typed"
```

See the API Documentation for the full list, by module.

## Units, formats and days

Some Spark functions take a unit, format or day as a string, and Spark only accepts a fixed
set of them. TypeSpark types those arguments as `Literal`s, so a misspelling is a type error
instead of a `null` at runtime:

??? models "Model"

    ```python
    --8<-- "functions.py:literals-model"
    ```

```python
--8<-- "functions.py:literals"
tsf.date_trunc("MONTHS", s.ordered_at)  # type error: not a format
tsf.next_day(s.order_date, "Mon")  # type error: days are uppercase
```

| Type | Used by | Values |
|---|---|---|
| `tsf.TimeUnit` | `tsf.timestamp_diff` | `YEAR`, `QUARTER`, `MONTH`, `WEEK`, `DAY`, `HOUR`, `MINUTE`, `SECOND`, `MILLISECOND`, `MICROSECOND` |
| `tsf.TimestampAddUnit` | `tsf.timestamp_add` | `TimeUnit`, plus `DAYOFYEAR` |
| `tsf.TruncFormat` | `tsf.trunc` | `YEAR`, `YYYY`, `YY`, `QUARTER`, `MONTH`, `MON`, `MM`, `WEEK` |
| `tsf.DateTruncFormat` | `tsf.date_trunc` | `TruncFormat`, plus `DAY`, `DD`, `HOUR`, `MINUTE`, `SECOND`, `MILLISECOND`, `MICROSECOND` |
| `tsf.DayOfWeek` | `tsf.next_day` | `MO`/`MON`/`MONDAY` through `SU`/`SUN`/`SUNDAY` |
| `ts.JoinType` | `DataFrame.join` | see [Join types](joins.md#join-types) |

Spark itself is case-insensitive here; TypeSpark takes the spelling Spark documents:
uppercase for units, formats and days, lowercase for join types.

Use the types in your own signatures to pass a value through:

```python
--8<-- "functions.py:literals-own"
```

## Spark 4 functions

A few typed functions wrap features PySpark 3.5 lacks. TypeSpark doesn't emulate them
on 3.5: calling one there raises `ts.UnsupportedSparkFeatureError`, naming the feature
and the Spark version it needs.

| Function | Needs |
|---|---|
| `tsf.ltrim` / `tsf.rtrim` with `trim` | Spark 4.0 |
| `tsf.ceil` / `tsf.floor` with `scale` | Spark 4.0 |
| `tsf.array_position` | Spark 4.0 |
| `tsf.array_remove` | Spark 4.0 |
| `tsf.timestamp_add` | Spark 4.0 |
