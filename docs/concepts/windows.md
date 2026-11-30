# Window functions

??? info "API Documentation"

    [`typespark.Window`][typespark.Window]<br>
    [`typespark.WindowSpec`][typespark.WindowSpec]<br>


`ts.Window` mirrors `pyspark.sql.Window`, but takes typed columns. `.over()` keeps
the column type, and `qualify()` filters on a window expression in one call:

```python
--8<-- "functions.py:window"
```

An aggregate with `.over()` is a regular column, so it does not group the DataFrame.
Frames work as in PySpark: `w.rowsBetween(ts.Window.unboundedPreceding, ts.Window.currentRow)`.
