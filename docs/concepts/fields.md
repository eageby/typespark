# Fields

??? info "API Documentation"

    [`typespark.field`][typespark.field]<br>
    [`typespark.decimal`][typespark.decimal]<br>


## Field specifiers

`field()` and `decimal()` set per-column options. To pin
**decimal precision and scale** on a schema field (so `generate_schema()` emits the
right `DecimalType`), use `decimal()`:

```python
--8<-- "fields.py:specifiers"
```

Both accept `df_alias=` (see [Aliases](aliases.md)), `nullable=` and any `attrs.field`
argument (`converter=`, `default=`, `factory=`, ...).

## Nullability

Columns are nullable by default. `nullable=False` sets `nullable` on the generated
`StructField`. It is schema metadata only; null values are not checked at runtime.

## Converters

Transform values with `converter=`:

```python
--8<-- "fields.py:field-alias"
```

Converters follow attrs: they run on values passed to the constructor and on
defaults. `from_df()` takes columns it reads as already converted and does not run
the converter on them (it re-wraps after every operation, so it would apply again).
