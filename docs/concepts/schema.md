# Schema generation

??? info "API Documentation"

    [`typespark.DataFrame.generate_schema`][typespark.DataFrame.generate_schema]<br>

Any model can emit its PySpark `StructType`. The model is the single description of the
data: the same class types your code and declares your tables.

```python
--8<-- "schema.py:model"
```

```python
--8<-- "schema.py:generate"
```

Everything in the schema comes from the class:

| In the model | In the `StructField` |
|---|---|
| Attribute name, or `df_alias=` (see [Aliases](aliases.md)) | name |
| Column type, `ts.decimal(precision, scale)` (see [Columns](columns.md)) | data type |
| `nullable=` (see [Fields](fields.md)) | nullable |
| Docstring or comment | `{"comment": ...}` metadata |
| `Struct` and `Array[T]` fields (see [Nested data](nested.md)) | nested `StructType` / `ArrayType` |

## Column comments

A field's documentation becomes its column comment. TypeSpark reads it with
[simple-parsing](https://github.com/lebrice/SimpleParsing)'s attribute docstrings and
follows its conventions:

- a docstring directly below the attribute: `"""Customer number from the CRM"""`,
- a `#` comment on the same line: `name: ts.String  # Full name`,
- a `#` comment on the line above.

A docstring below the attribute wins over a comment. Multi-line docstrings keep their
line breaks. Struct fields get comments too, inside the nested `StructType`.

Spark uses the `comment` metadata as the column comment when it creates a table from the
schema, so the comments show up in your catalog:

```python
--8<-- "schema.py:table"
```

!!! note "Comments need the source"
    Comments are read from the class's source code. A model defined where Python keeps
    no source (`python -c`, code piped to `python -`, a bare REPL) generates a schema
    without comments.
