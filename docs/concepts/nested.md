# Nested data

??? info "API Documentation"

    [`typespark.Struct`][typespark.Struct]<br>
    [`typespark.Array`][typespark.Array]<br>


## Structs

Nested records are modelled with `Struct` subclasses:

```python
--8<-- "nested.py:struct"
```

## Arrays

`Array[T]` types an array column whose elements are `T`: a column type or a `Struct`.

```python
--8<-- "nested.py:array"
```

To get one row per element, explode the array: see [Generators](generators.md).
