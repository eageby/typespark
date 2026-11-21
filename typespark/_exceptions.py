class UnnamedColumnError(ValueError):
    def __init__(self, *, column_type: type, operation: str):
        self.column_type = column_type
        self.operation = operation

        msg = (
            f"Cannot call '{operation}' on an unnamed {column_type.__name__} column. "
            f"Use a column from a typespark DataFrame, or call ._set_name() to assign a name."
        )
        super().__init__(msg)


class MissingColumnError(ValueError):
    def __init__(
        self,
        *,
        model: type,
        field_name: str,
        expected_column: str,
        available_columns: list[str] | None = None,
        parent_field: str | None = None,
    ):
        self.model = model
        self.field_name = field_name
        self.expected_column = expected_column
        self.available_columns = available_columns
        self.parent_field = parent_field

        msg = (
            f"Missing required column '{expected_column}' for field '{field_name}' "
            f"in {model.__name__}"
        )
        if parent_field is not None:
            msg += f" (nested under struct column '{parent_field}')"
        msg += ". "
        if available_columns is not None:
            msg += f"Available columns: {available_columns}. "
        if parent_field is None:
            msg += f"To fix: provide the column, adjust aliases, or set a default for '{field_name}'."
        else:
            # Subfield defaults only apply when the struct is constructed, not on read.
            msg += (
                f"To fix: provide the subfield, adjust aliases, or set a default on the "
                f"struct field '{parent_field}'."
            )
        super().__init__(msg)


class ExplodeAccessError(ValueError):
    """An exploded element was used outside ``explode(access)``, or two arrays
    were exploded in one projection."""


class LazyDataFrameError(RuntimeError):
    def __init__(self, *, model: type, alias: str | None):
        self.model = model
        self.alias = alias

        msg = (
            f"{model.__name__}.lazy({alias!r}) holds column references only "
            f"— it has no underlying DataFrame. Data operations (to_df, "
            f"to_spark, filter, select, show, write, ...) are unavailable."
        )
        super().__init__(msg)


class InvalidDefaultColumnError(TypeError):
    def __init__(
        self,
        *,
        model: type,
        field_name: str,
        field_alias: str,
        default_value: object,
    ):
        self.model = model
        self.field_name = field_name
        self.field_alias = field_alias
        self.default_value = default_value

        msg = (
            f"Default for {model.__name__}.{field_name} must be a "
            "TypedColumn. "
            f"Got {type(default_value).__name__}: {default_value!r}. "
            f"Field alias: {field_alias!r}. "
            f"Use factory=lambda: <TypedColumn>(...) for a lazy default."
        )
        super().__init__(msg)


class InvalidLiteralDefaultError(ValueError):
    def __init__(self, *, model: type, field_name: str, value: object, reason: str):
        self.model = model
        self.field_name = field_name
        self.value = value

        msg = f"Invalid default for {model.__name__}.{field_name}: {value!r}. {reason}"
        super().__init__(msg)


class UnsupportedSparkFeatureError(RuntimeError):
    """A typespark function needs a newer Spark than the one installed."""

    def __init__(self, feature: str, *, min_spark: str):
        import pyspark

        self.feature = feature
        self.min_spark = min_spark
        super().__init__(
            f"{feature} requires Spark >= {min_spark} "
            f"(pyspark {pyspark.__version__} is installed)."
        )
