"""
Typed PySpark DataFrame wrapper.

DataFrame provides an explicit, typed API over pyspark.sql.DataFrame.
All PySpark operations are wrapped explicitly — there is no __getattr__ fallback.
For operations not wrapped here, use .to_df() to access the underlying DataFrame.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
    cast,
    dataclass_transform,
    overload,
)

import attr
import attrs
import pyspark.sql
import pyspark.sql.streaming.readwriter
from pyspark.sql import Row
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, StructType, TimestampType

from typespark._base import _Base
from typespark._exceptions import ExplodeAccessError, LazyDataFrameError
from typespark.columns import Column, is_typed_column_type
from typespark.columns._generator import ALIAS_PREFIX, Explode
from typespark.columns._groups import _AggregateMixin, _GroupColumn
from typespark.literals import JoinType
from typespark.metadata import decimal, field, foreign_key, primary_key
from typespark.utils import get_field_name


def _generators_of(cols: tuple[Any, ...]) -> list[Explode]:
    """The explode the final columns depend on; at most one per projection.

    A column built from an exploded element outside ``explode(access)`` lost its
    link to the explode — ``df.a.explode().id`` — and only shows up as a
    reference to the internal alias, so it's reported here instead of failing
    later with an unresolved-column error.
    """
    generators: dict[int, Explode] = {}
    for c in cols:
        generator = getattr(c, "_generator", None)
        if generator is not None:
            generators[id(generator)] = generator
        elif isinstance(c, Column) and ALIAS_PREFIX in str(c.to_spark()):
            raise ExplodeAccessError(
                f"{c!r} uses an exploded element outside explode(). Put the whole "
                "expression in the access function, e.g. "
                "`df.items.explode(lambda x: x.id)` instead of "
                "`df.items.explode().id`."
            )
    if len(generators) > 1:
        raise ExplodeAccessError(
            "Only one array can be exploded per projection; got "
            f"{len(generators)}. Explode them in separate steps."
        )
    return list(generators.values())


def _dataframe_converter(df: DataFrame | pyspark.sql.DataFrame):
    if isinstance(df, pyspark.sql.DataFrame):
        return df
    return df.to_df()


def _provided_columns(
    cls: type[DataFrame], rows: list[Any], all_columns: list[str]
) -> list[str]:
    """Spark column names present in ``rows`` (mappings or positional tuples)."""
    if not rows:
        return all_columns

    if all(isinstance(r, Mapping) for r in rows):
        keys = {k for r in rows for k in r}
        return [c for c in all_columns if c in keys] + sorted(keys - set(all_columns))

    if any(isinstance(r, Mapping) for r in rows):
        raise ValueError(
            f"Cannot mix mapping and positional rows when creating {cls.__name__}."
        )

    required = [
        get_field_name(f)
        for f in attrs.fields(cls)
        if is_typed_column_type(f.type) and f.default is attrs.NOTHING
    ]
    lengths = {len(r) for r in rows}
    if lengths == {len(all_columns)}:
        return all_columns
    if lengths == {len(required)}:
        return required
    raise ValueError(
        f"Positional rows for {cls.__name__} must have {len(all_columns)} values "
        f"(all columns: {all_columns}) or {len(required)} values "
        f"(columns without defaults: {required}). Got lengths {sorted(lengths)}."
    )


_LAZY_CLASS_CACHE: dict[type, type] = {}


def _lazy_class[T](cls: type[T]) -> type[T]:
    """Return (creating once, then caching) a subclass of ``cls`` whose
    ``_dataframe`` access raises ``LazyDataFrameError``.

    One lazy subclass per schema class, so ``isinstance`` / identity are stable
    across ``lazy()`` calls (e.g. ``union`` compares ``self.__class__``).
    """
    cached = _LAZY_CLASS_CACHE.get(cls)
    if cached is not None:
        return cached

    def _no_data(self):
        raise LazyDataFrameError(model=cls, alias=self._alias)

    # type() builds an anonymous class; pyright can't relate it to type[T].
    lazy_cls = cast(
        "type[T]",
        type(f"Lazy[{cls.__name__}]", (cls,), {"_dataframe": property(_no_data)}),
    )
    _LAZY_CLASS_CACHE[cls] = lazy_cls
    return lazy_cls


if TYPE_CHECKING:
    # Type checkers only. mypy doesn't carry attrs-plugin fields into
    # dataclass_transform subclasses, so it would drop the positional `df`
    # parameter; this dataclass_transform view gives both mypy and pyright the
    # same signature. Runtime uses the attrs class below.
    from dataclasses import InitVar

    def _spec(*, init: bool = True, default: Any = ...) -> Any: ...

    @dataclass_transform(frozen_default=True, field_specifiers=(_spec,))
    class _FieldsModel: ...

    class _DataFrameFields(_FieldsModel):
        df: InitVar[pyspark.sql.DataFrame | DataFrame]
        _dataframe: pyspark.sql.DataFrame = _spec(init=False)
        _alias: str | None = _spec(init=False, default=None)
else:

    @attrs.define(frozen=True)
    class _DataFrameFields:
        """Internal attrs base holding DataFrame-specific fields."""

        _dataframe: pyspark.sql.DataFrame = attrs.field(
            converter=_dataframe_converter, alias="df"
        )
        _alias: str | None = attrs.field(init=False, default=None)


@dataclass_transform(
    frozen_default=True,
    kw_only_default=True,
    field_specifiers=(attrs.field, attr.ib, decimal, foreign_key, primary_key, field),
)
class DataFrame(_DataFrameFields, _Base):
    def __attrs_post_init__(self):
        resolved = self._resolve(*self.columns)
        object.__setattr__(self, "_dataframe", resolved)
        self._rematerialize(resolved)

    def _rematerialize(self, df: pyspark.sql.DataFrame) -> None:
        rebuilt = self.__class__._build(df)
        self.__dict__.update(
            {
                k: v
                for k, v in rebuilt.__dict__.items()
                if k not in ("_dataframe", "_alias")
            }
        )

    def to_spark(self) -> pyspark.sql.DataFrame:
        return self._dataframe

    def to_df(self) -> pyspark.sql.DataFrame:
        return self._dataframe

    @classmethod
    def _wrap(cls, df: pyspark.sql.DataFrame, alias: str | None = None) -> Self:
        """Internal: wrap a Spark DataFrame that already has correct columns.

        Unlike from_df, this does NOT check for missing columns or handle defaults.
        Used by filter, join, orderBy, select, etc. where the DataFrame is produced
        by a known operation and columns are guaranteed correct.
        """
        if alias is not None:
            df = df.alias(alias)

        col_ref = (lambda fa: F.col(f"{alias}.{fa}")) if alias else None
        new = cls._build(df, col_ref=col_ref)
        object.__setattr__(new, "_alias", alias)
        object.__setattr__(new, "_dataframe", df)
        return new

    @overload
    @classmethod
    def from_df(
        cls,
        df: pyspark.sql.DataFrame,
        alias: str | None = None,
        disable_select: bool = False,
    ) -> Self: ...

    @overload
    @classmethod
    def from_df(
        cls, df: DataFrame, alias: str | None = None, disable_select: bool = False
    ) -> Self: ...

    @classmethod
    def from_df(
        cls,
        df: pyspark.sql.DataFrame | DataFrame,
        alias: str | None = None,
        disable_select: bool = False,
    ) -> Self:
        """Wrap a raw Spark DataFrame into a typed instance.

        Validates that all required columns exist, applies defaults for missing
        columns, and optionally narrows the DataFrame to only declared columns.
        """
        if isinstance(df, DataFrame):
            df = df.to_df()

        if alias is not None:
            df = df.alias(alias)

        col_ref = (lambda fa: F.col(f"{alias}.{fa}")) if alias else None

        new = cls._build(df, col_ref=col_ref)

        spark_columns = [c.to_spark() for c in new.columns]
        if disable_select:
            extra = set(df.columns) - set(cls._column_aliases())
            spark_columns.extend([F.col(c) for c in extra])

        # Rebind every field to its column in the selected frame, as the
        # constructor does; otherwise a defaulted field keeps its default
        # expression and re-inlines it wherever it's used.
        return cls._wrap(df.select(*spark_columns), alias)

    @classmethod
    def lazy(cls, alias: str | None = None) -> Self:
        """Column-only handle: a typed instance with no underlying DataFrame.

        For building column expressions (join / merge / filter conditions)
        without materializing or referencing data — the typed analog of a bare
        ``F.col(...)``. With ``alias``, columns resolve to ``col("<alias>.<field>")``;
        without it, to ``col("<field>")``, matching ``from_df(alias=...)`` exactly.

        Any operation that touches the data (``to_df``, ``to_spark``, ``filter``,
        ``select``, ``show``, ...) raises ``LazyDataFrameError`` — this handle has
        no DataFrame by design.
        """
        col_ref = (
            (lambda fa: F.col(f"{alias}.{fa}")) if alias else (lambda fa: F.col(fa))
        )
        new = _lazy_class(cls)._build(None, col_ref=col_ref)
        object.__setattr__(new, "_alias", alias)
        return new  # type: ignore[return-value]

    @classmethod
    def create(
        cls,
        data: Iterable[Any],
        spark: pyspark.sql.SparkSession | None = None,
    ) -> Self:
        """Create a typed instance from local data.

        Shorthand for ``cls.from_df(spark.createDataFrame(data, schema))`` where
        the schema is derived from the class. ``data`` may be dicts / ``Row``s
        (matched by Spark column name), tuples / lists (positional), or a pandas
        DataFrame. ``spark`` defaults to the active session.

        Defaults are Spark expressions, so they are applied by ``from_df`` for
        columns absent from the data:

        - dicts / Rows: a column is provided if any row has the key; rows
          missing a key of a provided column get null, not the default.
        - tuples: length must match either all columns (defaults overridden)
          or only the columns without defaults, in declaration order.
        """
        if spark is None:
            spark = (
                pyspark.sql.SparkSession.getActiveSession()
                or pyspark.sql.SparkSession.builder.getOrCreate()
            )

        full_schema = cls.generate_schema()
        all_columns = full_schema.fieldNames()

        is_pandas = hasattr(data, "columns") and not isinstance(data, (list, tuple))
        if is_pandas:
            # pandas DataFrame
            provided = list(data.columns)  # type: ignore[attr-defined]
        else:
            data = [
                r.asDict()
                if isinstance(r, Row)
                else dict(r)
                if isinstance(r, Mapping)
                else r
                for r in data
            ]
            provided = _provided_columns(cls, data, all_columns)

        unknown = [c for c in provided if c not in all_columns]
        if unknown:
            raise ValueError(
                f"Unknown columns for {cls.__name__}: {unknown}. "
                f"Expected a subset of {all_columns}."
            )

        schema = StructType([f for f in full_schema.fields if f.name in provided])
        if is_pandas:
            # Spark matches pandas columns to the schema by position, not name.
            data = data[schema.fieldNames()]  # type: ignore[index]
        return cls.from_df(spark.createDataFrame(data, schema))

    # ── Internal projection ─────────────────────────────────────────

    def _project(
        self, *cols: str | pyspark.sql.Column | Column[Any]
    ) -> pyspark.sql.DataFrame:
        """Pure column projection: convert TypedColumns to Spark columns and select.

        Returns a raw Spark DataFrame. Only handles plain columns — no groups,
        aggregates, or deferred/explode columns.
        """
        return self._dataframe.select(
            *[c.to_spark() if isinstance(c, Column) else c for c in cols]
        )

    def _resolve(
        self, *cols: str | pyspark.sql.Column | Column[Any]
    ) -> pyspark.sql.DataFrame:
        """Resolve columns (including groups, deferred) into a raw Spark DataFrame.

        Handles all TypeSpark column types:
        - Groups + aggregates → groupBy().agg()
        - Deferred / explode → two-step materialization
        - Plain columns → delegates to _project()

        Used by __attrs_post_init__ and select().
        """
        aggregates = [c for c in cols if isinstance(c, _AggregateMixin)]
        groups = [c for c in cols if isinstance(c, _GroupColumn)]
        projections = _generators_of(cols)

        if (aggregates or groups) and projections:
            raise NotImplementedError(
                "Support for groups and projections have not been implemented."
            )

        if aggregates or groups:
            if not aggregates:
                raise ValueError("Need to specify aggregates if using groups.")

            return self._dataframe.groupBy(*[g.to_spark() for g in groups]).agg(
                *[a.to_spark() for a in aggregates]
            )

        if projections:
            (generator,) = projections
            # Step 1: materialize the explode next to the source columns, which
            # pass through unchanged so every other expression in `cols` still
            # resolves in step 2. The explode's alias is unique, so it can't
            # clash with a source column.
            df = self._dataframe.select(
                generator.column_operation(),
                *[F.col(name) for name in self._dataframe.columns],
            )
            # Step 2: evaluate the final columns against the exploded rows.
            return df.select(
                *[c.to_spark() if isinstance(c, Column) else c for c in cols]
            )

        return self._project(*cols)

    # ── User-facing select ───────────────────────────────────────────

    def select(self, *cols: str | pyspark.sql.Column | Column[Any]) -> DataFrame:
        """Project a set of columns, returning a new untyped ``DataFrame``.

        Beyond standard column projection, ``select`` handles two TypeSpark-specific
        patterns automatically:

        - **Group-by aggregation**: if any column is wrapped with ``.group()`` and
          at least one aggregate function (e.g. ``sum``, ``count``) is included,
          the call is promoted to a ``.groupBy().agg()`` under the hood.
        - **Deferred / explode columns**: columns produced by
          ``Array.explode()`` are materialised in a two-step select so
          that the exploded values are available for subsequent projection.
        """
        return DataFrame._wrap(self._resolve(*cols))

    # ── Transforms ───────────────────────────────────────────────────

    def withColumn(self, colName: str, col: pyspark.sql.Column | Column) -> DataFrame:
        """Add a column outside the model, returning an untyped ``DataFrame``.

        For an exploded column use ``tsf.explode(arr)``; ``arr.explode(...)``
        builds model columns and belongs in the constructor.
        """
        if isinstance(col, Column) and (
            col._generator is not None or ALIAS_PREFIX in str(col.to_spark())
        ):
            raise ExplodeAccessError(
                f"withColumn({colName!r}, ...) got a column built with "
                "arr.explode(...), which builds model columns: use it in the "
                "constructor. To add an exploded column outside the model, use "
                "tsf.explode(arr)."
            )
        spark_col = col.to_spark() if isinstance(col, Column) else col
        return DataFrame._wrap(self._dataframe.withColumn(colName, spark_col))

    def drop(self, *cols: str | Column | pyspark.sql.Column) -> DataFrame:
        spark_cols = [c.to_spark() if isinstance(c, Column) else c for c in cols]
        return DataFrame._wrap(self._dataframe.drop(*spark_cols))

    def _field_alias_of(self, column: Column, operation: str) -> str:
        """The Spark name of the field of this frame that ``column`` refers to.

        Matched by expression, so a column taken from an earlier instance of the
        same frame (before a ``filter``, say) still resolves.
        """
        target = str(column.to_spark())
        for f in attrs.fields(self.__class__):
            if not is_typed_column_type(f.type):
                continue
            if str(getattr(self, f.name).to_spark()) == target:
                return get_field_name(f)
        raise ValueError(
            f"{column!r} is not a column of {self.__class__.__name__}. "
            f"{operation} takes the frame's own columns; wrap an untyped frame "
            "with Model.from_df(...) first."
        )

    def _subset_names(
        self, subset: list[Column] | None, operation: str
    ) -> list[str] | None:
        if subset is None:
            return None
        return [self._field_alias_of(c, operation) for c in subset]

    def drop_duplicates(self, subset: list[Column] | None = None) -> Self:
        cols = self._subset_names(subset, "drop_duplicates")
        return self.__class__._wrap(self._dataframe.drop_duplicates(cols))

    def dropDuplicates(self, subset: list[Column] | None = None) -> Self:
        cols = self._subset_names(subset, "dropDuplicates")
        return self.__class__._wrap(self._dataframe.dropDuplicates(cols))

    def distinct(self) -> Self:
        return self.__class__._wrap(self._dataframe.distinct())

    @overload
    def filter(self, condition: Callable[[Self], Column[BooleanType]]) -> Self: ...

    @overload
    def filter(
        self, condition: str | pyspark.sql.Column | Column[BooleanType]
    ) -> Self: ...

    def filter(
        self,
        condition: str
        | pyspark.sql.Column
        | Column[BooleanType]
        | Callable[[Self], Column[BooleanType]],
    ) -> Self:
        c: pyspark.sql.Column | str
        if callable(condition):
            c = condition(self).to_spark()
        else:
            c = condition.to_spark() if isinstance(condition, Column) else condition

        return self.__class__._wrap(self._dataframe.filter(c))

    def where(self, condition: str | pyspark.sql.Column | Column[BooleanType]) -> Self:
        return self.filter(condition)

    def qualify(self, condition: pyspark.sql.Column | Column[BooleanType]) -> Self:
        """Filter rows on a window-function expression, like SQL ``QUALIFY``.

        Spark's DataFrame ``filter`` cannot reference window functions directly.
        ``qualify`` materialises the boolean expression into a temporary column,
        filters on it, then drops it — so window-based predicates work in one call::

            w = ts.Window.partitionBy(frame.x).orderBy(frame.y)
            frame.qualify(tsf.row_number().over(w) == 1)

        Schema is unchanged (the temporary column is dropped).
        """
        tmp = "__typespark_qualify__"
        cond = condition.to_spark() if isinstance(condition, Column) else condition
        return self.__class__._wrap(
            self._dataframe.withColumn(tmp, cond).filter(F.col(tmp)).drop(tmp)
        )

    def orderBy(self, *cols: Column[Any] | pyspark.sql.Column, **kwargs: Any) -> Self:
        spark_cols = [c.to_spark() if isinstance(c, Column) else c for c in cols]
        return self.__class__._wrap(self._dataframe.orderBy(*spark_cols, **kwargs))

    def sort(self, *cols: Column[Any] | pyspark.sql.Column, **kwargs: Any) -> Self:
        spark_cols = [c.to_spark() if isinstance(c, Column) else c for c in cols]
        return self.__class__._wrap(self._dataframe.sort(*spark_cols, **kwargs))

    def limit(self, num: int) -> Self:
        return self.__class__._wrap(self._dataframe.limit(num))

    def coalesce(self, numPartitions: int) -> Self:
        return self.__class__._wrap(self._dataframe.coalesce(numPartitions))

    def repartition(
        self, numPartitions: int, *cols: Column[Any] | pyspark.sql.Column
    ) -> Self:
        spark_cols = [c.to_spark() if isinstance(c, Column) else c for c in cols]
        return self.__class__._wrap(
            self._dataframe.repartition(numPartitions, *spark_cols)
        )

    def cache(self) -> Self:
        return self.__class__._wrap(self._dataframe.cache())

    def persist(self, storageLevel: Any | None = None) -> Self:
        if storageLevel is None:
            return self.__class__._wrap(self._dataframe.persist())
        return self.__class__._wrap(self._dataframe.persist(storageLevel))

    def unpersist(self, blocking: bool = False) -> Self:
        return self.__class__._wrap(self._dataframe.unpersist(blocking))

    def sample(
        self,
        withReplacement: bool = False,
        fraction: float = 0.5,
        seed: int | None = None,
    ) -> Self:
        if seed is None:
            return self.__class__._wrap(
                self._dataframe.sample(withReplacement, fraction)
            )
        return self.__class__._wrap(
            self._dataframe.sample(withReplacement, fraction, seed)
        )

    # ── Aliases ──────────────────────────────────────────────────────

    def alias(self, alias: str) -> Self:
        """Create an aliased copy of this DataFrame for use in joins.

        Prefixes all column references with ``alias`` so that columns from two
        instances of the same schema can be distinguished.
        """
        return self.__class__._wrap(self._dataframe, alias=alias)

    # ── Unions ────────────────────────────────────────────────────────

    @overload
    def union(self, other: Self) -> Self: ...
    @overload
    def union(
        self, other: DataFrame, allowMissingColumns: bool = False
    ) -> DataFrame: ...

    def union(
        self, other: Self | DataFrame, allowMissingColumns: bool = False
    ) -> Self | DataFrame:
        """Union this DataFrame with another by column name.

        Delegates to ``unionByName`` rather than positional ``union``.

        Return type depends on ``other``:

        - Same concrete class → returns ``Self`` (typed schema preserved).
        - Plain ``DataFrame`` → returns untyped ``DataFrame``.

        Set ``allowMissingColumns=True`` to union DataFrames with different
        column sets (missing columns are filled with ``null``).
        """
        union = self._dataframe.unionByName(
            other.to_df(), allowMissingColumns=allowMissingColumns
        )
        if isinstance(other, self.__class__):
            return self.__class__._wrap(union)

        return DataFrame._wrap(union)

    # ── Joins ─────────────────────────────────────────────────────────

    def join(
        self,
        other: DataFrame | pyspark.sql.DataFrame,
        on: Column | str | list[str] | pyspark.sql.Column | None = None,
        how: JoinType | None = None,
    ) -> DataFrame:
        """Join with another DataFrame, returning an untyped ``DataFrame``.

        The result is untyped because the combined schema depends on the join type
        and the schemas of both sides.
        """
        return DataFrame._wrap(
            self._dataframe.join(
                other.to_df() if isinstance(other, DataFrame) else other,
                on._col if isinstance(on, Column) else on,
                how,
            ),
        )

    def crossJoin(self, other: DataFrame | pyspark.sql.DataFrame) -> DataFrame:
        """Cartesian product with another DataFrame, returning an untyped ``DataFrame``.

        The result is untyped because the combined schema depends on the schemas of
        both sides.
        """
        return DataFrame._wrap(
            self._dataframe.crossJoin(
                other.to_df() if isinstance(other, DataFrame) else other
            ),
        )

    def leftsemi(
        self,
        other: DataFrame | pyspark.sql.DataFrame,
        on: Column | str | list[str] | pyspark.sql.Column | None = None,
    ) -> Self:
        """Filter rows using a left semi join, preserving this DataFrame's typed schema."""
        return self.__class__._wrap(
            self._dataframe.join(
                other.to_df() if isinstance(other, DataFrame) else other,
                on._col if isinstance(on, Column) else on,
                "leftsemi",
            ),
        )

    def leftanti(
        self,
        other: DataFrame | pyspark.sql.DataFrame,
        on: Column | str | list[str] | pyspark.sql.Column | None = None,
    ) -> Self:
        """Filter rows using a left anti join, preserving this DataFrame's typed schema."""
        return self.__class__._wrap(
            self._dataframe.join(
                other.to_df() if isinstance(other, DataFrame) else other,
                on._col if isinstance(on, Column) else on,
                "leftanti",
            ),
        )

    # ── Misc ──────────────────────────────────────────────────────────

    def broadcast(self) -> Self:
        return self.__class__._wrap(F.broadcast(self.to_spark()))

    def withWatermark(
        self, eventTime: Column[TimestampType], delayThreshold: str
    ) -> Self:
        return self.__class__._wrap(
            self.to_spark().withWatermark(
                self._field_alias_of(eventTime, "withWatermark"), delayThreshold
            )
        )

    def show(self, n: int = 20, truncate: bool = True, vertical: bool = False) -> None:
        self._dataframe.show(n, truncate, vertical)

    @property
    def schema(self) -> StructType:
        return self._dataframe.schema

    @property
    def dtypes(self) -> list[tuple[str, str]]:
        """List of ``(column_name, type_string)`` tuples for the underlying DataFrame."""
        return self._dataframe.dtypes

    def count(self) -> int:
        return self._dataframe.count()

    def collect(self) -> list[Row]:
        return self._dataframe.collect()

    def first(self) -> Row | None:
        return self._dataframe.first()

    def toPandas(self):
        return self._dataframe.toPandas()

    def printSchema(self) -> None:
        self._dataframe.printSchema()

    def createOrReplaceTempView(self, name: str) -> None:
        self._dataframe.createOrReplaceTempView(name)

    def createTempView(self, name: str) -> None:
        self._dataframe.createTempView(name)

    @property
    def write(self) -> pyspark.sql.DataFrameWriter:
        return self._dataframe.write

    @property
    def writeStream(self) -> pyspark.sql.streaming.readwriter.DataStreamWriter:
        return self._dataframe.writeStream
