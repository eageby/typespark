"""Typed aggregate functions for use with the typed ``DataFrame`` constructor.

Pass aggregate columns alongside ``.group()`` columns when constructing a typed
``DataFrame`` — see ``DataFrame`` for usage.

Implemented
-----------
count, count_distinct, count_if, countDistinct, approx_count_distinct,
sum / sum_distinct / sumDistinct (integral → Long, Float/Double → Double),
avg, mean, stddev, stddev_samp, stddev_pop,
corr, covar_pop, covar_samp,
collect_list, collect_set,
min, max, min_by, max_by, first, last

Not yet implemented (contributions welcome)
--------------------------------------------
variance / var_samp / var_pop  — Column → Double
kurtosis                       — Column → Double
skewness                       — Column → Double
median                         — Column → Double
mode                           — Column → C
percentile_approx              — (Column, percentage, accuracy) → Double
bit_and / bit_or / bit_xor     — C → C  (integer columns)
nth_value                      — (C, offset) → C
any_value                      — C → C
"""

from typing import overload

from pyspark.sql import functions as F

from typespark.columns import Column
from typespark.columns._groups import _make_aggregate
from typespark.columns.array import Array, _array_of
from typespark.columns.columns import Bool
from typespark.columns.primitives import Double, Float, Integer, Long, Short

# ---------------------------------------------------------------------------
# Type-preserving  (C → C)
# ---------------------------------------------------------------------------


def min[C: Column](col: C) -> C:
    return _make_aggregate(type(col), F.min(col.to_spark()))  # type: ignore[return-value]


def max[C: Column](col: C) -> C:
    return _make_aggregate(type(col), F.max(col.to_spark()))  # type: ignore[return-value]


def first[C: Column](col: C, ignorenulls: bool = False) -> C:
    return _make_aggregate(type(col), F.first(col.to_spark(), ignorenulls))  # type: ignore[return-value]


def last[C: Column](col: C, ignorenulls: bool = False) -> C:
    return _make_aggregate(type(col), F.last(col.to_spark(), ignorenulls))  # type: ignore[return-value]


def min_by[C: Column](col: C, ord: Column) -> C:
    return _make_aggregate(type(col), F.min_by(col.to_spark(), ord.to_spark()))  # type: ignore[return-value]


def max_by[C: Column](col: C, ord: Column) -> C:
    return _make_aggregate(type(col), F.max_by(col.to_spark(), ord.to_spark()))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Always Long
# ---------------------------------------------------------------------------


def count(col: Column) -> Long:
    return _make_aggregate(Long, F.count(col.to_spark()))  # type: ignore[return-value]


def countDistinct(*cols: Column) -> Long:
    return _make_aggregate(Long, F.countDistinct(*[c.to_spark() for c in cols]))  # type: ignore[return-value]


def approx_count_distinct(col: Column, rsd: float = 0.05) -> Long:
    return _make_aggregate(Long, F.approx_count_distinct(col.to_spark(), rsd))  # type: ignore[return-value]


def count_distinct(*cols: Column) -> Long:
    return _make_aggregate(Long, F.count_distinct(*[c.to_spark() for c in cols]))  # type: ignore[return-value]


def count_if(col: Bool) -> Long:
    return _make_aggregate(Long, F.count_if(col.to_spark()))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# sum — integral → Long, Float|Double → Double, everything else preserved
# ---------------------------------------------------------------------------


def _sum_type(col: Column) -> type[Column]:
    if isinstance(col, (Short, Integer, Long)):
        return Long
    if isinstance(col, (Float, Double)):
        return Double
    return type(col)


@overload
def sum(col: Short | Integer | Long) -> Long: ...


@overload
def sum(col: Float | Double) -> Double: ...


@overload
def sum[C: Column](col: C) -> C: ...


def sum(col: Column) -> Column:
    target = _sum_type(col)
    return _make_aggregate(target, F.sum(col.to_spark()))  # type: ignore[return-value]


@overload
def sum_distinct(col: Short | Integer | Long) -> Long: ...


@overload
def sum_distinct(col: Float | Double) -> Double: ...


@overload
def sum_distinct[C: Column](col: C) -> C: ...


def sum_distinct(col: Column) -> Column:
    target = _sum_type(col)
    return _make_aggregate(target, F.sum_distinct(col.to_spark()))  # type: ignore[return-value]


sumDistinct = sum_distinct


# ---------------------------------------------------------------------------
# Always Double
# ---------------------------------------------------------------------------


def avg(col: Column) -> Double:
    return _make_aggregate(Double, F.avg(col.to_spark()))  # type: ignore[return-value]


mean = avg


def stddev(col: Column) -> Double:
    return _make_aggregate(Double, F.stddev(col.to_spark()))  # type: ignore[return-value]


def stddev_samp(col: Column) -> Double:
    return _make_aggregate(Double, F.stddev_samp(col.to_spark()))  # type: ignore[return-value]


def stddev_pop(col: Column) -> Double:
    return _make_aggregate(Double, F.stddev_pop(col.to_spark()))  # type: ignore[return-value]


def corr(col1: Column, col2: Column) -> Double:
    return _make_aggregate(Double, F.corr(col1.to_spark(), col2.to_spark()))  # type: ignore[return-value]


def covar_pop(col1: Column, col2: Column) -> Double:
    return _make_aggregate(Double, F.covar_pop(col1.to_spark(), col2.to_spark()))  # type: ignore[return-value]


def covar_samp(col1: Column, col2: Column) -> Double:
    return _make_aggregate(Double, F.covar_samp(col1.to_spark(), col2.to_spark()))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Collection output  (C → Array[C])
# ---------------------------------------------------------------------------


def collect_list[C: Column](col: C) -> "Array[C]":
    """Aggregates values of `col` into an array, preserving duplicates and order.

    Wrapper for :func:`pyspark.sql.functions.collect_list`.
    """
    return _make_aggregate(_array_of(type(col)), F.collect_list(col.to_spark()))  # type: ignore[return-value]


def collect_set[C: Column](col: C) -> "Array[C]":
    """Aggregates unique values of `col` into an array.

    Wrapper for :func:`pyspark.sql.functions.collect_set`.
    """
    return _make_aggregate(_array_of(type(col)), F.collect_set(col.to_spark()))  # type: ignore[return-value]
