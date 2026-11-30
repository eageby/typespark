# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Plain PySpark side of the Why TypeSpark comparison.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:revenue]
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

CUSTOMER_REVENUE_SCHEMA = T.StructType(
    [
        T.StructField("customer_id", T.StringType()),
        T.StructField("name", T.StringType()),
        T.StructField("revenue", T.DoubleType()),
        T.StructField("orders", T.LongType()),
    ]
)


def customer_revenue(
    orders: DataFrame, customers: DataFrame
) -> DataFrame:
    o = orders.alias("o")
    c = customers.alias("c")
    return (
        o.join(
            c,
            F.col("o.customer_id") == F.col("c.customer_id"),
            "left",
        )
        .groupBy(F.col("c.customer_id"), F.col("c.name"))
        .agg(
            F.round(F.sum("o.amount"), 2).alias("revenue"),
            F.count("o.order_id").alias("orders"),
        )
    )


# --8<-- [end:revenue]


def typo(orders: DataFrame) -> DataFrame:
    # --8<-- [start:typo]
    total = orders.select(F.sum("amont"))  # a runtime error
    # --8<-- [end:typo]
    return total


# --8<-- [start:aliasing]
def summarize(orders: DataFrame) -> DataFrame:
    return orders.select(
        "order_id",
        F.round("amount", 2).alias("amount_rounded"),
        (F.col("amount") > 1000).alias("is_large"),
    )


# --8<-- [end:aliasing]


def forgot(orders: DataFrame) -> DataFrame:
    # --8<-- [start:forgot]
    summary = orders.select(
        "order_id",
        F.round("amount", 2),  # column: "round(amount, 2)"
        F.col("amount") > 1000,  # column: "(amount > 1000)"
    )
    # --8<-- [end:forgot]
    return summary


# --8<-- [start:symbols]
def large_orders(orders: DataFrame) -> DataFrame:
    return orders.filter(F.col("amount") > 1000)  # "amount"


def total_refunded(refunds: DataFrame) -> DataFrame:
    return refunds.select(F.sum("amount"))  # also "amount"


# --8<-- [end:symbols]


def function_mistakes(events: DataFrame) -> DataFrame:
    # --8<-- [start:function-mistakes]
    wrong = events.select(
        F.date_trunc("DAYS", "ordered_at"),  # runs: null
        F.upper("amount"),  # runs: the number as a string
    )
    # --8<-- [end:function-mistakes]
    return wrong
