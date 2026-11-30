# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Joins examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

import pyspark.sql.functions as F
from pyspark.sql import DataFrame

# isort: split
# --8<-- [start:models]
import typespark as ts


class Order(ts.DataFrame):
    order_id: ts.String
    customer_id: ts.String
    amount: ts.Double


class Customer(ts.DataFrame):
    customer_id: ts.String
    name: ts.String
    country: ts.String


class OrderDetail(ts.DataFrame):
    order_id: ts.String
    customer_name: ts.String
    country: ts.String
    amount: ts.Double


# --8<-- [end:models]


# --8<-- [start:typed]
def order_details(
    orders: Order, customers: Customer
) -> OrderDetail:
    joined = orders.join(
        customers,
        orders.customer_id == customers.customer_id,
        "left",
    )
    return OrderDetail(
        joined,
        order_id=orders.order_id,
        customer_name=customers.name,
        country=customers.country,
        amount=orders.amount,
    )


# --8<-- [end:typed]


# --8<-- [start:raw]
def order_details_raw(
    orders: DataFrame, customers: DataFrame
) -> DataFrame:
    o = orders.alias("o")
    c = customers.alias("c")
    joined = o.join(
        c,
        F.col("o.customer_id") == F.col("c.customer_id"),
        "left",
    )
    return joined.select(
        F.col("o.order_id").alias("order_id"),
        F.col("c.name").alias("customer_name"),
        F.col("c.country").alias("country"),
        F.col("o.amount").alias("amount"),
    )


# --8<-- [end:raw]


# --8<-- [start:self-models]
class Referral(ts.DataFrame):
    customer_id: ts.String
    referred_by: ts.String


class ReferralName(ts.DataFrame):
    customer: ts.String
    referrer: ts.String


# --8<-- [end:self-models]


# --8<-- [start:self-typed]
def referral_names(
    referrals: Referral, customers: Customer
) -> ReferralName:
    customer = customers.alias("customer")
    referrer = customers.alias("referrer")
    joined = referrals.join(
        customer, referrals.customer_id == customer.customer_id
    ).join(
        referrer, referrals.referred_by == referrer.customer_id
    )
    return ReferralName(
        joined,
        customer=customer.name,
        referrer=referrer.name,
    )


# --8<-- [end:self-typed]


# --8<-- [start:self-raw]
def referral_names_raw(
    referrals: DataFrame, customers: DataFrame
) -> DataFrame:
    r = referrals.alias("r")
    customer = customers.alias("customer")
    referrer = customers.alias("referrer")
    joined = r.join(
        customer,
        F.col("r.customer_id") == F.col("customer.customer_id"),
    ).join(
        referrer,
        F.col("r.referred_by") == F.col("referrer.customer_id"),
    )
    return joined.select(
        F.col("customer.name").alias("customer"),
        F.col("referrer.name").alias("referrer"),
    )


# --8<-- [end:self-raw]


def join_types(orders: Order, customers: Customer) -> None:
    # --8<-- [start:how]
    on = orders.customer_id == customers.customer_id
    # also "leftouter", "left_outer"
    orders.join(customers, on, "left")
    orders.join(customers, on, "full_outer")
    # --8<-- [end:how]

    # Shown as a "# type error" line in the Join types section:
    orders.join(customers, on, "left_outr")  # type: ignore

    # --8<-- [start:semi-anti]
    known = orders.leftsemi(customers, on)  # an Order
    unknown = orders.leftanti(customers, on)  # an Order
    # --8<-- [end:semi-anti]
    print(known, unknown)


# --8<-- [start:own]
def combine(
    orders: Order, customers: Customer, how: ts.JoinType
) -> ts.DataFrame:
    on = orders.customer_id == customers.customer_id
    return orders.join(customers, on, how)


# --8<-- [end:own]
