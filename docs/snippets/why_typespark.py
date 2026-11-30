# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""TypeSpark side of the Why TypeSpark comparison.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:revenue]
import typespark as ts
import typespark.functions as tsf


class Order(ts.DataFrame):
    order_id: ts.String
    customer_id: ts.String
    amount: ts.Double


class Customer(ts.DataFrame):
    customer_id: ts.String
    name: ts.String


class CustomerRevenue(ts.DataFrame):
    customer_id: ts.String
    name: ts.String
    revenue: ts.Double
    orders: ts.Long


def customer_revenue(
    orders: Order, customers: Customer
) -> CustomerRevenue:
    joined = orders.join(
        customers,
        orders.customer_id == customers.customer_id,
        "left",
    )
    return CustomerRevenue(
        joined,
        customer_id=customers.customer_id.group(),
        name=customers.name.group(),
        revenue=tsf.round(tsf.sum(orders.amount), 2),
        orders=tsf.count(orders.order_id),
    )


# --8<-- [end:revenue]


def typo(orders: Order) -> None:
    # Shown as the "typo" line in the docs:
    tsf.sum(orders.amont)  # type: ignore


# --8<-- [start:aliasing-models]
class OrderSummary(ts.DataFrame):
    order_id: ts.String
    amount_rounded: ts.Double
    is_large: ts.Bool


# --8<-- [end:aliasing-models]


# --8<-- [start:aliasing]
def summarize(orders: Order) -> OrderSummary:
    return OrderSummary(
        orders,
        order_id=orders.order_id,
        amount_rounded=tsf.round(orders.amount, 2),
        is_large=orders.amount > 1000,
    )


# --8<-- [end:aliasing]


# --8<-- [start:symbols-models]
class Refund(ts.DataFrame):
    order_id: ts.String
    amount: ts.Double


# --8<-- [end:symbols-models]


# --8<-- [start:symbols]
def large_orders(orders: Order) -> Order:
    return orders.filter(orders.amount > 1000)  # Order.amount


def total_refunded(refunds: Refund) -> ts.DataFrame:
    # Refund.amount
    return refunds.select(tsf.sum(refunds.amount))


# --8<-- [end:symbols]


def wrong_type(orders: Order) -> OrderSummary:
    # Shown in the "Typed layer or models?" section:
    return OrderSummary(
        orders,
        order_id=orders.order_id,
        amount_rounded=tsf.round(orders.amount, 2),
        is_large=orders.amount,  # type: ignore
    )


# --8<-- [start:model-syntax]
class OrderRow(ts.DataFrame):
    """One row per order."""

    order_id: ts.String
    """Order number"""
    amount: ts.Double
    status: ts.String = ts.field(default="open")
    tags: ts.Array[ts.String] = ts.field(default=None)


# --8<-- [end:model-syntax]


# --8<-- [start:functions-models]
class OrderEvent(ts.DataFrame):
    order_id: ts.String
    amount: ts.Double
    ordered_at: ts.Timestamp


class DailyRevenue(ts.DataFrame):
    day: ts.Timestamp
    revenue: ts.Double


# --8<-- [end:functions-models]


# --8<-- [start:functions]
def daily_revenue(events: OrderEvent) -> DailyRevenue:
    return DailyRevenue(
        events,
        day=tsf.date_trunc("DAY", events.ordered_at).group(),
        revenue=tsf.sum(events.amount),  # Double
    )


# --8<-- [end:functions]


def function_mistakes(events: OrderEvent) -> None:
    # Shown as "# type error" lines in the "Typed functions" section:
    tsf.date_trunc("DAYS", events.ordered_at)  # type: ignore
    tsf.upper(events.amount)  # type: ignore
