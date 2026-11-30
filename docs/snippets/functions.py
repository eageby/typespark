# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Functions examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

import typespark as ts


class Person(ts.DataFrame):
    name: ts.String
    age: ts.Int


class Order(ts.DataFrame):
    order_id: ts.String
    customer_id: ts.String
    amount: ts.Double


def typed(person: Person) -> None:
    # --8<-- [start:typed]
    import typespark.functions as tsf

    oldest = tsf.max(person.age)  # typed column, still Int
    n = tsf.count(person.name)  # typed column, Long
    # --8<-- [end:typed]
    print(oldest, n)


def window(orders: Order) -> None:
    import typespark.functions as tsf

    # --8<-- [start:window]
    w = ts.Window.partitionBy(orders.customer_id).orderBy(
        orders.amount.desc()
    )

    # latest order per customer
    latest = orders.qualify(tsf.row_number().over(w) == 1)

    class Ranked(ts.DataFrame):
        order_id: ts.String
        rank: ts.Int
        customer_total: ts.Double

    Ranked(
        orders,
        order_id=orders.order_id,
        rank=tsf.rank().over(w),
        customer_total=tsf.sum(orders.amount).over(
            ts.Window.partitionBy(orders.customer_id)
        ),
    )
    # --8<-- [end:window]
    print(latest)


# --8<-- [start:literals-model]
class Shipment(ts.DataFrame):
    ordered_at: ts.Timestamp
    shipped_at: ts.Timestamp
    order_date: ts.Date


# --8<-- [end:literals-model]


def literal_arguments(s: Shipment) -> None:
    import typespark.functions as tsf

    # --8<-- [start:literals]
    month = tsf.date_trunc("MONTH", s.ordered_at)  # Timestamp
    # Int: whole days between the two
    days = tsf.timestamp_diff("DAY", s.ordered_at, s.shipped_at)
    monday = tsf.next_day(s.order_date, "MONDAY")  # Date
    # --8<-- [end:literals]
    print(month, days, monday)

    # Shown as "# type error" lines in the Units, formats and days section:
    tsf.date_trunc("MONTHS", s.ordered_at)  # type: ignore
    tsf.next_day(s.order_date, "Mon")  # type: ignore


# --8<-- [start:literals-own]
import typespark.functions as tsf


def truncate(
    s: Shipment, unit: tsf.DateTruncFormat
) -> ts.Timestamp:
    return tsf.date_trunc(unit, s.ordered_at)


# --8<-- [end:literals-own]
