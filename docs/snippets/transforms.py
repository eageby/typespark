# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Transforms examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

from pyspark.sql import SparkSession

# isort: split
# --8<-- [start:transform-models]
import typespark as ts
import typespark.functions as tsf


class Order(ts.DataFrame):
    order_id: ts.String
    customer_id: ts.String
    amount: ts.Double
    status: ts.String


class OrderReport(ts.DataFrame):
    order_id: ts.String
    amount_rounded: ts.Double
    is_large: ts.Bool


# --8<-- [end:transform-models]


# --8<-- [start:transform]
def report(orders: Order) -> OrderReport:
    return OrderReport(
        orders,
        order_id=orders.order_id,
        amount_rounded=tsf.round(orders.amount, 2),
        is_large=orders.amount > 1000,
    )


# --8<-- [end:transform]


# --8<-- [start:contract]
class Contact(ts.DataFrame):
    name: ts.String
    email: ts.String


class Customer(Contact):
    customer_id: ts.String


class Supplier(Contact):
    supplier_id: ts.String
    country: ts.String


class MailingListEntry(ts.DataFrame):
    name: ts.String
    email: ts.String


def mailing_list(contacts: Contact) -> MailingListEntry:
    return MailingListEntry(
        contacts,
        name=contacts.name,
        email=tsf.lower(contacts.email),
    )


# --8<-- [end:contract]


def use_contract(
    customers: Customer, suppliers: Supplier
) -> None:
    # --8<-- [start:contract-use]
    mailing_list(customers)  # a Customer is a Contact
    mailing_list(suppliers)  # so is a Supplier
    # --8<-- [end:contract-use]


def run(spark: SparkSession) -> None:
    # --8<-- [start:edges]
    # read and wrap
    orders = Order.from_df(spark.read.table("raw.orders"))

    result = report(orders)  # no I/O in the transform

    writer = result.to_spark().write.mode("overwrite")
    writer.saveAsTable("mart.order_report")
    # --8<-- [end:edges]


# --8<-- [start:schema]
def create_report_table(spark: SparkSession) -> None:
    spark.catalog.createTable(
        "mart.order_report", schema=OrderReport.generate_schema()
    )


# --8<-- [end:schema]


# --8<-- [start:compose]
def paid(orders: Order) -> Order:
    return orders.filter(lambda o: o.status == "paid")


def paid_report(orders: Order) -> OrderReport:
    return report(paid(orders))


# --8<-- [end:compose]


# --8<-- [start:test]
def test_report_flags_large_orders(spark: SparkSession) -> None:
    orders = Order.create(
        [
            ("o1", "c1", 12.345, "paid"),
            ("o2", "c1", 5000.0, "paid"),
        ]
    )

    rows = report(orders).to_spark().orderBy("order_id").collect()

    assert [r.amount_rounded for r in rows] == [12.35, 5000.0]
    assert [r.is_large for r in rows] == [False, True]


# --8<-- [end:test]


def from_crm(spark: SparkSession) -> MailingListEntry:
    # --8<-- [start:narrow]
    crm = spark.read.table("crm.customers")  # dozens of columns
    contacts = Contact.from_df(crm)  # keeps name and email
    entries = mailing_list(contacts)
    # --8<-- [end:narrow]
    return entries
