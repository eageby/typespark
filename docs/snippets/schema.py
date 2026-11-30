# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Schema generation examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

from pyspark.sql import SparkSession

# isort: split
# --8<-- [start:model]
import typespark as ts


class Address(ts.Struct):
    city: ts.String
    """City name"""


class Customer(ts.DataFrame):
    customer_id: ts.String
    """Customer number from the CRM"""
    name: ts.String  # Full name
    address: Address
    """Billing address"""


# --8<-- [end:model]


def generate() -> None:
    # --8<-- [start:generate]
    schema = Customer.generate_schema()
    # StructType([
    #     StructField("customer_id", StringType(), True,
    #         {"comment": "Customer number from the CRM"}),
    #     StructField("name", StringType(), True,
    #         {"comment": "Full name"}),
    #     StructField("address", StructType([
    #         StructField("city", StringType(), True,
    #             {"comment": "City name"}),
    #     ]), True, {"comment": "Billing address"}),
    # ])
    # --8<-- [end:generate]
    print(schema)


def create_table(spark: SparkSession) -> None:
    # --8<-- [start:table]
    spark.catalog.createTable(
        "crm.customers", schema=Customer.generate_schema()
    )
    # --8<-- [end:table]
