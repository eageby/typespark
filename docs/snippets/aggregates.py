# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Aggregates examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:models]
import typespark as ts
import typespark.functions as tsf


class Sale(ts.DataFrame):
    shop: ts.String
    product: ts.String
    amount: ts.Double
    quantity: ts.Int


class ShopTotal(ts.DataFrame):
    shop: ts.String
    revenue: ts.Double
    units: ts.Long
    products: ts.Array[ts.String]


# --8<-- [end:models]


def grouped(sales: Sale) -> ShopTotal:
    # --8<-- [start:grouped]
    totals = ShopTotal(
        sales,
        shop=sales.shop.group(),  # group key
        revenue=tsf.sum(sales.amount),  # Double
        units=tsf.sum(sales.quantity),  # Long: sum of Int
        products=tsf.collect_set(sales.product),  # Array[String]
    )
    # --8<-- [end:grouped]
    return totals


# --8<-- [start:global-model]
class Totals(ts.DataFrame):
    revenue: ts.Double
    sales: ts.Long


# --8<-- [end:global-model]


def global_(sales: Sale) -> Totals:
    # --8<-- [start:global]
    # One row: no group keys
    totals = Totals(
        sales,
        revenue=tsf.sum(sales.amount),
        sales=tsf.count(sales.amount),
    )
    # --8<-- [end:global]
    return totals


class ShopRevenue(ts.DataFrame):
    shop: ts.String
    revenue: ts.Double


def expressions(sales: Sale) -> ShopRevenue:
    # --8<-- [start:expressions]
    key = tsf.upper(sales.shop)  # transform the key, then group
    total = tsf.coalesce(tsf.sum(sales.amount), ts.Double(0.0))
    revenue = ShopRevenue(
        sales,
        shop=key.group(),
        revenue=tsf.round(total, 2),
    )
    # --8<-- [end:expressions]
    return revenue


# --8<-- [start:ratio-models]
class ShopSums(ts.DataFrame):
    shop: ts.String
    revenue: ts.Double
    units: ts.Long


class ShopPrice(ts.DataFrame):
    shop: ts.String
    avg_unit_price: ts.Double


# --8<-- [end:ratio-models]


# --8<-- [start:ratio]
def avg_unit_price(sales: Sale) -> ShopPrice:
    sums = ShopSums(
        sales,
        shop=sales.shop.group(),
        revenue=tsf.sum(sales.amount),
        units=tsf.sum(sales.quantity),
    )
    return ShopPrice(
        sums,
        shop=sums.shop,
        avg_unit_price=sums.revenue / ts.Double(sums.units),
    )


# --8<-- [end:ratio]
