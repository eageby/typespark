# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Aliases examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:df-alias]
import typespark as ts


class Account(ts.DataFrame):
    account_id: ts.String = ts.field(df_alias="ACCT_NO")
    name: ts.String


# --8<-- [end:df-alias]


# --8<-- [start:init-alias]
import typespark as ts


class Customer(ts.DataFrame):
    name: ts.String


class Contact(ts.DataFrame):
    full_name: ts.String = ts.field(alias="name")


def contacts(customers: Customer) -> Contact:
    # The keyword is name
    contact = Contact(customers, name=customers.name)
    return contact  # contact.full_name, Spark column full_name


# --8<-- [end:init-alias]


def wrong_keyword(customers: Customer) -> Contact:
    return Contact(customers, full_name=customers.name)  # type: ignore
