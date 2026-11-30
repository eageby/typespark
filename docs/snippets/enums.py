# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Enums and Literal types examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

from pyspark.sql import DataFrame

# isort: split
# --8<-- [start:model]
from typing import Literal

import typespark as ts


class Ticket(ts.DataFrame):
    status: ts.StringOf[Literal["open", "closed"]]
    priority: ts.IntOf[Literal[1, 2, 3]]


# --8<-- [end:model]


class Raw(ts.DataFrame):
    priority_code: ts.Int


def filters(raw_df: DataFrame) -> None:
    # --8<-- [start:filters]
    tickets = Ticket.from_df(raw_df)
    tickets.filter(tickets.status == "open")  # ok
    tickets.filter(tickets.priority.isin(1, 3))  # ok
    # --8<-- [end:filters]

    # Shown as "# type error" lines after the filters snippet:
    tickets.filter(tickets.status == "opne")  # type: ignore
    tickets.filter(tickets.priority.isin(1, 4))  # type: ignore


def vouch(tickets: Ticket, raw: Raw) -> None:
    # Shown as a "# type error" line before the vouch snippet:
    tickets.filter(tickets.priority == raw.priority_code)  # type: ignore

    # --8<-- [start:vouch]
    vouched = ts.IntOf[Literal[1, 2, 3]](raw.priority_code)
    tickets.filter(tickets.priority == vouched)  # ok
    # --8<-- [end:vouch]
