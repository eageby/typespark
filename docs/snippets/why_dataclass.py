# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Plain dataclass side of the Why TypeSpark comparison.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

# --8<-- [start:dataclass]
from dataclasses import dataclass, field


@dataclass(frozen=True)
class OrderRow:
    """One order."""

    order_id: str
    """Order number"""
    amount: float
    status: str = "open"
    tags: list[str] = field(default_factory=list)


# --8<-- [end:dataclass]
