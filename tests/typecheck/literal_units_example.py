# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Unit, format, day and join-type arguments only accept Spark's documented values.

Checked with pyright and mypy by tests/test_typecheck.py. Lines marked
`# type: ignore` must produce an error in both checkers.
"""

import typespark as ts
import typespark.functions as tsf


class Events(ts.DataFrame):
    at: ts.Timestamp
    on: ts.Date
    n: ts.Integer


def valid(e: Events) -> None:
    tsf.timestamp_add("DAY", e.n, e.at)
    tsf.timestamp_add("DAYOFYEAR", e.n, e.at)
    tsf.timestamp_diff("HOUR", e.at, e.at)
    tsf.date_trunc("MICROSECOND", e.at)
    tsf.trunc(e.on, "MM")
    tsf.next_day(e.on, "MON")
    e.join(e, "n", "leftouter")
    e.join(e, "n", how="left_anti")


def unit_alias(unit: tsf.TimeUnit, e: Events) -> ts.Int:
    return tsf.timestamp_diff(unit, e.at, e.at)


def join_alias(how: ts.JoinType, e: Events) -> ts.DataFrame:
    return e.join(e, "n", how)


def typo(e: Events) -> None:
    tsf.timestamp_add("DAYS", e.n, e.at)  # type: ignore


def lowercase_unit(e: Events) -> None:
    tsf.date_trunc("day", e.at)  # type: ignore


def dayofyear_not_a_diff_unit(e: Events) -> None:
    tsf.timestamp_diff("DAYOFYEAR", e.at, e.at)  # type: ignore


def timestamp_format_on_a_date(e: Events) -> None:
    tsf.trunc(e.on, "HOUR")  # type: ignore


def day_name_typo(e: Events) -> None:
    tsf.next_day(e.on, "MONDAYS")  # type: ignore


def unknown_join_type(e: Events) -> None:
    e.join(e, "n", "full-outer")  # type: ignore
