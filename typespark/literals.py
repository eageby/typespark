"""Literal types: Python literal values, and the closed value sets Spark accepts.

The unit/format/day sets were checked against Spark 3.5, 4.0 and 4.3; Spark accepts
them case-insensitively, but typespark takes the documented spelling: uppercase for
units, formats and days, lowercase for join types.
"""

from typing import Literal

LiteralType = str | int | float | bool | None

TimeUnit = Literal[
    "YEAR",
    "QUARTER",
    "MONTH",
    "WEEK",
    "DAY",
    "HOUR",
    "MINUTE",
    "SECOND",
    "MILLISECOND",
    "MICROSECOND",
]
"""Units for ``tsf.timestamp_diff``."""

TimestampAddUnit = TimeUnit | Literal["DAYOFYEAR"]
"""Units for ``tsf.timestamp_add``."""

TruncFormat = Literal["YEAR", "YYYY", "YY", "QUARTER", "MONTH", "MON", "MM", "WEEK"]
"""Formats for ``tsf.trunc`` (date granularity)."""

DateTruncFormat = (
    TruncFormat
    | Literal["DAY", "DD", "HOUR", "MINUTE", "SECOND", "MILLISECOND", "MICROSECOND"]
)
"""Formats for ``tsf.date_trunc`` (timestamp granularity)."""

DayOfWeek = Literal[
    "MO", "MON", "MONDAY",
    "TU", "TUE", "TUESDAY",
    "WE", "WED", "WEDNESDAY",
    "TH", "THU", "THURSDAY",
    "FR", "FRI", "FRIDAY",
    "SA", "SAT", "SATURDAY",
    "SU", "SUN", "SUNDAY",
]  # fmt: skip
"""Days for ``tsf.next_day``."""

JoinType = Literal[
    "inner",
    "cross",
    "outer", "full", "fullouter", "full_outer",
    "left", "leftouter", "left_outer",
    "right", "rightouter", "right_outer",
    "semi", "leftsemi", "left_semi",
    "anti", "leftanti", "left_anti",
]  # fmt: skip
"""Join types for ``DataFrame.join(how=...)``."""
