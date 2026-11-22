from typing import get_origin

from typespark.columns.columns import Column
from typespark.utils import unwrap_type


def is_typed_column_type(tp) -> bool:
    if isinstance(tp, Column):
        return True
    tp = unwrap_type(tp)
    origin = get_origin(tp)
    if origin and (origin is Column or issubclass(origin, Column)):
        return True
    return isinstance(tp, type) and issubclass(tp, Column)
