# pyright: reportUnnecessaryTypeIgnoreComment=true

"""Typed explode(access) usage, checked with pyright by tests/test_typecheck.py.

Lines marked `# type: ignore` must produce an error.
"""

import typespark as ts
import typespark.functions as tsf


class Area(ts.Struct):
    id: ts.String
    value: ts.Double


class Building(ts.DataFrame):
    building_id: ts.String
    areas: ts.Array[Area]


class BuildingArea(ts.DataFrame):
    building_id: ts.String
    area_id: ts.String
    value: ts.Double
    area: Area


def flatten(df: Building) -> BuildingArea:
    return BuildingArea(
        df,
        building_id=df.building_id,
        area_id=df.areas.explode(lambda a: a.id),
        value=df.areas.explode(lambda a: tsf.round(a.value, 2)),
        area=df.areas.explode(),
    )


def element_type(df: Building) -> None:
    whole: Area = df.areas.explode()
    area_id: ts.String = df.areas.explode(lambda a: a.id)
    _ = (whole, area_id)


def wrong_field_type(df: Building) -> None:
    BuildingArea(
        df,
        building_id=df.building_id,
        area_id=df.areas.explode(lambda a: a.value),  # type: ignore
        value=df.areas.explode(lambda a: a.value),
        area=df.areas.explode(),
    )


def access_must_return_column(df: Building) -> None:
    df.areas.explode(lambda a: "id")  # type: ignore
