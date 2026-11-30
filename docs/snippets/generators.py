# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Generators examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py.
"""

import pyspark.sql
import pyspark.sql.functions as F

# isort: split
# --8<-- [start:models]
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


# --8<-- [end:models]


# --8<-- [start:typed]
def flatten(df: Building) -> BuildingArea:
    return BuildingArea(
        df,
        building_id=df.building_id,
        area_id=df.areas.explode(lambda a: a.id),
        value=df.areas.explode(lambda a: tsf.round(a.value, 2)),
    )


# --8<-- [end:typed]


def hand_written(
    raw: pyspark.sql.DataFrame,
) -> pyspark.sql.DataFrame:
    # --8<-- [start:raw]
    exploded = raw.select(
        "building_id", F.explode("areas").alias("area")
    )
    flat = exploded.select(
        "building_id",
        F.col("area.id").alias("area_id"),
        F.round("area.value", 2).alias("value"),
    )
    # --8<-- [end:raw]
    return flat


# --8<-- [start:element-model]
class BuildingAreaStruct(ts.DataFrame):
    building_id: ts.String
    area: Area


# --8<-- [end:element-model]


def element(df: Building) -> BuildingAreaStruct:
    # --8<-- [start:element]
    flat = BuildingAreaStruct(
        df,
        building_id=df.building_id,
        area=df.areas.explode(),  # the element itself: an Area
    )
    # --8<-- [end:element]
    return flat


def with_column(df: Building) -> ts.DataFrame:
    # --8<-- [start:with-column]
    # One row per area; the result is a plain ts.DataFrame
    rows = df.withColumn("area", tsf.explode(df.areas))
    # --8<-- [end:with-column]
    return rows
