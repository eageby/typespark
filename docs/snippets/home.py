# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""README / Welcome page example.

README.md carries a copy of the ``example`` section (GitHub and PyPI can't
include files); tests/test_readme.py keeps the copy exact, and
tests/test_typecheck.py checks this file with pyright and mypy.
"""

# --8<-- [start:example]
import typespark as ts
import typespark.functions as tsf


class Person(ts.DataFrame):
    name: ts.String
    age: ts.Int


class Adult(ts.DataFrame):
    full_name: ts.String
    can_vote: ts.Bool


def adults(people: Person) -> Adult:
    return Adult(
        people,
        full_name=tsf.initcap(people.name),  # a typed String
        can_vote=people.age >= 18,  # aliased to "can_vote"
    )


# --8<-- [end:example]


def misspelled(people: Person) -> None:
    print(people.aeg)  # type: ignore


def missing_column(people: Person) -> Adult:
    return Adult(people, full_name=people.name)  # type: ignore
