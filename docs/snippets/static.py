# pyright: reportUnnecessaryTypeIgnoreComment=true
# mypy: warn-unused-ignores

"""Static checking examples, pulled into the docs pages by pymdownx.snippets.

Checked with pyright and mypy by tests/test_typecheck.py. The lines the page shows as
"# type error" are checked here with "# type: ignore".
"""

# --8<-- [start:models]
import typespark as ts
import typespark.functions as tsf


class Person(ts.DataFrame):
    name: ts.String
    age: ts.Int


class Adult(ts.DataFrame):
    name: ts.String
    can_vote: ts.Bool


class Order(ts.DataFrame):
    order_id: ts.String
    amount: ts.Double


# --8<-- [end:models]


def adults(people: Person) -> Adult:
    return Adult(
        people, name=people.name, can_vote=people.age >= 18
    )


def mistakes(people: Person, orders: Order) -> None:
    print(people.aeg)  # type: ignore
    Adult(people, name=people.name)  # type: ignore
    Adult(people, name=people.name, can_vote=people.age)  # type: ignore
    vote = people.age >= 18
    Adult(people, name=people.name, can_vote=vote, x=vote)  # type: ignore
    tsf.upper(people.age)  # type: ignore
    tsf.date_trunc("DAYS", people.age)  # type: ignore
    adults(orders)  # type: ignore
