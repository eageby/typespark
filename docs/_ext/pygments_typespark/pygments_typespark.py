"""Pygments lexer for the docs: Python with VS Code-like name roles.

Pygments' Python lexer tags almost every identifier as a plain ``Name``, so
classes, calls, attributes and parameters all render in one colour. Editors
like VS Code colour them by role (semantic highlighting). This lexer re-tags
``Name`` tokens with simple rules that fit how the docs examples are written:

- CamelCase names → ``Name.Class`` (``Order``, ``ts.String``)
- a name followed by ``(`` → ``Name.Function`` (calls and method calls)
- a name after ``.`` → ``Name.Attribute``
- import aliases and their uses → ``Name.Namespace`` (``ts``, ``F``)
- ``def`` / ``lambda`` parameters and their uses → ``Name.Variable.Magic``
  (rendered as parameters), keyword arguments ``name=`` → ``Name.Label``
- ALL_CAPS names → ``Name.Constant``
- ``def`` / ``class`` / ``lambda`` → ``Keyword.Declaration``

Registered under the alias ``tspython``; mkdocs.yml maps ``python`` code
blocks to it with ``pymdownx.highlight``'s ``extend_pygments_lang``.
"""

from collections.abc import Iterator
from typing import ClassVar

from pygments.lexers.python import PythonLexer
from pygments.token import Keyword, Name, Operator, Punctuation, Text, _TokenType

Param = Name.Variable.Magic
KwArg = Name.Label

_DECLARATIONS = {"def", "class", "lambda"}

# Module aliases the docs use, often in snippets that don't show the import.
_KNOWN_MODULES = {"ts", "tsf", "F", "T", "pyspark", "attrs"}


def _is_camel(value: str) -> bool:
    return value[:1].isupper() and not value.isupper()


def _is_constant(value: str) -> bool:
    return len(value) > 1 and value.isupper()


class TypeSparkPythonLexer(PythonLexer):
    name = "TypeSpark Python"
    aliases: ClassVar[list[str]] = ["tspython"]
    filenames: ClassVar[list[str]] = []

    def get_tokens_unprocessed(  # type: ignore[override]
        self, text: str
    ) -> Iterator[tuple[int, _TokenType, str]]:
        tokens = list(super().get_tokens_unprocessed(text))
        significant = [
            i
            for i, (_, tok, val) in enumerate(tokens)
            if tok not in Text and val.strip()
        ]
        position = {i: n for n, i in enumerate(significant)}

        def neighbour(i: int, step: int) -> str:
            n = position[i] + step
            if 0 <= n < len(significant):
                return tokens[significant[n]][2]
            return ""

        modules: set[str] = set(_KNOWN_MODULES)
        params: set[str] = set()
        lambda_params: set[str] = set()
        in_signature = False  # inside a def's parameter list
        in_lambda = False  # between `lambda` and its `:`
        depth = 0  # bracket depth, for keyword arguments
        out: list[tuple[int, _TokenType, str]] = []

        for i, (pos, tok, val) in enumerate(tokens):
            if tok in Keyword and val in _DECLARATIONS:
                tok = Keyword.Declaration
                if val == "def":
                    params = set()
                elif val == "lambda":
                    in_lambda, lambda_params = True, set()
                out.append((pos, tok, val))
                continue

            if tok in Text and "\n" in val:
                in_lambda, lambda_params = False, set()

            if tok is Name.Function and neighbour(i, -1) == "def":
                in_signature = True

            if tok is Punctuation or tok is Operator:
                if val in "([{":
                    depth += 1
                elif val in ")]}":
                    depth -= 1
                    if in_signature and depth == 0:
                        in_signature = False
                elif val == ":" and in_lambda:
                    in_lambda = False
                out.append((pos, tok, val))
                continue

            if tok is Name.Namespace and neighbour(i, -1) == "as":
                modules.add(val)
            if (
                tok is Name
                and neighbour(i, -1) == "as"
                and neighbour(i, -3) == "import"
            ):
                modules.add(val)
                tok = Name.Namespace
            elif tok is Name:
                prev, nxt = neighbour(i, -1), neighbour(i, 1)
                after_dot = prev == "."
                if in_signature and depth == 1 and prev in {"(", ",", "*", "**"}:
                    params.add(val)
                    tok = Param
                elif in_lambda:
                    lambda_params.add(val)
                    tok = Param
                elif after_dot:
                    if _is_camel(val):
                        tok = Name.Class
                    elif nxt == "(":
                        tok = Name.Function
                    else:
                        tok = Name.Attribute
                elif nxt == "=" and depth > 0 and neighbour(i, 2) != "=":
                    tok = KwArg
                elif val in modules:
                    tok = Name.Namespace
                elif val in params or val in lambda_params:
                    tok = Param
                elif _is_constant(val):
                    tok = Name.Constant
                elif _is_camel(val):
                    tok = Name.Class
                elif nxt == "(":
                    tok = Name.Function
            out.append((pos, tok, val))

        yield from out
