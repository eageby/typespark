"""Griffe extension: turn reST roles in docstrings into mkdocstrings cross-refs.

The docstrings use Sphinx roles (``:func:`pyspark.sql.functions.ascii```), which
read well in IDE hovers but render as literal text in mkdocstrings. This rewrites
them, at docs build time only, to autorefs links (``[`ascii`][pyspark.sql.functions.ascii]``).
PySpark targets resolve through PySpark's objects.inv (see ``inventories`` in mkdocs.yml).
"""

import re
from typing import Any

import griffe

_ROLE = re.compile(r":(func|meth|class|attr|mod|exc):`~?([\w.]+)`")
_ARG = re.compile(r":arg:`(\w+)`")


def _link(match: re.Match[str]) -> str:
    target = match.group(2)
    if "." not in target:  # bare name: a typespark export, e.g. :class:`Window`
        target = f"typespark.{target}"
    return f"[`{match.group(2)}`][{target}]"


class SphinxRoles(griffe.Extension):
    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        if obj.docstring is not None:
            value = _ROLE.sub(_link, obj.docstring.value)
            obj.docstring.value = _ARG.sub(r"`\1`", value)
