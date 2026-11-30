"""The README example must match the type-checked docs snippet.

README.md can't include files (GitHub and PyPI render it as is), so its example
is a copy of docs/snippets/home.py's ``example`` section, which
tests/test_typecheck.py checks with pyright and mypy. This keeps the copy exact.
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _section(text: str, name: str) -> str:
    match = re.search(
        rf"^[^\n]*--8<-- \[start:{name}\][^\n]*\n(.*?)^[^\n]*--8<-- \[end:{name}\]",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match, f"section {name!r} not found"
    return match.group(1)


def _normalize(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.strip().splitlines())


def test_readme_example_matches_docs_snippet() -> None:
    snippet = (ROOT / "docs" / "snippets" / "home.py").read_text()
    expected = _section(snippet, "example")

    intro = _section((ROOT / "README.md").read_text(), "intro")
    blocks = re.findall(r"```python\n(.*?)```", intro, re.DOTALL)
    assert len(blocks) == 1, "expected one python block in the README intro"

    assert _normalize(blocks[0]) == _normalize(expected)
