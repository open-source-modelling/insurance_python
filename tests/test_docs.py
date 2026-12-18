"""Run the examples on the documentation pages and check that they print what the pages show."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "docs" / "models").glob("*.md"))

# A python block followed by a text block: the text block is the output the page shows
EXAMPLE = re.compile(r"```python\n(.*?)```\s*```text\n(.*?)```", re.S)


def examples():
    for page in PAGES:
        for number, match in enumerate(EXAMPLE.finditer(page.read_text(encoding="utf-8")), start=1):
            yield pytest.param(match.group(1), match.group(2), id=f"{page.stem}-{number}")


def test_every_page_has_an_example():
    assert PAGES, "docs/models is missing"
    for page in PAGES:
        assert EXAMPLE.search(page.read_text(encoding="utf-8")), f"{page.name} has no example with output"


@pytest.mark.parametrize("code, expected", list(examples()))
def test_page_example_prints_what_the_page_shows(code, expected, tmp_path):
    env = dict(os.environ, MPLBACKEND="Agg")
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, env=env, timeout=600
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == expected.split()
