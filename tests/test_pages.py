"""The README and the PyPI page: one story, true to the code, and no blank left in a release."""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README, PYPI, CHOICES, TIMES, CHANGELOG = ((ROOT / f).read_text() for f in ("README.md", "PYPI.md", "docs/CHOICES.md", "docs/TIMES.md", "CHANGELOG.md"))


def rows(page, first):
    """The cells of the table whose header starts with ``first``."""
    lines = page.splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith(f"| {first}"))
    out = []
    for line in lines[at + 2:]:
        if not line.startswith("|"):
            return out
        out.append([c.strip() for c in line.strip("|").split("|")])


def test_both_pages_open_with_the_same_command_and_table():
    blocks = [re.search(r"```bash\n(.*?)```", page, re.S).group(1) for page in (README, PYPI)]
    assert blocks[0] == blocks[1] and rows(README, "Your card") == rows(PYPI, "Your card")


def test_the_picks_are_the_ones_the_choice_makes():
    """docs/CHOICES.md is held to the code by test_choose.py; the pages are held to it."""
    table = {card: (short, long) for card, _, short, long, _ in rows(CHOICES, "card, GB") if "refused" not in short}
    for card, pick, _ in rows(README, "Your card"):
        assert table[card.removesuffix(" GB")] == (pick, pick)


def test_the_times_have_a_source_that_says_how_they_were_taken():
    assert [r[0] for r in rows(TIMES, "Card")] == [r[0] for r in rows(README, "Your card")]
    for page in (README, PYPI):
        assert "docs/TIMES.md" in page and "1,750" in page and "100 tool calls" in page and "1,024 tokens" in page
    assert "1,750" in TIMES and "right out of 100" in TIMES and "1,024 tokens" in TIMES


@pytest.mark.parametrize("page", [README, PYPI], ids=["readme", "pypi"])
def test_every_file_linked_is_there(page):
    linked = re.findall(r"github\.com/pjordanandrsn/loggetta/blob/main/([^)>\s]+)", page) + re.findall(r"\]\((?!http|#)([^)]+)\)", page)
    assert linked and [f for f in linked if not (ROOT / f).exists()] == []


def test_the_pypi_page_links_in_full():
    assert not re.search(r"\]\((?!http)", PYPI)                 # PyPI resolves no path within the repository


@pytest.mark.parametrize("page", [README, PYPI], ids=["readme", "pypi"])
def test_every_option_named_exists(page, capsys):
    from loggetta.cli import main

    known = ""
    for command in ("train", "plan", "execute", "inspect"):
        with pytest.raises(SystemExit):
            main([command, "--help"])
        known += capsys.readouterr().out
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]+", re.sub(r"pip install.*|--index-url", "", page)))
    assert named and [o for o in sorted(named) if not re.search(rf"{o}(?![a-z-])", known)] == []


def test_a_release_leaves_no_blank():
    if "(not released yet)" in CHANGELOG:                       # the date is the last thing to go in, after the figures
        pytest.skip("the figures of the next release are still to be measured")
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts" / "check_release.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    pages = check.texts()                                       # the same pages, and the same search, as before publishing
    assert {"README.md", "PYPI.md", "CHANGELOG.md", "docs/TIMES.md", "docs/TRAINING.md"} <= pages.keys() and check.blanks(pages) == []
