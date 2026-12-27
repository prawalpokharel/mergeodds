"""Many ways to say the same thing: the verdicts for the texts in fixtures/wordings.txt.

To cover a new wording, add a line to that file.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from helpers import typographic
from mergeodds.policy import (
    ALLOWED,
    BAN,
    DISCLOSURE,
    KIND_AGENTS,
    KIND_AI_POLICY,
    KIND_CONTRIBUTING,
    KIND_PR_TEMPLATE,
    NONE_FOUND,
    REVIEW,
    UNCLEAR,
    classify,
)

WORDINGS = Path(__file__).parent / "fixtures" / "wordings.txt"
README = Path(__file__).parents[1] / "README.md"
FILES = {
    "guide": ("CONTRIBUTING.md", KIND_CONTRIBUTING),
    "template": (".github/PULL_REQUEST_TEMPLATE.md", KIND_PR_TEMPLATE),
    "agents": ("AGENTS.md", KIND_AGENTS),
    "policy": ("AI_POLICY.md", KIND_AI_POLICY),
}
VERDICTS = {
    "ban": BAN,
    "disclosure": DISCLOSURE,
    "review": REVIEW,
    "allowed": ALLOWED,
    "unclear": UNCLEAR,
    "none": NONE_FOUND,
}


class Wording(NamedTuple):
    line: int
    section: str
    verdict: str
    file: str
    text: str


def load() -> list[Wording]:
    wordings = []
    section = ""
    for number, line in enumerate(WORDINGS.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith("## "):
            section = line.removeprefix("## ")
        elif line and not line.startswith("#"):
            # The text may have pipes of its own, in a table.
            verdict, file, text = line.split(" | ", 2)
            text = text.replace("\\n", "\n")
            wordings.append(Wording(number, section, VERDICTS[verdict], file, text))
    return wordings


ALL = load()
# In a section about AI use, "AI changes" are no longer changes to the AI of a game.
MOVABLE = [
    wording
    for wording in ALL
    if wording.file == "guide"
    and "\n" not in wording.text
    and not wording.section.startswith("Other meanings")
]


def verdict_of(file: str, text: str) -> str:
    path, kind = FILES[file]
    return classify([(path, f"{text}\n", kind)], ("octo", "demo")).verdict


def line_of(wording: Wording) -> str:
    return f"{WORDINGS.name}:{wording.line}"


@pytest.mark.parametrize("wording", ALL, ids=line_of)
def test_the_verdict_for_a_wording(wording):
    assert verdict_of(wording.file, wording.text) == wording.verdict


@pytest.mark.parametrize(
    "wording",
    [wording for wording in ALL if typographic(wording.text) != wording.text],
    ids=line_of,
)
def test_typographic_characters_do_not_change_the_verdict(wording):
    assert verdict_of(wording.file, typographic(wording.text)) == wording.verdict


@pytest.mark.parametrize("wording", MOVABLE, ids=line_of)
def test_the_file_and_the_heading_do_not_turn_a_sentence_into_another_rule(wording):
    read = {
        wording.verdict,
        verdict_of("guide", f"# Guide\n\n## AI policy\n\n{wording.text}"),
        verdict_of("guide", f"## Pull requests\n\n- Be kind.\n- {wording.text}"),
        verdict_of("policy", f"# AI policy\n\n{wording.text}"),
        verdict_of("template", f"<!-- {wording.text} -->\n\n## Summary"),
    }
    assert len(read - {UNCLEAR, NONE_FOUND}) <= 1
    if wording.verdict in (UNCLEAR, NONE_FOUND):
        assert read <= {UNCLEAR, NONE_FOUND}


@pytest.mark.parametrize(
    "wording",
    [
        wording
        for wording in ALL
        if wording.section == "A disclosure rule beside something that is not asked for"
        or wording.text == "We neither ban AI tools nor require disclosure."
    ],
    ids=line_of,
)
def test_what_is_not_asked_for_is_read_the_same_in_a_contributing_guide(wording):
    text = f"# Contributing\n\nRun the tests before you push.\n\n## AI\n\n{wording.text}"
    assert verdict_of(wording.file, text) == wording.verdict


def known_misreadings() -> list[list[str]]:
    table = README.read_text(encoding="utf-8").split("| sentence | verdict | right would be |\n")[1]
    rows = table.split("\n\n")[0].splitlines()[1:]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]


@pytest.mark.parametrize("sentence, verdict, right", known_misreadings())
def test_the_misreadings_in_the_readme_are_still_there(sentence, verdict, right):
    # When a rule is fixed, take the row out of the README.
    assert verdict != right
    path, kind = FILES["guide"]
    assert classify([(path, sentence, kind)]).label.split(",")[0] == verdict
