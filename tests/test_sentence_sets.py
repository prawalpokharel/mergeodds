"""The sentence sets in tools/sentences and the script that scores them."""

import importlib.util
import json
from pathlib import Path

import pytest

from mergeodds import gates, policy

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SETS = sorted((TOOLS / "sentences").glob("*.json"))
VERDICTS = {
    policy.BAN,
    policy.DISCLOSURE,
    policy.REVIEW,
    policy.ALLOWED,
    policy.UNCLEAR,
    policy.NONE_FOUND,
}
STATUSES = {gates.FOUND, gates.NOT_FOUND, gates.NOT_REQUIRED, gates.MENTIONED}


def script():
    spec = importlib.util.spec_from_file_location("check_sentences", TOOLS / "check_sentences.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases(name):
    return json.loads((TOOLS / "sentences" / name).read_text(encoding="utf-8"))["cases"]


def test_both_sets_are_shipped():
    assert [path.name for path in SETS] == ["ai_policy.json", "dco_cla.json"]


@pytest.mark.parametrize("path", SETS, ids=lambda path: path.stem)
def test_every_case_names_a_known_answer_and_file(path):
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["note"].strip()
    known = script().FILES
    for case in content["cases"]:
        assert case["file"] in known
        assert case["text"].strip()
        if case["about"] == "ai":
            assert case["expected"] in VERDICTS
        else:
            assert case["about"] in ("dco", "cla")
            assert case["expected"] in STATUSES


def firm_wrong(name):
    check = script()
    return [
        case["text"][:60]
        for case in cases(name)
        if (got := check.answer(case)) != case["expected"] and got not in check.CAUTIOUS
    ]


def test_the_ai_set_gives_no_confident_wrong_answer():
    assert firm_wrong("ai_policy.json") == []


def test_the_dco_and_cla_set_gives_no_more_confident_wrong_answers_than_at_its_first_score():
    assert len(firm_wrong("dco_cla.json")) <= 7
