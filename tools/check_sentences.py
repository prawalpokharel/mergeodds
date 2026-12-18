"""Score the sentence rules on invented contributing texts.

    python tools/check_sentences.py

``tools/sentences`` holds one set about AI use and one about a DCO or CLA. Each
case is a short text, the kind of file it stands in and the answer its writer
expects. The cases were written without looking at the rules or their tests.
The first score of such a set says how often the rules fail on a wording nobody
tuned them on. Once a miss has been read and the rules were changed for it, the
score only guards against going backwards. The note that is printed with each
set says which of the two it is.

It needs no network and no cache.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mergeodds import policy
from mergeodds.collect import Options, RepoData, SourceFile
from mergeodds.gates import MENTIONED, NOT_FOUND, cla_gate, signoff_gate

SETS = Path(__file__).parent / "sentences"
FILES = {
    "contributing": ("CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
    "pr_template": (".github/PULL_REQUEST_TEMPLATE.md", policy.KIND_PR_TEMPLATE),
    "agents": ("AGENTS.md", policy.KIND_AGENTS),
    "ai_policy": ("AI_POLICY.md", policy.KIND_AI_POLICY),
}
# The answers that claim nothing. A wrong answer of another kind is a firm one.
CAUTIOUS = {policy.UNCLEAR, policy.NONE_FOUND, MENTIONED, NOT_FOUND}
_DAY = datetime(2026, 12, 1, tzinfo=timezone.utc)


def answer(case: dict[str, str]) -> str:
    """The verdict on AI use, or the status of the DCO or CLA gate."""
    path, kind = FILES[case["file"]]
    if case["about"] == "ai":
        return policy.classify([(path, case["text"], kind)]).verdict
    data = RepoData(
        owner="octo",
        name="demo",
        repo={"full_name": "octo/demo", "default_branch": "main"},
        options=Options(_DAY, _DAY),
    )
    data.files = [SourceFile(path, kind, case["text"], "https://example.invalid/")]
    gate = signoff_gate if case["about"] == "dco" else cla_gate
    return gate(data, {}).status


def check(name: str, content: dict[str, Any]) -> None:
    table = Counter((case["about"], case["expected"], answer(case)) for case in content["cases"])
    total = sum(table.values())
    same = sum(n for (_about, expected, got), n in table.items() if expected == got)
    firm = sum(
        n for (_about, expected, got), n in table.items() if expected != got and got not in CAUTIOUS
    )
    print(f"{name}: {same} of {total} as expected, {firm} firm answers that are wrong")
    print(f"  {content['note']}")
    for about, expected in sorted({key[:2] for key in table}):
        row = {got: n for (a, e, got), n in table.items() if (a, e) == (about, expected)}
        others = ", ".join(f"{got} {n}" for got, n in sorted(row.items()) if got != expected)
        share = f"{row.get(expected, 0)} of {sum(row.values())}"
        print(f"    {about:4} {expected:27} {share:10} {others}".rstrip())


def main() -> int:
    for path in sorted(SETS.glob("*.json")):
        check(path.stem, json.loads(path.read_text(encoding="utf-8")))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
