"""Measure the AI policy rules against two public sets of labels.

Nothing here is needed to use mergeodds. Run it after a change to
``src/mergeodds/policy.py`` to see what the change did:

    python tools/check_policy_rules.py

1. The curated list melissawm/open-source-ai-contribution-policies links to
   policy files and says for each one whether AI is allowed and whether its use
   has to be disclosed. The rules were written against these files, so this
   number is in-sample. The list links to branches, so the files can change and
   the number can drift.

2. ai-policy-map ("AI Contribution Policy Map" by Wei-Lun Li, CC BY 4.0) holds
   reviewed verdicts for a few hundred repositories, each with the files and
   commits it was read from. The repositories that are not in the curated list
   are split in two by a hash of their name:

   * the "look" half may be read to improve the rules (``--show-look``);
   * the "sealed" half is only ever counted. Once its files or its
     disagreements have been read it is no longer a test, so this script never
     prints them. ``--skip-sealed`` leaves it out, so that it is not counted
     after every draft of a rule change. Six of its repositories were read
     after all (``READ_AFTER_ALL``), so it is also scored without them.

   Each label is scored on its own: banned against ban, allowed_with_disclosure
   against disclosure required, not_stated against none found, and allowed
   against allowed or allowed with human review, because ai-policy-map counts
   "you must understand or test it" as allowed. human_text_only and
   needs_review have no counterpart and are listed only. The labels are not
   ground truth, so the result is agreement between two readers and not
   accuracy.

Both lists are read at a fixed commit. ai-policy-map names a commit for every
file, so those files do not change. The curated list links to branches, so its
files are read as they are on the day of the run. Only the files the two lists
name are read. A report can find more files in a repository by their names,
and that is not measured here.

Files come from raw.githubusercontent.com, which needs no token and does not
count against the API rate limit, and are kept in a cache folder. The first run
downloads about 800 files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

from mergeodds import policy
from mergeodds.collect import classify_path
from mergeodds.github import GitHub, GitHubError, default_cache_dir

CURATED = ("melissawm", "open-source-ai-contribution-policies")
CURATED_COMMIT = "53f9a970629c1dbb7cd8f75b9847db3011e6ee0d"
POLICY_MAP = ("b84330808", "ai-policy-map")
POLICY_MAP_COMMIT = "c93fba32f015f06d87d5e91e11d9a21a645953db"

_BLOB = re.compile(r"https://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/([^)#?\s]+)")
_POLICY_KINDS = {
    policy.KIND_CONTRIBUTING,
    policy.KIND_AGENTS,
    policy.KIND_PR_TEMPLATE,
    policy.KIND_AI_POLICY,
}
_THEIR_KINDS = {
    "contributing": policy.KIND_CONTRIBUTING,
    "agents": policy.KIND_AGENTS,
    "pr_template": policy.KIND_PR_TEMPLATE,
    "ai_policy": policy.KIND_AI_POLICY,
}
# The files mergeodds reads from the owner's ".github" repository.
_OWNER_PATHS = {
    "CONTRIBUTING.md",
    ".github/CONTRIBUTING.md",
    "docs/CONTRIBUTING.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/pull_request_template.md",
    "AI_POLICY.md",
    ".github/AI_POLICY.md",
}
# The verdicts that agree with each ai-policy-map label. An empty tuple: none does.
_COUNTERPART: dict[str, tuple[str, ...]] = {
    "banned": (policy.BAN,),
    "allowed_with_disclosure": (policy.DISCLOSURE,),
    "allowed": (policy.ALLOWED, policy.REVIEW),
    "not_stated": (policy.NONE_FOUND,),
    "human_text_only": (),
    "needs_review": (),
}


class Downloads:
    """Cached downloads from the raw file host, with a short pause between new ones."""

    def __init__(self, cache_dir: Path, offline: bool):
        self.gh = GitHub(cache_dir=cache_dir, max_age=timedelta(days=90), offline=offline)
        self.missing = 0

    def text(self, url: str) -> str | None:
        try:
            reply = self.gh.get(url, text=True, allow_404=True)
        except GitHubError:
            self.missing += 1
            return None
        if not reply.from_cache:
            time.sleep(0.05)
        return reply.data if reply.status == 200 else None

    def file(self, owner: str, repo: str, ref: str, path: str) -> str | None:
        return self.text(f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}")


def kind_for(path: str, stated: str | None = None) -> str:
    """The kind a report gives this file.

    A report would not read some of the files the label sets cite. Such a file
    gets the kind its label set states, or else the nearest kind by its name.
    """
    kind = classify_path(path)
    if kind in _POLICY_KINDS:
        return kind
    if stated in _THEIR_KINDS:
        return _THEIR_KINDS[stated]
    dedicated = policy.is_dedicated_policy_path(path)
    return policy.KIND_AI_POLICY if dedicated else policy.KIND_CONTRIBUTING


def print_table(table: Counter[tuple[str, str]], left: str, right: str) -> None:
    for (theirs, ours), count in sorted(table.items()):
        print(f"    {left} {theirs:28} {right} {ours:28} {count}")


def print_labels(table: Counter[tuple[str, str]], counterpart: dict[str, tuple[str, ...]]) -> None:
    """Agreement for each label on its own, and over the labels that have a counterpart."""
    agreed = scored = 0
    for label in sorted({theirs for theirs, _ours in table}):
        total = sum(count for (theirs, _ours), count in table.items() if theirs == label)
        accepted = counterpart.get(label, ())
        if not accepted:
            print(f"    {label:28} no counterpart, {total} listed only")
            continue
        same = sum(table[(label, ours)] for ours in accepted)
        agreed += same
        scored += total
        print(f"    {label:28} {' or '.join(accepted):45} {same} of {total}")
    print(f"    {'all labels with a counterpart':28} {'':45} {agreed} of {scored}")


# ------------------------------------------------------------- curated list


def curated_rows(downloads: Downloads) -> list[dict[str, str]]:
    """One row per policy file that the list links to inside a repository."""
    text = downloads.file(*CURATED, CURATED_COMMIT, "README.md")
    if text is None:
        raise SystemExit("The curated list could not be read.")
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 6 or line.startswith(("Project", "---")):
            continue
        link = _BLOB.search(cells[1])
        if not link:
            continue
        owner, repo, ref, path = link.groups()
        rows.setdefault(
            (owner, repo, path),
            {
                "owner": owner,
                "repo": repo,
                "ref": ref,
                "path": path,
                "allowed": cells[2],
                "disclosure": cells[3],
            },
        )
    return list(rows.values())


def expected_verdict(row: dict[str, str]) -> str:
    if row["allowed"].startswith("No"):
        return policy.BAN
    if row["disclosure"].startswith("Yes"):
        return policy.DISCLOSURE
    return policy.REVIEW


def check_curated(downloads: Downloads, rows: list[dict[str, str]], show: bool) -> None:
    table: Counter[tuple[str, str]] = Counter()
    wrong = []
    for row in rows:
        text = downloads.file(row["owner"], row["repo"], row["ref"], row["path"])
        if text is None:
            continue
        names = (row["owner"], row["repo"])
        result = policy.classify([(row["path"], text, kind_for(row["path"]))], names=names)
        expected = expected_verdict(row)
        table[(expected, result.verdict)] += 1
        if result.verdict != expected:
            wrong.append((row, expected, result))
    total = sum(table.values())
    same = sum(count for (theirs, ours), count in table.items() if theirs == ours)
    print(
        f"Curated list at {CURATED_COMMIT[:7]}: {total} policy files, expected verdict for {same}"
    )
    print_table(table, "expected", "got")
    print("  by expected verdict:")
    print_labels(table, {verdict: (verdict,) for verdict, _got in table})
    if show:
        for row, expected, result in wrong:
            print(f"\n  {row['owner']}/{row['repo']} {row['path']}: expected {expected}")
            show_matches(result)


# ------------------------------------------------------------ ai-policy-map


# Repositories of the sealed half whose files were read after all. Reviews reported misread
# sentences in neovim, zed, curl and scikit-learn, and bevy and godot are in a set of games
# that was used to check the word "AI". Rules were changed for some of them.
READ_AFTER_ALL = frozenset(
    {
        "bevyengine/bevy",
        "curl/curl",
        "godotengine/godot",
        "neovim/neovim",
        "scikit-learn/scikit-learn",
        "zed-industries/zed",
    }
)


def half(repo: str) -> str:
    digest = hashlib.sha256(("split:" + repo.lower()).encode()).hexdigest()
    return "look" if int(digest, 16) % 2 == 0 else "sealed"


def read_by_mergeodds(row: dict[str, Any], source: dict[str, Any]) -> bool:
    """Would a report read this file? Its own repository by path, the owner's by a fixed list."""
    owner = row["repo"].split("/")[0].lower()
    where = source.get("repo", row["repo"]).lower()
    if where == row["repo"].lower():
        return classify_path(source["path"]) in _POLICY_KINDS
    return where == f"{owner}/.github" and source["path"] in _OWNER_PATHS


def files_for(downloads: Downloads, row: dict[str, Any], as_mergeodds: bool) -> list[tuple]:
    """The files of one repository, as ``(name, text, kind)`` for ``policy.classify``."""
    cited = {item.get("path") for item in row["ai_policy"].get("evidence") or []}
    files = []
    for source in row.get("sources") or []:
        if as_mergeodds and not read_by_mergeodds(row, source):
            continue
        if not as_mergeodds and source["kind"] == "readme" and source["path"] not in cited:
            continue
        link = _BLOB.match(source["url"])
        text = downloads.file(*link.groups()) if link else None
        if text is None:
            continue
        home = source.get("repo", row["repo"])
        name = source["path"] if home == row["repo"] else f"{home}: {source['path']}"
        files.append((name, text, kind_for(source["path"], source["kind"])))
    return files


def check_half(
    downloads: Downloads, rows: list[dict[str, Any]], as_mergeodds: bool, label: str, show: bool
) -> None:
    table: Counter[tuple[str, str]] = Counter()
    # The same without the repositories that were read although their half is sealed.
    unread: Counter[tuple[str, str]] = Counter()
    wrong = []
    for row in rows:
        files = files_for(downloads, row, as_mergeodds)
        result = policy.classify(files, names=tuple(row["repo"].split("/")))
        theirs = row["ai_policy"]["value"]
        table[(theirs, result.verdict)] += 1
        if row["repo"].lower() not in READ_AFTER_ALL:
            unread[(theirs, result.verdict)] += 1
        if result.verdict not in _COUNTERPART.get(theirs, ()):
            wrong.append((row, result))
    print(f"  {label}: {sum(table.values())} repositories")
    print_table(table, "theirs", "mergeodds")
    print("  by label:")
    print_labels(table, _COUNTERPART)
    if unread != table:
        left_out = sum(table.values()) - sum(unread.values())
        print(
            f"  {label}, without the {left_out} that were read: {sum(unread.values())} repositories"
        )
        print_table(unread, "theirs", "mergeodds")
        print("  by label:")
        print_labels(unread, _COUNTERPART)
    if show:
        for row, result in wrong:
            print(f"\n  {row['repo']}: theirs {row['ai_policy']['value']}, ours {result.verdict}")
            show_matches(result)


def show_matches(result: policy.PolicyResult) -> None:
    matches = [m for m in result.matches if m.category != policy.MENTION] or result.matches
    for match in matches[:6]:
        print(f"      {match.category:22} {match.rule:24} {match.path} line {match.line}")
        print(f"        {match.quote[:200]}")


def check_policy_map(
    downloads: Downloads, curated: set[str], show_look: bool, skip_sealed: bool = False
) -> None:
    text = downloads.file(*POLICY_MAP, POLICY_MAP_COMMIT, "data/policies.json")
    if text is None:
        raise SystemExit("The ai-policy-map data could not be read.")
    rows = json.loads(text)
    reviewed = [row for row in rows if row["ai_policy"]["status"] == "reviewed"]
    unseen = [row for row in reviewed if row["repo"].lower() not in curated]
    print(
        f"\nai-policy-map at {POLICY_MAP_COMMIT[:7]}: {len(rows)} repositories, {len(reviewed)} "
        f"reviewed, {len(unseen)} of them not in the curated list"
    )
    for name in ("look", "sealed"):
        part = [row for row in unseen if half(row["repo"]) == name]
        if name == "sealed" and skip_sealed:
            print(f"\n sealed half: {len(part)} repositories, not counted (--skip-sealed)")
            continue
        # The sealed half is counted and never shown.
        show = show_look and name == "look"
        print(f"\n {name} half")
        check_half(downloads, part, True, "the files mergeodds reads", show)
        check_half(downloads, part, False, "the files ai-policy-map cites", False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=default_cache_dir() / "rule-check",
        help="where downloaded files are kept (default: %(default)s)",
    )
    parser.add_argument("--offline", action="store_true", help="use only files in the cache")
    parser.add_argument(
        "--show-look",
        action="store_true",
        help="print the disagreements of the curated list and of the look half",
    )
    parser.add_argument(
        "--skip-sealed",
        action="store_true",
        help="do not count the sealed half, for drafts of a rule change",
    )
    args = parser.parse_args(argv)
    downloads = Downloads(args.cache_dir, args.offline)
    rows = curated_rows(downloads)
    check_curated(downloads, rows, args.show_look)
    curated = {f"{row['owner']}/{row['repo']}".lower() for row in rows}
    check_policy_map(downloads, curated, args.show_look, args.skip_sealed)
    gh = downloads.gh
    print(f"\n{gh.network_requests} downloads, {gh.cache_hits} files from the cache.")
    if downloads.missing:
        print(f"{downloads.missing} files could not be read, so the counts above are incomplete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
