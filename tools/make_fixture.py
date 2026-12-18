"""Copy the cached responses one report reads into a small, sanitised cache for the tests.

The source is a normal mergeodds cache that already holds a real run. The copy
keeps the structure and every number, and changes four things:

* logins of people become ``user-001``, ``user-002`` and so on (bots keep their names),
  in the structured fields and in ``@mentions`` inside bot comments;
* bot comments are cut at their first HTML tag;
* pull request titles become ``pull request <number>``;
* the text of each document is replaced by a stand-in file given with ``--doc``,
  because the originals belong to their projects.

Example:

    python tools/make_fixture.py marshmallow-code/marshmallow \
        --since 2026-07-15 --now 2026-12-04T12:45:00Z --out tests/fixtures/cache \
        --doc AI_POLICY.md=tests/fixtures/docs/ai_policy.md \
        --doc CONTRIBUTING.md=tests/fixtures/docs/contributing.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from mergeodds.cli import parse_date, parse_repo, parse_sample, parse_since
from mergeodds.collect import Options, collect
from mergeodds.github import GitHub, cache_path
from mergeodds.metrics import is_bot


class RecordingClient(GitHub):
    """Offline client that remembers which cache entries a run read."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.urls_read: list[str] = []

    def _from_entry(self, entry: dict[str, Any], stale: bool = False):
        if entry["url"] not in self.urls_read:
            self.urls_read.append(entry["url"])
        return super()._from_entry(entry, stale)


_MENTION = re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)")


class Sanitiser:
    def __init__(self, owner: str, docs: dict[str, str]):
        self.owner = owner.lower()
        self.docs = docs
        self.names: dict[str, str] = {}

    def login(self, login: str | None, account_type: str | None = None) -> str | None:
        if not login or is_bot(login, account_type):
            return login
        key = login.lower()
        if key not in self.names:
            self.names[key] = f"user-{len(self.names) + 1:03d}"
        return self.names[key]

    def person(self, person: dict[str, Any] | None) -> None:
        if person and person.get("login"):
            person["login"] = self.login(person["login"], person.get("type"))

    def mentions(self, text: str) -> str:
        return _MENTION.sub(lambda match: "@" + str(self.login(match.group(1))), text)

    def fork(self, full_name: str | None) -> str | None:
        if not full_name or "/" not in full_name:
            return full_name
        owner, name = full_name.split("/", 1)
        return full_name if owner.lower() == self.owner else f"{self.login(owner)}/{name}"

    def entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        url = entry["url"]
        data = entry.get("data")
        path = url.split("?", 1)[0]
        if isinstance(data, str):
            for suffix, replacement in self.docs.items():
                if path.endswith("/" + suffix):
                    entry["data"] = Path(replacement).read_text(encoding="utf-8")
                    break
            else:
                raise SystemExit(f"no --doc replacement given for {url}")
        elif path.endswith("/pulls") and isinstance(data, list):
            for pull in data:
                self.person(pull.get("user"))
                pull["title"] = f"pull request {pull['number']}"
                pull["head"]["repo"] = self.fork(pull["head"].get("repo"))
        elif path.endswith("/timeline") and isinstance(data, list):
            for event in data:
                event["login"] = self.login(event.get("login"), event.get("type"))
                if event.get("body"):
                    # Bot comments can quote project documents inside HTML sections.
                    event["body"] = self.mentions(event["body"]).split("<", 1)[0].strip()
        elif path.endswith("/actions/runs") and isinstance(data, dict):
            for run in data.get("runs") or []:
                run["actor"] = self.login(run.get("actor"))
                run["head_repository"] = self.fork(run.get("head_repository"))
        entry.pop("etag", None)
        return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo")
    parser.add_argument("--since", required=True)
    parser.add_argument("--now", required=True, help="the fixed time the test will use")
    parser.add_argument("--sample", default="40")
    parser.add_argument("--inside-sample", default="0")
    parser.add_argument("--cache-dir", help="source cache (default: the mergeodds cache)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--doc", action="append", default=[], metavar="SUFFIX=FILE")
    args = parser.parse_args(argv)

    now = parse_date(args.now)
    owner, name = parse_repo(args.repo)
    options = Options(
        since=parse_since(args.since, now),
        until=now,
        sample=parse_sample(args.sample, 40),
        inside_sample=parse_sample(args.inside_sample, 0),
    )
    source = RecordingClient(cache_dir=args.cache_dir, offline=True)
    data = collect(source, owner, name, options, now)
    if data.stopped_by:
        print(f"warning: the source cache is incomplete ({data.stopped_by})", file=sys.stderr)

    docs = dict(item.split("=", 1) for item in args.doc)
    sanitiser = Sanitiser(owner, docs)
    out = Path(args.out)
    for url in source.urls_read:
        entry = sanitiser.entry(json.loads(cache_path(source.cache_dir, url).read_text("utf-8")))
        target = cache_path(out, url)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    stamp = datetime.fromisoformat(args.now.replace("Z", "+00:00")).isoformat()
    print(f"wrote {len(source.urls_read)} responses for {owner}/{name} to {out} (now={stamp})")
    print(f"replaced {len(sanitiser.names)} logins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
