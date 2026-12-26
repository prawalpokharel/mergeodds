"""Test doubles and constants. No test in this suite touches the network."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mergeodds.collect import Options
from mergeodds.github import API_URL, RAW_URL, GitHub, build_url

FIXTURE_CACHE = Path(__file__).parent / "fixtures" / "cache"
# The recorded run: marshmallow-code/marshmallow, read on 2026-12-04.
FIXTURE_REPO = ("marshmallow-code", "marshmallow")
FIXTURE_NOW = datetime(2026, 12, 4, 12, 45, tzinfo=timezone.utc)
FIXTURE_SINCE = datetime(2026, 7, 15, tzinfo=timezone.utc)

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


class Clock:
    """A clock the test moves by hand."""

    def __init__(self, start: datetime = T0):
        self.value = start

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **delta: float) -> None:
        self.value += timedelta(**delta)


class FakeTransport:
    """Stands in for the network: scripted replies per URL, and a log of what was asked.

    Several replies queued for one URL are served in order, and the last one
    repeats. A URL with no reply answers 404, as GitHub does.
    """

    def __init__(self) -> None:
        self.replies: dict[str, list[Any]] = {}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def add(
        self,
        url: str,
        body: Any = None,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        if isinstance(body, bytes):
            raw = body
        elif isinstance(body, str):
            raw = body.encode()
        else:
            raw = json.dumps(body).encode()
        self.replies.setdefault(url, []).append((status, dict(headers or {}), raw))

    def fail(self, url: str, error: Exception) -> None:
        self.replies.setdefault(url, []).append(error)

    def api(
        self, path: str, body: Any = None, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> str:
        url = build_url(API_URL, path, params)
        self.add(url, body, **kwargs)
        return url

    def raw(self, path: str, text: str | None, **kwargs: Any) -> str:
        url = build_url(RAW_URL, path)
        if text is None:
            self.add(url, "404: Not Found", status=404)
        else:
            self.add(url, text, **kwargs)
        return url

    def __call__(self, url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        self.calls.append((url, dict(headers)))
        queue = self.replies.get(url)
        if not queue:
            return 404, {}, b'{"message":"Not Found"}'
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def urls(self) -> list[str]:
        return [url for url, _headers in self.calls]

    def count(self, fragment: str) -> int:
        return sum(1 for url in self.urls if fragment in url)


class Sleeper:
    """Records every pause and moves the clock forward by it."""

    def __init__(self, clock: Clock):
        self.clock = clock
        self.pauses: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.clock.advance(seconds=seconds)


def rate_headers(remaining: int, reset: datetime, limit: int = 60, resource: str = "core") -> dict:
    return {
        "x-ratelimit-limit": str(limit),
        "x-ratelimit-remaining": str(remaining),
        "x-ratelimit-reset": str(int(reset.timestamp())),
        "x-ratelimit-resource": resource,
    }


def recorded_client() -> GitHub:
    """An offline client on the recorded responses. It cannot write to them."""
    return GitHub(cache_dir=FIXTURE_CACHE, offline=True, now=lambda: FIXTURE_NOW)


def recorded_options(**overrides: Any) -> Options:
    values: dict[str, Any] = {
        "since": FIXTURE_SINCE,
        "until": FIXTURE_NOW,
        "sample": 40,
        "inside_sample": 0,
    }
    values.update(overrides)
    return Options(**values)


# ------------------------------------------------------- a made-up repository
# Payloads below have the shape GitHub returns, with fields the tool does not
# use, so the tests also show that only the needed fields are kept.

LIST_PARAMS = {"state": "all", "sort": "created", "direction": "desc", "per_page": 100}


def api_user(login: str | None, account: str = "User") -> dict[str, Any] | None:
    if login is None:
        return None
    return {
        "login": login,
        "id": 4242,
        "type": account,
        "site_admin": False,
        "avatar_url": "https://avatars.example.invalid/u/4242",
    }


def api_pull(
    number: int,
    login: str = "newcomer",
    association: str = "NONE",
    *,
    created: str = "2026-05-01T10:00:00Z",
    closed: str | None = None,
    merged: str | None = None,
    account: str = "User",
    draft: bool = False,
    sha: str | None = None,
    repo: str = "octo/demo",
) -> dict[str, Any]:
    return {
        "id": 900000 + number,
        "number": number,
        "state": "closed" if (closed or merged) else "open",
        "title": f"Change number {number}",
        "body": "A description that the tool never stores.",
        "html_url": f"https://github.com/{repo}/pull/{number}",
        "user": api_user(login, account),
        "created_at": created,
        "updated_at": merged or closed or created,
        "closed_at": merged or closed,
        "merged_at": merged,
        "draft": draft,
        "author_association": association,
        "labels": [{"name": "needs-triage"}],
        "requested_reviewers": [],
        "head": {
            "label": f"{login}:patch-{number}",
            "ref": f"patch-{number}",
            "sha": sha or f"{number:040x}",
            "repo": {"full_name": f"{login}/demo", "private": False},
        },
        "base": {"ref": "main", "sha": "b" * 40, "repo": {"full_name": repo}},
    }


def api_comment(login: str, at: str, body: str = "A comment.", account: str = "User") -> dict:
    return {
        "event": "commented",
        "id": 1,
        "user": api_user(login, account),
        "created_at": at,
        "updated_at": at,
        "author_association": "NONE",
        "body": body,
        "html_url": "https://github.com/octo/demo/pull/1#issuecomment-1",
    }


def api_review(login: str, at: str, state: str = "APPROVED", account: str = "User") -> dict:
    return {
        "event": "reviewed",
        "id": 2,
        "user": api_user(login, account),
        "submitted_at": at,
        "state": state,
        "body": "",
        "author_association": "MEMBER",
        "html_url": "https://github.com/octo/demo/pull/1#pullrequestreview-2",
    }


def api_action(kind: str, login: str | None, at: str, account: str = "User", **extra: Any) -> dict:
    return {
        "event": kind,
        "id": 3,
        "actor": api_user(login, account),
        "created_at": at,
        "commit_id": None,
        **extra,
    }


def api_commit(at: str) -> dict[str, Any]:
    return {
        "event": "committed",
        "sha": "d" * 40,
        "author": {"name": "A Person", "email": "person@example.invalid", "date": at},
        "committer": {"name": "A Person", "email": "person@example.invalid", "date": at},
        "message": "Fix the thing",
    }


class DemoRepo:
    """Registers the answers for one made-up repository on a FakeTransport."""

    def __init__(
        self, transport: FakeTransport, full_name: str = "octo/demo", branch: str = "main"
    ):
        self.transport = transport
        self.full_name = full_name
        self.owner, self.name = full_name.split("/")
        self.branch_name = branch
        self.sha = "c0ffee" + "0" * 34

    def path(self, tail: str = "") -> str:
        return f"/repos/{self.full_name}{tail}"

    def repo(self, headers: dict[str, str] | None = None, **fields: Any) -> str:
        body: dict[str, Any] = {
            "id": 7,
            "full_name": self.full_name,
            "html_url": f"https://github.com/{self.full_name}",
            "description": "A made-up repository",
            "default_branch": self.branch_name,
            "owner": api_user(self.owner, "Organization"),
            "archived": False,
            "private": False,
            "has_pull_requests": True,
            "pull_request_creation_policy": "all",
            "web_commit_signoff_required": False,
            "stargazers_count": 12,
            "topics": ["demo"],
            "license": {"spdx_id": "MIT"},
        }
        body.update(fields)
        return self.transport.api(self.path(), body, headers=headers)

    def pulls(self, pulls: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.transport.api(self.path("/pulls"), pulls, LIST_PARAMS, **kwargs)

    def branch(self, contexts: tuple[str, ...] = (), **kwargs: Any) -> str:
        body = {
            "name": self.branch_name,
            "commit": {"sha": self.sha, "commit": {"message": "latest"}},
            "protected": bool(contexts),
            "protection": {"required_status_checks": {"contexts": list(contexts)}},
        }
        return self.transport.api(self.path(f"/branches/{self.branch_name}"), body, **kwargs)

    def rules(self, rules: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.transport.api(self.path(f"/rules/branches/{self.branch_name}"), rules, **kwargs)

    def tree(self, paths: list[str], truncated: bool = False, sizes: dict[str, int] | None = None):
        entries = [
            {"path": p, "mode": "100644", "type": "blob", "size": (sizes or {}).get(p, 100)}
            for p in paths
        ]
        entries.append({"path": "src", "mode": "040000", "type": "tree"})
        body = {"sha": self.sha, "tree": entries, "truncated": truncated}
        return self.transport.api(self.path(f"/git/trees/{self.sha}"), body, {"recursive": 1})

    def file(self, path: str, text: str | None) -> str:
        return self.transport.raw(f"/{self.full_name}/{self.sha}/{path}", text)

    def owner_file(self, path: str, text: str | None) -> str:
        return self.transport.raw(f"/{self.owner}/.github/HEAD/{path}", text)

    def runs(self, since: str, runs: list[dict[str, Any]], total: int | None = None, **kwargs: Any):
        body = {"total_count": len(runs) if total is None else total, "workflow_runs": runs}
        params = {"status": "action_required", "created": f">={since}", "per_page": 100}
        return self.transport.api(self.path("/actions/runs"), body, params, **kwargs)

    def checks(
        self, sha: str, check_runs: list[dict] | None = None, statuses: list[dict] | None = None
    ):
        runs = check_runs or []
        self.transport.api(
            self.path(f"/commits/{sha}/check-runs"),
            {"total_count": len(runs), "check_runs": runs},
            {"per_page": 100},
        )
        self.transport.api(
            self.path(f"/commits/{sha}/status"),
            {"state": "success", "statuses": statuses or [], "sha": sha},
            {"per_page": 100},
        )

    def timeline(self, number: int, events: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.transport.api(
            self.path(f"/issues/{number}/timeline"), events, {"per_page": 100}, **kwargs
        )

    def thread(self, number: int, events: list[dict[str, Any]], size: int = 100) -> None:
        """A timeline in pages of ``size`` events, linked the way GitHub links them."""
        pages = [events[start : start + size] for start in range(0, len(events), size)]
        base = f"{API_URL}/repositories/7/issues/{number}/timeline?per_page=100&page="
        for page, items in enumerate(pages, start=1):
            more = page < len(pages)
            headers = {"link": f'<{base}{page + 1}>; rel="next"'} if more else None
            if page == 1:
                self.timeline(number, items, headers=headers)
            else:
                self.transport.add(f"{base}{page}", items, headers=headers)

    def search_count(self, since: str, count: int, **kwargs: Any) -> str:
        query = f"repo:{self.full_name} is:pr created:>={since}"
        body = {"total_count": count, "incomplete_results": False, "items": [{"number": 1}]}
        return self.transport.api("/search/issues", body, {"q": query, "per_page": 1}, **kwargs)


def held_run(
    run_id: int, sha: str, created: str = "2026-05-02T08:00:00Z", name: str = "tests"
) -> dict:
    return {
        "id": run_id,
        "name": name,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "action_required",
        "created_at": created,
        "actor": api_user("newcomer"),
        "head_sha": sha,
        "head_branch": "patch-1",
        "head_repository": {"full_name": "newcomer/demo"},
        "html_url": f"https://github.com/octo/demo/actions/runs/{run_id}",
        "run_attempt": 1,
    }


def typographic(text: str) -> str:
    """The text as a word processor or a chat tool writes it.

    It has curly quotes and apostrophes, and hyphens that do not break a line.
    """
    text = re.sub(r'"([^"]*)"', "\u201c\\1\u201d", text).replace("'", "\u2019")
    return re.sub(r"(?<=\w)-(?=\w)", "\u2011", text)
