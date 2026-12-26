"""A small GitHub REST client: standard library only, cached on disk, rate-limit aware.

Every response is stored under the cache directory, keyed by its URL. A response
younger than ``max_age`` is served from disk without touching the network, so a
second run of the same report costs no API requests.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import __version__

API_URL = "https://api.github.com"
RAW_URL = "https://raw.githubusercontent.com"
API_VERSION = "2022-11-28"
CACHE_SCHEMA = "v1"

DEFAULT_MAX_AGE = timedelta(hours=24)
# Used for data that does not change in a way that matters here, such as a file
# at a fixed commit or the timeline of a pull request that was closed long ago.
LONG_MAX_AGE = timedelta(days=30)

Transport = Callable[[str, dict[str, str]], tuple[int, dict[str, str], bytes]]
Slim = Callable[[Any], Any]


class GitHubError(Exception):
    """Any failure talking to GitHub that the caller cannot retry around."""

    def __init__(self, message: str, status: int | None = None, url: str | None = None):
        super().__init__(message)
        self.status = status
        self.url = url


class UnexpectedAnswer(GitHubError):
    """GitHub answered, and the answer does not have the form its documentation gives."""


class NotFound(GitHubError):
    """The URL returned 404."""


class OfflineMiss(GitHubError):
    """Offline mode was asked for and the URL is not in the cache."""


class RateLimited(GitHubError):
    """The primary rate limit is used up. ``reset_at`` says when it refills."""

    def __init__(self, resource: str, reset_at: datetime | None, authenticated: bool):
        when = reset_at.astimezone().strftime("%H:%M:%S") if reset_at else "an unknown time"
        super().__init__(f"GitHub rate limit for '{resource}' requests is used up until {when}")
        self.resource = resource
        self.reset_at = reset_at
        self.authenticated = authenticated


@dataclass
class RateState:
    limit: int | None = None
    remaining: int | None = None
    reset: float | None = None  # epoch seconds


@dataclass
class Response:
    url: str
    status: int
    data: Any
    fetched_at: datetime
    from_cache: bool = False
    stale: bool = False
    next_url: str | None = None


def default_cache_dir() -> Path:
    """``MERGEODDS_CACHE_DIR``, else ``$XDG_CACHE_HOME/mergeodds``, else ``~/.cache/mergeodds``."""
    explicit = os.environ.get("MERGEODDS_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "mergeodds"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value: str) -> datetime:
    """Parse a GitHub timestamp such as ``2026-11-17T08:01:02Z``."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def format_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_url(base: str, path: str, params: dict[str, Any] | None = None) -> str:
    """Join a base URL and a path, with query parameters in sorted order."""
    url = path if path.startswith("http") else base.rstrip("/") + "/" + path.lstrip("/")
    if params:
        pairs = sorted((k, str(v)) for k, v in params.items() if v is not None)
        joiner = "&" if "?" in url else "?"
        url = url + joiner + urllib.parse.urlencode(pairs)
    return url


_UNSAFE = re.compile(r"[^A-Za-z0-9._=&+,@~-]")


def _file_name(text: str, limit: int = 80) -> str:
    """Part of a URL as a folder or file name. ".." and "." would lead out of the folder."""
    name = _UNSAFE.sub("_", text)[:limit]
    return name if name.strip(".") else "_" * len(name)


def cache_path(root: Path, url: str) -> Path:
    """Readable file name for a URL: host, then the URL path, then a short hash.

    The path is below ``root`` for every URL.
    """
    parts = urllib.parse.urlsplit(url)
    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    segments = [_file_name(s) for s in parts.path.split("/") if s] or ["_root"]
    name = segments.pop()
    if parts.query:
        name += "__" + _file_name(parts.query, 100)
    return root.joinpath(
        CACHE_SCHEMA, _file_name(parts.netloc), *segments, f"{name}__{digest}.json"
    )


_NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')
_COMMIT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _next_link(headers: dict[str, str]) -> str | None:
    match = _NEXT_LINK.search(headers.get("link", ""))
    return match.group(1) if match else None


_REPOSITORY = re.compile(r"^/(?:repos/[^/]+/[^/]+|repositories/\d+)(?=/|$)", re.IGNORECASE)


def _which_page(url: str) -> tuple[Any, ...]:
    """What tells one page of a list from another, however its address is written.

    GitHub's first page has no ``page`` parameter, and its links name a repository
    by its id. ``/repos/octo/demo/pulls`` and ``/repositories/7/pulls?page=1`` are
    the same page.
    """
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return (url,)
    query = sorted(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    page = next((value for key, value in query if key == "page"), "1")
    rest = tuple((key, value) for key, value in query if key != "page")
    return _REPOSITORY.sub("", parts.path), page.lstrip("0") or "1", rest


def _number(value: str | None) -> float | None:
    """The number in a header, or None when it is missing or is something else."""
    try:
        number = float(value or "")
    except ValueError:
        return None
    # The upper end is the year 5138 as a time, so that every number is a valid date.
    return number if 0 <= number < 1e11 else None


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _origin(url: str) -> tuple[str, str, int | None] | None:
    """Scheme, host and port of a URL, or None when it is not a complete address."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if not parts.hostname:
        return None
    return parts.scheme, parts.hostname, _DEFAULT_PORTS.get(parts.scheme) if port is None else port


def _same_origin(one: str, other: str) -> bool:
    origin = _origin(one)
    return origin is not None and origin == _origin(other)


class _SameHostAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, and forward the token only to the same scheme, host and port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not _same_origin(req.full_url, new.full_url):
            new.remove_header("Authorization")
        return new


def _urllib_transport(timeout: float) -> Transport:
    opener = urllib.request.build_opener(_SameHostAuthRedirect)

    def send(url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=timeout) as reply:
                return reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.read()
        except urllib.error.HTTPError as err:
            return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()

    return send


class GitHub:
    """Cached GET requests against the GitHub API and the raw file host."""

    def __init__(
        self,
        token: str | None = None,
        cache_dir: Path | str | None = None,
        max_age: timedelta = DEFAULT_MAX_AGE,
        offline: bool = False,
        refresh: bool = False,
        wait: bool = False,
        timeout: float = 30.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = _utcnow,
        log: Callable[[str], None] | None = None,
        api_url: str = API_URL,
        raw_url: str = RAW_URL,
    ):
        self.token = token or None
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.max_age = max_age
        self.offline = offline
        self.refresh = refresh
        self.wait = wait
        self.api_url = api_url
        self.raw_url = raw_url
        self._transport = transport or _urllib_transport(timeout)
        self._sleep = sleep
        self._now = now
        self._log = log or (lambda _message: None)
        self.rate: dict[str, RateState] = {}
        self.network_requests = 0  # every request that left this machine
        self.api_requests = 0  # the ones that count against the API rate limit
        self.cache_hits = 0
        self.stale_served = 0
        # When the oldest and the newest answer in use were read from GitHub.
        self.oldest_data: datetime | None = None
        self.newest_data: datetime | None = None
        self._cache_is_writable = True

    def reset_counters(self) -> None:
        """Start counting again, so that the next report shows only its own requests.

        The rate-limit state is kept: it belongs to the connection and not to one report.
        """
        self.network_requests = 0
        self.api_requests = 0
        self.cache_hits = 0
        self.stale_served = 0
        self.oldest_data = self.newest_data = None

    # ------------------------------------------------------------------ cache

    def _read_cache(self, url: str) -> dict[str, Any] | None:
        path = cache_path(self.cache_dir, url)
        try:
            with path.open(encoding="utf-8") as handle:
                entry = json.load(handle)
            usable = (
                entry["url"] == url
                and isinstance(entry["status"], int)
                and parse_time(entry["fetched_at"]).tzinfo is not None
            )
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            return None
        return entry if usable else None

    def _write_cache(self, url: str, entry: dict[str, Any]) -> None:
        path = cache_path(self.cache_dir, url)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temporary file of its own, so that two runs that write the same entry
        # at once do not replace each other's half-written file. The rename is
        # atomic, so a reader sees the old entry or the new one.
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(entry, stream, ensure_ascii=False, separators=(",", ":"))
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def _store(self, url: str, entry: dict[str, Any]) -> None:
        """Write an entry. Without a usable cache folder the report still comes out."""
        try:
            self._write_cache(url, entry)
        except OSError as err:
            if self._cache_is_writable:
                self._cache_is_writable = False
                self._log(
                    f"the cache folder {self.cache_dir} cannot be written "
                    f"({err.strerror or err}), so the next run asks GitHub again"
                )

    def _from_entry(self, entry: dict[str, Any], stale: bool = False) -> Response:
        fetched = parse_time(entry["fetched_at"])
        self.oldest_data = min(self.oldest_data or fetched, fetched)
        self.newest_data = max(self.newest_data or fetched, fetched)
        return Response(
            url=entry["url"],
            status=entry["status"],
            data=entry.get("data"),
            fetched_at=fetched,
            from_cache=True,
            stale=stale,
            next_url=entry.get("next"),
        )

    # ------------------------------------------------------------- rate limit

    @property
    def authenticated(self) -> bool:
        return self.token is not None

    def _is_api(self, url: str) -> bool:
        """True for an address on the API host itself. Only those requests carry the token."""
        return _same_origin(url, self.api_url)

    def _resource(self, url: str) -> str:
        if not self._is_api(url):
            return "raw"
        path = urllib.parse.urlsplit(url).path
        return "search" if path.startswith("/search/") else "core"

    def _note_rate(self, resource: str, headers: dict[str, str]) -> None:
        remaining = _number(headers.get("x-ratelimit-remaining"))
        if remaining is None:
            return
        state = self.rate.setdefault(headers.get("x-ratelimit-resource", resource), RateState())
        state.remaining = int(remaining)
        limit = _number(headers.get("x-ratelimit-limit"))
        if limit is not None:
            state.limit = int(limit)
        reset = _number(headers.get("x-ratelimit-reset"))
        if reset is not None:
            state.reset = reset

    def remaining(self, resource: str = "core") -> int | None:
        """Requests left in the current window, or None when not known yet."""
        state = self.rate.get(resource)
        if state is None or state.remaining is None:
            return None
        if state.reset and self._now().timestamp() >= state.reset:
            return state.limit
        return state.remaining

    def reset_at(self, resource: str = "core") -> datetime | None:
        state = self.rate.get(resource)
        if state is None or not state.reset:
            return None
        return datetime.fromtimestamp(state.reset, timezone.utc)

    def check_rate_limit(self) -> int | None:
        """Ask GitHub how many core requests are left. This call is free."""
        if self.offline:
            return None
        url = build_url(self.api_url, "/rate_limit")
        try:
            _status, _headers, body = self._transport(url, self._headers(url))
            core = json.loads(body)["resources"]["core"]
            state = RateState(int(core["limit"]), int(core["remaining"]), float(core["reset"]))
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError):
            return self.remaining()
        self.rate["core"] = state
        return self.remaining()

    # ---------------------------------------------------------------- network

    def _headers(self, url: str, etag: str | None = None) -> dict[str, str]:
        headers = {"User-Agent": f"mergeodds/{__version__}"}
        if self._is_api(url):
            headers["Accept"] = "application/vnd.github+json"
            headers["X-GitHub-Api-Version"] = API_VERSION
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
        if etag:
            headers["If-None-Match"] = etag
        return headers

    def _blocked_until(self, resource: str) -> datetime | None:
        state = self.rate.get(resource)
        if state and state.remaining == 0 and state.reset and self._now().timestamp() < state.reset:
            return datetime.fromtimestamp(state.reset, timezone.utc)
        return None

    def _wait_for(self, resource: str, reset_at: datetime | None) -> None:
        seconds = 60.0
        if reset_at is not None:
            seconds = max(0.0, (reset_at - self._now()).total_seconds()) + 2.0
        self._log(f"rate limit reached, waiting {seconds:.0f}s for the {resource} limit to reset")
        self._sleep(seconds)
        state = self.rate.get(resource)
        if state is not None:
            state.remaining = state.limit

    def _send(self, url: str, etag: str | None) -> tuple[int, dict[str, str], bytes]:
        """One GET with retries for server errors and secondary rate limits."""
        resource = self._resource(url)
        attempt = 0
        while True:
            blocked = self._blocked_until(resource)
            if blocked is not None:
                if not self.wait:
                    raise RateLimited(resource, blocked, self.authenticated)
                self._wait_for(resource, blocked)
            attempt += 1
            try:
                status, headers, body = self._transport(url, self._headers(url, etag))
            except (OSError, http.client.HTTPException) as err:
                # A connection that breaks off in the middle of an answer raises
                # IncompleteRead, which is an HTTPException and no OSError.
                if attempt >= 3:
                    reason = str(err) or type(err).__name__
                    raise GitHubError(f"network error for {url}: {reason}", url=url) from err
                self._sleep(2.0 * attempt)
                continue
            self.network_requests += 1
            if resource != "raw":
                self.api_requests += 1
            self._note_rate(resource, headers)
            if status in (403, 429):
                if headers.get("x-ratelimit-remaining") == "0":
                    reset = _number(headers.get("x-ratelimit-reset"))
                    reset_at = datetime.fromtimestamp(reset, timezone.utc) if reset else None
                    if not self.wait:
                        raise RateLimited(resource, reset_at, self.authenticated)
                    self._wait_for(resource, reset_at)
                    attempt = 0
                    continue
                secondary = "retry-after" in headers or b"secondary rate limit" in body.lower()
                if secondary and attempt < 4:
                    # The header can also be a date, which counts as no number here.
                    seconds = _number(headers.get("retry-after"))
                    pause = 30.0 * attempt if seconds is None else min(seconds, 120.0)
                    self._log(f"GitHub asked to slow down, pausing {pause:.0f}s")
                    self._sleep(pause)
                    continue
                if secondary or status == 429:
                    raise RateLimited(resource, None, self.authenticated)
            if status >= 500 and attempt < 4:
                self._sleep(1.5**attempt)
                continue
            return status, headers, body

    # ----------------------------------------------------------------- public

    def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        slim: Slim | None = None,
        max_age: timedelta | None = None,
        fetched_after: datetime | None = None,
        allow_404: bool = False,
        text: bool = False,
    ) -> Response:
        """GET one URL, from the cache when it is fresh enough.

        ``slim`` reduces a JSON body to the fields that are used before it is
        stored. ``text`` returns the body as a string instead of parsed JSON.
        ``max_age`` replaces the usual lifetime of a cached copy. With
        ``fetched_after`` a longer lifetime counts only for a copy that was
        fetched at or after that moment, and an older copy keeps the usual one.
        """
        base = self.raw_url if text and not path.startswith("http") else self.api_url
        url = build_url(base, path, params)
        if _origin(url) is None:
            raise GitHubError(f"not a web address: {url}", url=url)
        limit = self.max_age if max_age is None else max_age
        entry = self._read_cache(url)
        if entry is not None and (self.offline or not self.refresh):
            fetched = parse_time(entry["fetched_at"])
            if fetched_after is not None and fetched < fetched_after:
                limit = min(limit, self.max_age)
            age = self._now() - fetched
            if self.offline or age <= limit:
                self.cache_hits += 1
                return self._finish(self._from_entry(entry), allow_404)
        if self.offline:
            raise OfflineMiss(f"not in the cache and offline mode is on: {url}", url=url)

        etag = entry.get("etag") if entry else None
        try:
            status, headers, body = self._send(url, etag)
        except RateLimited:
            if entry is None:
                raise
            # Old data beats no data. The report says how old its inputs are.
            self.stale_served += 1
            return self._finish(self._from_entry(entry, stale=True), allow_404)

        fetched_at = format_time(self._now())
        if status == 304 and entry is not None:
            entry["fetched_at"] = fetched_at
            self._store(url, entry)
            response = self._from_entry(entry)
            response.from_cache = False
            return self._finish(response, allow_404)
        if status == 200:
            if text:
                data: Any = body.decode("utf-8", errors="replace")
            else:
                try:
                    data = json.loads(body)
                except ValueError as err:
                    # A proxy or a maintenance page can answer 200 with HTML.
                    raise UnexpectedAnswer(
                        f"GitHub answered HTTP 200 for {url}, but the body is not JSON",
                        status=status,
                        url=url,
                    ) from err
            if slim is not None:
                try:
                    data = slim(data)
                except UnexpectedAnswer as err:
                    raise UnexpectedAnswer(
                        f"GitHub answered HTTP 200 for {url}, but {err}", status=status, url=url
                    ) from err
        elif status == 404:
            data = None
        else:
            raise GitHubError(f"GitHub answered HTTP {status} for {url}", status=status, url=url)
        fresh = {
            "url": url,
            "status": status,
            "fetched_at": fetched_at,
            "etag": headers.get("etag"),
            "next": _next_link(headers),
            "data": data,
        }
        self._store(url, fresh)
        response = self._from_entry(fresh)
        response.from_cache = False
        return self._finish(response, allow_404)

    def is_cached(self, path: str, params: dict[str, Any] | None = None) -> bool:
        """True when a fresh enough copy of this API URL is on disk."""
        entry = self._read_cache(build_url(self.api_url, path, params))
        if entry is None:
            return False
        return self.offline or self._now() - parse_time(entry["fetched_at"]) <= self.max_age

    @staticmethod
    def _finish(response: Response, allow_404: bool) -> Response:
        if response.status == 404 and not allow_404:
            raise NotFound(f"GitHub has nothing at {response.url}", status=404, url=response.url)
        return response

    def paginate(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        slim: Slim | None = None,
        max_age: timedelta | None = None,
        fetched_after: datetime | None = None,
        max_pages: int | None = None,
    ) -> Iterator[Response]:
        """Yield each page, following the ``Link: rel="next"`` header.

        A link back to a page that was already read would never end, because that
        page comes from the cache. The rest of the list is then unknown, so this is
        an error and not the end of the list.

        ``max_pages`` ends the reading early. The last response then still has a
        ``next_url``, and the caller has to say that the list goes on.
        """
        rule = {"slim": slim, "max_age": max_age, "fetched_after": fetched_after}
        response = self.get(path, params, **rule)
        pages = 1
        yield response
        followed = {_which_page(response.url)}
        while response.next_url and (max_pages is None or pages < max_pages):
            if _which_page(response.next_url) in followed:
                raise UnexpectedAnswer(
                    f"page {pages} of the list at {response.url} names a page as the next one "
                    f"that was already read: {response.next_url}",
                    url=response.url,
                )
            followed.add(_which_page(response.next_url))
            response = self.get(response.next_url, **rule)
            pages += 1
            yield response

    def raw_file(self, owner: str, repo: str, ref: str, path: str) -> str | None:
        """Text of one file at a commit or a branch, from the raw file host. None when absent.

        The raw host does not count against the API rate limit. A file at a full
        commit id never changes and is kept long. A file at a name such as
        ``HEAD`` can change, so it is kept only as long as other answers.
        """
        quoted = "/".join(urllib.parse.quote(part) for part in path.split("/"))
        max_age = LONG_MAX_AGE if _COMMIT_ID.fullmatch(ref) else None
        response = self.get(
            f"/{owner}/{repo}/{ref}/{quoted}", text=True, allow_404=True, max_age=max_age
        )
        return response.data if response.status == 200 else None
