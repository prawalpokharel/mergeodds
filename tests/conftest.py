"""Fixtures shared by the tests."""

from __future__ import annotations

from typing import Any

import pytest

from helpers import (
    FIXTURE_NOW,
    FIXTURE_REPO,
    Clock,
    FakeTransport,
    Sleeper,
    recorded_client,
    recorded_options,
)
from mergeodds.collect import collect
from mergeodds.github import GitHub
from mergeodds.report import build_report


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def transport() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def sleeper(clock: Clock) -> Sleeper:
    return Sleeper(clock)


@pytest.fixture
def make_client(tmp_path, transport, clock, sleeper):
    """Build a client on the fake network with its cache in a temporary folder."""

    def build(**kwargs: Any) -> GitHub:
        kwargs.setdefault("cache_dir", tmp_path / "cache")
        kwargs.setdefault("transport", transport)
        kwargs.setdefault("now", clock)
        kwargs.setdefault("sleep", sleeper)
        return GitHub(**kwargs)

    return build


@pytest.fixture
def gh(make_client) -> GitHub:
    return make_client()


@pytest.fixture(scope="session")
def recorded():
    """The recorded run, collected once: ``(data, report)``."""
    client = recorded_client()
    data = collect(client, *FIXTURE_REPO, recorded_options(), FIXTURE_NOW)
    return data, build_report(data, client, FIXTURE_NOW)
