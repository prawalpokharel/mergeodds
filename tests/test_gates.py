"""Gates: each status comes from a setting, a check, a file or a sentence, and quotes it."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from helpers import api_action, api_comment, api_pull
from mergeodds import policy
from mergeodds.collect import (
    KIND_CLA_FILE,
    KIND_DCO_FILE,
    KIND_WORKFLOW,
    Options,
    RepoData,
    SourceFile,
    pull_from_json,
    slim_pull,
    slim_timeline,
)
from mergeodds.gates import (
    _CLA_BOT,
    FOUND,
    MENTIONED,
    NOT_FOUND,
    NOT_REQUIRED,
    UNKNOWN,
    _bot_quote,
    ai_policy_gate,
    bot_closure_gate,
    branch_rules_gate,
    ci_approval_gate,
    cla_gate,
    evaluate,
    line_url,
    pr_creation_gate,
    signoff_gate,
)
from mergeodds.metrics import detail_from_timeline

SINCE = datetime(2026, 3, 3, tzinfo=timezone.utc)
UNTIL = datetime(2026, 6, 1, tzinfo=timezone.utc)
BLOB = "https://github.com/octo/demo/blob/abc123"


def repo_data(**fields) -> RepoData:
    repo = {
        "full_name": "octo/demo",
        "default_branch": "main",
        "has_pull_requests": True,
        "pull_request_creation_policy": "all",
        "web_commit_signoff_required": False,
    }
    repo.update(fields.pop("repo", {}))
    data = RepoData(owner="octo", name="demo", repo=repo, options=Options(SINCE, UNTIL))
    data.branch = {"name": "main", "sha": "abc123", "protected": False, "required_contexts": []}
    data.rules = []
    for key, value in fields.items():
        setattr(data, key, value)
    return data


def source(path: str, text: str, kind: str, scope: str = "repo") -> SourceFile:
    base = BLOB if scope == "repo" else "https://github.com/octo/.github/blob/HEAD"
    return SourceFile(path, kind, text, f"{base}/{path}", scope)


def guide(text: str) -> SourceFile:
    return source("CONTRIBUTING.md", text, policy.KIND_CONTRIBUTING)


def pulls_and_details(spec: dict[int, tuple[dict, list[dict]]], partial=()):
    """``{number: (pull request fields, raw timeline events)}`` to pulls and details.

    ``partial`` has the numbers whose timeline goes on after these events.
    """
    pulls, details, timelines = [], {}, {}
    for number, (fields, events) in spec.items():
        pull = pull_from_json(slim_pull(api_pull(number, **fields)))
        pulls.append(pull)
        if events is not None:
            timelines[number] = slim_timeline(events)
            details[number] = detail_from_timeline(
                pull, timelines[number], partial=number in partial
            )
    return pulls, details, timelines


# ---------------------------------------------------------------- who may open


def test_anyone_can_open_pull_requests():
    gate = pr_creation_gate(repo_data())
    assert (gate.status, gate.summary) == ("open", "anyone")
    (evidence,) = gate.evidence
    assert evidence.quote == 'pull_request_creation_policy: "all"'
    assert evidence.url == "https://api.github.com/repos/octo/demo"


def test_a_restricted_policy_is_reported_with_the_value_github_gave():
    gate = pr_creation_gate(repo_data(repo={"pull_request_creation_policy": "collaborators_only"}))
    assert (gate.status, gate.summary) == ("restricted", 'limited ("collaborators_only")')
    assert gate.evidence[0].quote == 'pull_request_creation_policy: "collaborators_only"'
    assert gate.note == "No outside pull request was opened in the window."


def test_a_restricted_policy_names_the_newest_outside_pull_request():
    pulls, _, _ = pulls_and_details(
        {
            7: ({"created": "2026-03-10T08:00:00Z", "closed": "2026-03-11T08:00:00Z"}, None),
            9: ({"created": "2026-04-02T08:00:00Z", "closed": "2026-04-02T09:00:00Z"}, None),
            12: ({"association": "MEMBER", "created": "2026-05-20T08:00:00Z"}, None),
            13: ({"login": "renovate[bot]", "created": "2026-05-25T08:00:00Z"}, None),
        }
    )
    data = repo_data(repo={"pull_request_creation_policy": "collaborators_only"}, pulls=pulls)
    gate = pr_creation_gate(data)
    assert "newest outside pull request in the window is #9, opened on 2026-04-02" in gate.note
    assert gate.extra["newest_outside_pr"] == {
        "number": 9,
        "created": "2026-04-02",
        "url": "https://github.com/octo/demo/pull/9",
    }


def test_an_open_policy_has_no_note_about_a_limit():
    pulls, _, _ = pulls_and_details({7: ({"created": "2026-03-10T08:00:00Z"}, None)})
    gate = pr_creation_gate(repo_data(pulls=pulls))
    assert gate.note is None and gate.extra == {}


def test_pull_requests_turned_off():
    gate = pr_creation_gate(repo_data(repo={"has_pull_requests": False}))
    assert (gate.status, gate.summary) == ("disabled", "pull requests are turned off")


def test_no_field_means_unknown_and_never_open():
    data = repo_data()
    del data.repo["pull_request_creation_policy"]
    gate = pr_creation_gate(data)
    assert (gate.status, gate.summary) == (UNKNOWN, "the API response does not say")
    assert gate.evidence == []


def test_an_archived_repository_is_noted():
    assert "archived" in pr_creation_gate(repo_data(repo={"archived": True})).note


# -------------------------------------------------------------- closed by a bot


def test_bot_closures_quote_what_the_bot_wrote():
    closing_note = (
        "@drive-by You do not have permission to open a PR without being assigned to an issue (#7)."
        " <details><summary>Policy</summary>Long text</details>"
    )
    pulls, details, _ = pulls_and_details(
        {
            4: (
                {"login": "drive-by", "closed": "2026-05-01T10:01:00Z"},
                [
                    api_comment("github-actions[bot]", "2026-05-01T10:00:30Z", closing_note, "Bot"),
                    api_action("closed", "github-actions[bot]", "2026-05-01T10:01:00Z", "Bot"),
                ],
            ),
            3: (
                {"login": "other", "closed": "2026-05-02T10:01:00Z"},
                [
                    api_comment(
                        "github-actions[bot]",
                        "2026-05-02T10:00:30Z",
                        closing_note.replace("#7", "#12"),
                        "Bot",
                    ),
                    api_action("closed", "github-actions[bot]", "2026-05-02T10:01:00Z", "Bot"),
                ],
            ),
            2: (
                {"login": "third", "closed": "2026-05-03T10:00:00Z"},
                [api_action("closed", "stale[bot]", "2026-05-03T10:00:00Z", "Bot")],
            ),
            1: (
                {"login": "fourth", "closed": "2026-05-03T10:00:00Z"},
                [api_action("closed", "fourth", "2026-05-03T10:00:00Z")],
            ),
        }
    )
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert (gate.status, gate.summary) == ("observed", "3 of the 4 inspected outside PRs")
    assert gate.extra == {
        "inspected": 4,
        "closed_by_bot": [2, 3, 4],
        "bots": {"github-actions[bot]": 2, "stale[bot]": 1},
        "close_not_read": 0,
    }
    # The same message on two pull requests is quoted once. The person is masked.
    assert [(e.where, e.quote) for e in gate.evidence] == [
        (
            "comment by github-actions[bot] on pull request #4",
            "@… You do not have permission to open a PR without being assigned to an issue (#7).",
        ),
        ("stale[bot] on pull request #2", "closed without a comment"),
    ]
    assert gate.evidence[0].url == "https://github.com/octo/demo/pull/1#issuecomment-1"
    assert gate.evidence[1].url == "https://github.com/octo/demo/pull/2"


def test_a_merge_done_by_a_bot_is_not_a_bot_closure():
    pulls, details, _ = pulls_and_details(
        {
            1: (
                {"merged": "2026-05-02T10:00:00Z"},
                [
                    api_action("merged", "mergify[bot]", "2026-05-02T10:00:00Z", "Bot"),
                    api_action("closed", "mergify[bot]", "2026-05-02T10:00:00Z", "Bot"),
                ],
            ),
            2: (
                {},
                [
                    api_action("closed", "stale[bot]", "2026-05-02T10:00:00Z", "Bot"),
                    api_action("reopened", "newcomer", "2026-05-03T10:00:00Z"),
                ],
            ),
        }
    )
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert (gate.status, gate.summary) == ("not_observed", "none of the 2 inspected outside PRs")
    assert gate.evidence == []


def test_a_close_after_the_part_that_was_read_is_not_known():
    first = [api_comment("maintainer", "2026-05-01T11:00:00Z")]
    close = [api_action("closed", "stale[bot]", "2026-05-09T10:00:00Z", "Bot")]
    closed = {"closed": "2026-05-09T10:00:00Z"}
    pulls, details, _ = pulls_and_details(
        {
            1: (closed, first),  # the bot's close is on a later page
            2: (closed, [*first, *close]),
            3: ({}, first),
        },
        partial={1, 2, 3},
    )
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert gate.summary == "1 of the 2 inspected outside PRs, 1 not known"
    assert gate.status == "observed"
    assert gate.extra["close_not_read"] == 1
    assert gate.note == (
        "1 of the inspected pull requests was closed after the part of the timeline that was "
        "read, so who closed it is not known."
    )

    pulls, details, _ = pulls_and_details({1: (closed, first), 3: ({}, first)}, partial={1})
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert (gate.status, gate.summary) == (
        "not_observed",
        "none of the 1 inspected outside PRs, 1 not known",
    )

    pulls, details, _ = pulls_and_details({1: (closed, first), 2: (closed, first)}, partial={1, 2})
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert (gate.status, gate.summary) == (UNKNOWN, "not known")
    assert "2 of the inspected pull requests were closed after" in gate.note
    assert "who closed them is not known" in gate.note


def test_bot_closures_need_timelines():
    pulls, _, _ = pulls_and_details({1: ({}, None)})
    gate = bot_closure_gate(repo_data(pulls=pulls), {})
    assert (gate.status, gate.summary) == (UNKNOWN, "not checked (no timeline was read)")


def test_member_pull_requests_closed_by_a_bot_are_not_counted():
    pulls, details, _ = pulls_and_details(
        {
            1: (
                {"login": "maintainer", "association": "MEMBER", "closed": "2026-05-02T10:00:00Z"},
                [api_action("closed", "stale[bot]", "2026-05-02T10:00:00Z", "Bot")],
            )
        }
    )
    gate = bot_closure_gate(repo_data(pulls=pulls), details)
    assert gate.status == UNKNOWN


def test_bot_quote():
    text = "Hi @some-user and @dependabot[bot], see <b>the</b> guide.<details>hidden</details>"
    assert _bot_quote(text) == "Hi @… and @…, see the guide."
    assert _bot_quote("mail me at team@example.org") == "mail me at team@example.org"


# ------------------------------------------------------------------------- DCO


def test_sign_off_is_not_found_when_nothing_says_so():
    gate = signoff_gate(repo_data(files=[guide("# Contributing\n\nRun the tests.\n")]), {})
    assert (gate.status, gate.summary, gate.evidence) == (NOT_FOUND, "not found", [])
    assert gate.checked == [
        "repository field web_commit_signoff_required",
        "required status checks on the default branch",
        "CONTRIBUTING.md",
    ]
    assert gate.note is None


def test_sign_off_from_the_repository_setting():
    gate = signoff_gate(repo_data(repo={"web_commit_signoff_required": True}), {})
    assert gate.status == FOUND
    assert gate.evidence[0].quote == "web_commit_signoff_required: true"


def test_sign_off_from_required_checks_and_observed_checks():
    data = repo_data(
        branch={"name": "main", "sha": "abc123", "required_contexts": ["tests", "DCO"]},
        rules=[{"type": "required_status_checks", "contexts": ["DCO", "lint"]}],
        checks={
            "number": 7,
            "url": "https://github.com/octo/demo/pull/7",
            "sha": "f" * 40,
            "check_runs": [
                {"name": "tests", "app": "github-actions", "conclusion": "success"},
                {"name": "DCO", "app": "dco", "conclusion": "success", "html_url": "https://x/1"},
            ],
            "statuses": [{"context": "ci/signed-off", "description": "All commits are signed off"}],
        },
    )
    gate = signoff_gate(data, {})
    assert gate.status == FOUND
    assert [(e.where, e.quote, e.url) for e in gate.evidence] == [
        ("required status check on branch main", "DCO", "https://github.com/octo/demo/rules"),
        ("check run on pull request #7", "DCO (success)", "https://x/1"),
        (
            "commit status on pull request #7",
            "ci/signed-off: All commits are signed off",
            "https://github.com/octo/demo/pull/7",
        ),
    ]
    assert "checks and statuses of pull request #7" in gate.checked


def test_sign_off_from_a_file_a_workflow_and_a_sentence():
    workflow = "name: checks\njobs:\n  dco:\n    steps:\n      - uses: example/dco-check@v1\n"
    data = repo_data(
        files=[
            source("DCO", "Developer Certificate of Origin 1.1", KIND_DCO_FILE),
            source(".github/workflows/dco.yml", workflow, KIND_WORKFLOW),
            guide("# Contributing\n\nIntro.\n\nSign off each commit\nwith `git commit -s`.\n"),
        ]
    )
    gate = signoff_gate(data, {})
    assert [(e.where, e.quote, e.url) for e in gate.evidence] == [
        ("file in the repository", "DCO", f"{BLOB}/DCO"),
        (
            ".github/workflows/dco.yml line 5",
            "- uses: example/dco-check@v1",
            f"{BLOB}/.github/workflows/dco.yml?plain=1#L5",
        ),
        (
            "CONTRIBUTING.md line 5",
            "Sign off each commit with git commit -s.",
            f"{BLOB}/CONTRIBUTING.md?plain=1#L5-L6",
        ),
    ]


def test_a_form_feed_in_a_workflow_does_not_shift_the_linked_line():
    workflow = "name: checks\n\x0c\njobs:\n  dco:\n    steps:\n      - uses: example/dco-check@v1\n"
    files = [source(".github/workflows/dco.yml", workflow, KIND_WORKFLOW)]
    (evidence,) = signoff_gate(repo_data(files=files), {}).evidence
    assert evidence.where == ".github/workflows/dco.yml line 6"
    assert evidence.url == f"{BLOB}/.github/workflows/dco.yml?plain=1#L6"


def test_a_statement_that_sign_off_is_not_needed():
    gate = signoff_gate(repo_data(files=[guide("A DCO sign-off is not required.\n")]), {})
    assert (gate.status, gate.summary) == (NOT_REQUIRED, "the project says it is not required")
    assert gate.evidence[0].quote == "A DCO sign-off is not required."


def test_sign_off_from_a_bot_comment():
    pulls, details, timelines = pulls_and_details(
        {
            1: (
                {},
                [
                    api_comment(
                        "dco-helper[bot]",
                        "2026-05-01T10:01:00Z",
                        "@newcomer one commit is missing a Signed-off-by line.",
                        "Bot",
                    )
                ],
            )
        }
    )
    gate = signoff_gate(repo_data(pulls=pulls, timelines=timelines), details)
    assert gate.status == FOUND
    assert gate.evidence[0].where == "comment by dco-helper[bot] on pull request #1"
    assert gate.evidence[0].quote == "@… one commit is missing a Signed-off-by line."
    looked = "the first 300 characters of bot comments on 1 inspected pull requests"
    assert looked in gate.checked
    cut = signoff_gate(repo_data(pulls=pulls, timelines=timelines, partial={1}), details)
    assert f"{looked}, 1 of them read in part" in cut.checked


# ------------------------------------------------------------------------- CLA


def test_cla_is_not_found_when_nothing_says_so():
    gate = cla_gate(repo_data(files=[guide("Run the tests.\n")]), {})
    assert (gate.status, gate.evidence) == (NOT_FOUND, [])


@pytest.mark.parametrize(
    "check",
    ["license/cla", "CLA", "cla-check", "EasyCLA", "Contributor License Agreement is signed."],
)
def test_cla_from_a_required_check(check):
    data = repo_data(rules=[{"type": "required_status_checks", "contexts": ["tests", check]}])
    gate = cla_gate(data, {})
    assert gate.status == FOUND
    assert gate.evidence[0].quote == check


@pytest.mark.parametrize("check", ["tests", "declare-types", "classic-build", "docs / build"])
def test_ordinary_checks_are_not_a_cla(check):
    data = repo_data(rules=[{"type": "required_status_checks", "contexts": [check]}])
    assert cla_gate(data, {}).status == NOT_FOUND


def test_cla_from_files_and_text():
    workflow = (
        "on: pull_request_target\njobs:\n  cla:\n    steps:\n"
        "      - uses: contributor-assistant/github-action@v2\n"
    )
    data = repo_data(
        files=[
            source("CLA.md", "Agreement text", KIND_CLA_FILE),
            source(".github/workflows/cla.yml", workflow, KIND_WORKFLOW),
            guide("You must sign the Contributor License Agreement before we can merge.\n"),
            source(
                ".github/PULL_REQUEST_TEMPLATE.md",
                "- [ ] I have signed the CLA\n",
                policy.KIND_PR_TEMPLATE,
            ),
        ]
    )
    gate = cla_gate(data, {})
    assert gate.status == FOUND
    assert [e.where for e in gate.evidence] == [
        "file in the repository",
        ".github/workflows/cla.yml line 5",
        "CONTRIBUTING.md line 1",
        ".github/PULL_REQUEST_TEMPLATE.md line 1",
    ]


@pytest.mark.parametrize(
    "sentence",
    [
        "We do not require a CLA.",
        "No CLA is needed.",
        "A Contributor License Agreement is not required.",
        "You don't need to sign a CLA.",
    ],
)
def test_a_statement_that_no_cla_is_needed(sentence):
    gate = cla_gate(repo_data(files=[guide(sentence + "\n")]), {})
    assert (gate.status, gate.evidence[0].quote) == (NOT_REQUIRED, sentence)


def test_evidence_of_a_cla_beats_a_denial():
    data = repo_data(
        rules=[{"type": "required_status_checks", "contexts": ["license/cla"]}],
        files=[guide("We do not require a CLA.\n")],
    )
    gate = cla_gate(data, {})
    assert gate.status == FOUND
    # The line that says the opposite is shown as well.
    assert [e.quote for e in gate.evidence] == ["license/cla", "We do not require a CLA."]


def test_cla_from_a_bot_comment_on_an_inspected_pull_request():
    pulls, details, timelines = pulls_and_details(
        {
            2: ({}, [api_comment("maintainer", "2026-05-01T12:00:00Z", "Thanks!")]),
            1: (
                {},
                [
                    api_comment(
                        "CLAassistant",
                        "2026-05-01T10:01:00Z",
                        "Thank you @newcomer. Please sign our Contributor License Agreement.",
                    )
                ],
            ),
        }
    )
    gate = cla_gate(repo_data(pulls=pulls, timelines=timelines), details)
    assert gate.status == FOUND
    (evidence,) = gate.evidence
    assert evidence.where == "comment by CLAassistant on pull request #1"
    assert evidence.quote == "Thank you @…. Please sign our Contributor License Agreement."


@pytest.mark.parametrize(
    ("login", "is_cla_bot"),
    [
        ("CLAassistant", True),
        ("cla-assistant[bot]", True),
        ("cla-bot[bot]", True),
        ("linux-foundation-easycla[bot]", True),
        ("googlebot", True),
        ("microsoft-github-policy-service[bot]", True),
        # "cla" inside a longer word is not a CLA bot.
        ("claude[bot]", False),
        ("github-classroom[bot]", False),
        ("eclair-bot", False),
    ],
)
def test_which_bot_names_count_as_cla_bots(login, is_cla_bot):
    assert bool(_CLA_BOT.search(login)) is is_cla_bot


def test_a_review_bot_with_cla_inside_its_name_is_no_evidence_of_a_cla():
    comment = api_comment(
        "claude[bot]", "2026-05-01T10:01:00Z", "The new helper repeats parse_date.", account="Bot"
    )
    pulls, details, timelines = pulls_and_details({1: ({}, [comment])})
    gate = cla_gate(repo_data(pulls=pulls, timelines=timelines), details)
    assert gate.status == NOT_FOUND


@pytest.mark.parametrize(
    "sentence",
    [
        "This project does not use a CLA.",
        "We don't have a CLA.",
        "We don’t have a CLA.",
        "You do not have to sign a CLA to contribute.",
        "Contributors are not asked to sign a Contributor License Agreement.",
        "We dropped the CLA in 2024.",
    ],
)
def test_more_ways_to_say_that_there_is_no_cla(sentence):
    gate = cla_gate(repo_data(files=[guide(sentence + "\n")]), {})
    assert (gate.status, gate.evidence[0].quote) == (NOT_REQUIRED, sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "This project does not use the DCO.",
        "We dropped the DCO in 2024.",
        "We no longer require a Signed-off-by line.",
    ],
)
def test_more_ways_to_say_that_sign_off_is_not_needed(sentence):
    gate = signoff_gate(repo_data(files=[guide(sentence + "\n")]), {})
    assert (gate.status, gate.evidence[0].quote) == (NOT_REQUIRED, sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        # The contributor has not signed yet. The project still asks for it.
        "If you have not signed the CLA yet, the bot will ask you to.",
        "Pull requests without a signed CLA cannot be merged.",
        "If you do not have a CLA on file, sign one first.",
        "This project uses a CLA.",
    ],
)
def test_a_missing_signature_is_not_read_as_no_cla(sentence):
    gate = cla_gate(repo_data(files=[guide(sentence + "\n")]), {})
    assert gate.status == FOUND


def test_a_sentence_that_only_names_the_cla_is_a_mention():
    gate = cla_gate(repo_data(files=[guide("The CLA FAQ is on the wiki.\n")]), {})
    assert (gate.status, gate.summary) == (
        MENTIONED,
        "mentioned, and the line states no requirement",
    )
    assert gate.evidence[0].quote == "The CLA FAQ is on the wiki."


def test_a_stated_requirement_beats_a_mention():
    text = "The CLA FAQ is on the wiki.\n\nYou must sign the CLA before your first merge.\n"
    gate = cla_gate(repo_data(files=[guide(text)]), {})
    assert gate.status == FOUND
    assert [e.quote for e in gate.evidence] == ["You must sign the CLA before your first merge."]


def test_a_sentence_that_only_names_the_dco_is_a_mention():
    gate = signoff_gate(repo_data(files=[guide("The DCO text is in the wiki.\n")]), {})
    assert gate.status == MENTIONED


def test_sources_that_could_not_be_read_are_named_in_the_note():
    data = repo_data(unavailable={"branch rules": "HTTP 403", "files": "rate limit reached"})
    gate = cla_gate(data, {})
    assert gate.status == NOT_FOUND
    assert gate.note == "Not read: branch rules (HTTP 403), files (rate limit reached)."


def test_a_part_that_was_not_read_is_named_beside_not_found():
    data = repo_data(
        unavailable={
            "files": "5 past the first 16",
            "file list": "HTTP 502",
            "commit statuses": "all after the first 100 of 130",
            "check runs": "all after the first 100 of 240",
        }
    )
    note = (
        "Not read: check runs (all after the first 100 of 240), commit statuses (all after the "
        "first 100 of 130), file list (HTTP 502), files (5 past the first 16)."
    )
    assert (cla_gate(data, {}).status, cla_gate(data, {}).note) == (NOT_FOUND, note)
    assert (signoff_gate(data, {}).status, signoff_gate(data, {}).note) == (NOT_FOUND, note)


def test_a_file_list_that_github_cut_is_noted_for_every_gate_that_reads_files():
    data = repo_data(tree={"truncated": True, "candidates": []})
    note = "The repository is too large for one file listing, so some files were not seen."
    assert cla_gate(data, {}).note == signoff_gate(data, {}).note == note
    assert note in ai_policy_gate(data).note
    # A gate that was found needs no such note.
    data.files = [guide("You must sign the CLA.\n")]
    assert (cla_gate(data, {}).status, cla_gate(data, {}).note) == (FOUND, None)


# ----------------------------------------------------------------- CI approval


def run(run_id: int, sha: str, **fields) -> dict:
    base = {
        "id": run_id,
        "name": "tests",
        "status": "completed",
        "conclusion": "action_required",
        "created_at": "2026-05-02T08:00:00Z",
        "head_sha": sha,
        "html_url": f"https://github.com/octo/demo/actions/runs/{run_id}",
    }
    base.update(fields)
    return base


def test_ci_approval_is_unknown_when_runs_could_not_be_read():
    gate = ci_approval_gate(repo_data(runs=None, unavailable={"workflow runs": "HTTP 403"}))
    assert (gate.status, gate.summary) == (UNKNOWN, "not checked (HTTP 403)")
    assert gate.checked == [
        "workflow runs with status action_required created from 2026-03-03 to 2026-06-01"
    ]


def test_no_held_run_does_not_claim_that_approval_is_off():
    gate = ci_approval_gate(repo_data(runs={"total_count": 0, "runs": []}))
    assert (gate.status, gate.summary) == ("not_observed", "no run is waiting for approval")
    assert "does not show that approval is off" in gate.note


def test_held_runs_are_counted_per_commit_and_matched_to_outside_pull_requests():
    pulls, _, _ = pulls_and_details(
        {
            3: ({"login": "one", "sha": "a" * 40}, None),
            2: ({"login": "two", "sha": "b" * 40}, None),
            1: ({"login": "maintainer", "association": "MEMBER", "sha": "c" * 40}, None),
        }
    )
    runs = [
        run(14, "a" * 40, name="lint"),
        run(13, "a" * 40),
        run(12, "c" * 40),
        run(11, "d" * 40, created_at="2026-04-01T08:00:00Z"),
        run(10, "e" * 40),
        run(9, "f" * 40, conclusion="success"),
    ]
    gate = ci_approval_gate(repo_data(pulls=pulls, runs={"total_count": 5, "runs": runs}))
    assert gate.status == "observed"
    assert gate.summary == (
        "5 workflow runs on 4 fork commits were held for maintainer approval. "
        "Outside PRs with such a run on their latest commit: 1 of 2"
    )
    assert gate.extra == {
        "held_runs": 5,
        "held_runs_listed": 5,
        "own_branch_runs": 0,
        "commits": 4,
        "outside_prs_with_held_run": [3],
    }
    assert [e.quote for e in gate.evidence] == [
        'workflow "lint" on commit aaaaaaa, created 2026-05-02',
        'workflow "tests" on commit ccccccc, created 2026-05-02',
        'workflow "tests" on commit ddddddd, created 2026-04-01',
    ]
    assert gate.evidence[0].url == "https://github.com/octo/demo/actions/runs/14"
    assert "never approved" in gate.note


# ---------------------------------------------------------------- branch rules


def test_branch_rules_none_visible():
    gate = branch_rules_gate(repo_data())
    assert (gate.title, gate.status, gate.summary) == (
        "Rules on branch main",
        NOT_FOUND,
        "none visible",
    )
    assert gate.evidence == []


def test_branch_rules_are_combined_from_both_sources():
    data = repo_data(
        branch={"name": "main", "sha": "abc123", "required_contexts": ["tests"]},
        rules=[
            {
                "type": "pull_request",
                "required_approving_review_count": 2,
                "require_code_owner_review": True,
            },
            {"type": "pull_request", "required_approving_review_count": 1},
            {"type": "required_status_checks", "contexts": ["tests", "lint"]},
            {"type": "required_signatures"},
        ],
    )
    gate = branch_rules_gate(data)
    assert gate.status == FOUND
    assert gate.summary == (
        "2 approving reviews required; code owner review required; signed commits required; "
        "2 required status checks"
    )
    assert gate.extra["required_status_checks"] == ["tests", "lint"]
    assert gate.evidence[0].url == "https://github.com/octo/demo/rules"


def test_singular_wording():
    data = repo_data(
        rules=[
            {"type": "pull_request", "required_approving_review_count": 1},
            {"type": "required_status_checks", "contexts": ["tests"]},
        ]
    )
    assert branch_rules_gate(data).summary == "1 approving review required; 1 required status check"


def test_branch_rules_that_could_not_be_read():
    data = repo_data(branch=None, rules=None, unavailable={"branch": "rate limit reached"})
    gate = branch_rules_gate(data)
    assert (gate.status, gate.summary) == (UNKNOWN, "not checked (rate limit reached)")
    assert branch_rules_gate(repo_data(branch=None, rules=None)).summary == "not available"


# -------------------------------------------------------------------- AI policy


def test_the_ai_policy_gate_quotes_and_links_each_matched_line():
    text = (
        "# AI policy\n\nIntro.\n\nYou must disclose any use of AI tools\n"
        "in the pull request description.\n"
    )
    data = repo_data(
        files=[
            guide("Run the tests.\n"),
            source("AI_POLICY.md", text, policy.KIND_AI_POLICY, scope="owner"),
            source("DCO", "text", KIND_DCO_FILE),
        ]
    )
    gate = ai_policy_gate(data)
    assert (gate.status, gate.summary) == (policy.DISCLOSURE, "disclosure required")
    (evidence,) = gate.evidence
    assert evidence.where == "octo/.github: AI_POLICY.md line 5"
    assert (
        evidence.quote == "You must disclose any use of AI tools in the pull request description."
    )
    assert evidence.url == "https://github.com/octo/.github/blob/HEAD/AI_POLICY.md?plain=1#L5-L6"
    assert evidence.rule == "disclose-must"
    # Only documents that can hold a policy are read for it.
    assert gate.checked == ["CONTRIBUTING.md", "octo/.github: AI_POLICY.md"]
    assert gate.note is None


def test_no_policy_found_says_what_is_not_read():
    gate = ai_policy_gate(repo_data(files=[guide("Run the tests.\n")]))
    assert (gate.status, gate.summary) == (policy.NONE_FOUND, "none found")
    assert gate.note == "A policy on a website, a wiki or in another repository is not read."


def test_a_linked_contributing_page_is_named_and_not_read():
    text = (
        "Contributing\n============\n\nSee the `full guide <guide_>`_ and our\n"
        "[code of conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).\n"
        "The guide is also at https://github.com/octo/demo/blob/main/docs/contributing.md\n"
        "and tooling notes are at https://example.org/tools/setup.\n\n"
        ".. _guide: https://example.org/contributing/\n"
    )
    gate = ai_policy_gate(repo_data(files=[guide(text)]))
    assert gate.status == policy.NONE_FOUND
    # Only the page that can hold this project's rules is named: not the code of
    # conduct, not a file of this repository, not a page about something else.
    assert gate.extra["linked_not_read"] == ["https://example.org/contributing/"]
    assert gate.note == (
        "A policy on a website, a wiki or in another repository is not read. "
        "Linked from these files and not read: https://example.org/contributing/."
    )


def test_the_number_of_linked_pages_that_are_not_named_is_given():
    links = [f"https://example.org/{n}/contributing" for n in range(5)]
    gate = ai_policy_gate(repo_data(files=[guide("\n".join(f"See {link} too." for link in links))]))
    assert gate.extra["linked_not_read"] == links
    assert gate.note.endswith(f"not read: {', '.join(links[:3])} and 2 more.")


def test_a_policy_in_another_repository_is_named_when_the_verdict_is_unclear():
    text = (
        "Please read our AI tool policy at "
        "https://github.com/octo/governance/blob/main/AI_TOOL_POLICY.md before you start.\n"
    )
    gate = ai_policy_gate(repo_data(files=[guide(text)]))
    assert gate.status == policy.UNCLEAR
    assert gate.note == (
        "Linked from these files and not read: "
        "https://github.com/octo/governance/blob/main/AI_TOOL_POLICY.md."
    )


def test_links_are_not_listed_when_a_rule_matched():
    text = "AI-generated code is not accepted. See https://example.org/contributing/ for more.\n"
    gate = ai_policy_gate(repo_data(files=[guide(text)]))
    assert (gate.status, gate.note) == (policy.BAN, None)
    assert "linked_not_read" not in gate.extra


def test_the_projects_own_name_can_be_the_subject_of_a_ban():
    ours = ai_policy_gate(repo_data(files=[guide("Demo disallows AI-generated contributions.\n")]))
    assert (ours.status, ours.evidence[0].rule) == (policy.BAN, "ban-project-forbids")
    theirs = ai_policy_gate(repo_data(files=[guide("Other bans AI-generated contributions.\n")]))
    assert theirs.status == policy.UNCLEAR


def test_no_documents_at_all():
    gate = ai_policy_gate(repo_data())
    assert gate.status == policy.NONE_FOUND
    assert gate.note.startswith("No CONTRIBUTING file, AI policy file")


def test_notes_when_the_files_could_not_be_listed():
    data = repo_data(
        tree={"truncated": True, "candidates": []},
        unavailable={"file list": "HTTP 409"},
    )
    note = ai_policy_gate(data).note
    assert "The file list could not be read (HTTP 409)." in note
    assert "too large for one file listing" in note


def test_a_note_when_some_files_could_not_be_read():
    data = repo_data(unavailable={"files": "not in the cache"})
    note = ai_policy_gate(data).note
    assert "Some of the files were not read (not in the cache)." in note
    assert "file list" not in note


def test_a_file_over_a_limit_is_not_called_absent():
    reason = "CONTRIBUTING.md is above 400 KB"
    data = repo_data(unavailable={"files": reason}, left_out=["CONTRIBUTING.md"])
    gate = ai_policy_gate(data)
    assert gate.note == f"Some of the files were not read ({reason})."
    assert gate.extra["files_left_out"] == ["CONTRIBUTING.md"]
    assert "files_left_out" not in ai_policy_gate(repo_data()).extra


def listed(*paths: str) -> dict:
    return {"candidates": [{"path": path, "size": 10} for path in paths]}


@pytest.mark.parametrize("path", ["AI_POLICY.md", ".github/AI_POLICY.md", "docs/ai-policy.md"])
def test_an_ai_policy_that_was_not_read_is_unclear_and_not_none_found(path):
    rest = guide("Please run the tests.")
    gate = ai_policy_gate(repo_data(tree=listed("CONTRIBUTING.md", path), files=[rest]))
    assert (gate.status, gate.summary) == (policy.UNCLEAR, f"unclear, {path} was not read")
    assert gate.extra["reason"] == f"{path} may be an AI policy by its name, and it was not read"
    # Once it was read, the verdict is about what it says.
    said = source(path, "Please be kind.", policy.KIND_AI_POLICY)
    gate = ai_policy_gate(repo_data(tree=listed("CONTRIBUTING.md", path), files=[rest, said]))
    assert "was not read" not in gate.summary


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Do not use AI tools.", policy.BAN),
        ("You must disclose AI use.", policy.DISCLOSURE),
        ("You must review all AI-generated code before you submit it.", policy.REVIEW),
        # "No condition matched" cannot be said without the policy.
        ("AI tools are welcome.", policy.UNCLEAR),
    ],
)
def test_a_rule_in_another_file_counts_when_the_ai_policy_was_not_read(text, status):
    gate = ai_policy_gate(repo_data(tree=listed("AI_POLICY.md"), files=[guide(text)]))
    assert (gate.status, len(gate.evidence)) == (status, 1)


def test_another_file_that_was_not_read_does_not_make_the_ai_policy_unclear():
    data = repo_data(tree=listed("CONTRIBUTING.md", ".github/workflows/cla.yml"))
    assert ai_policy_gate(data).status == policy.NONE_FOUND


def test_every_matched_policy_line_is_kept_as_evidence():
    # The text report prints the first lines and points to --json for the rest.
    lines = "\n\n".join(f"Rule {n}: you must disclose any use of AI tools." for n in range(10))
    gate = ai_policy_gate(repo_data(files=[guide(lines)]))
    assert len(gate.evidence) == 10
    assert gate.extra["matches"] == 10


# ------------------------------------------------------------------------ misc


def test_line_url():
    file = guide("x")
    assert line_url(file, 4) == f"{BLOB}/CONTRIBUTING.md?plain=1#L4"
    assert line_url(file, 4, 4) == f"{BLOB}/CONTRIBUTING.md?plain=1#L4"
    assert line_url(file, 4, 9) == f"{BLOB}/CONTRIBUTING.md?plain=1#L4-L9"


def test_evaluate_returns_the_gates_in_report_order():
    gates = evaluate(repo_data(), {})
    assert list(gates) == [
        "pr_creation",
        "bot_closures",
        "ci_approval",
        "dco",
        "cla",
        "branch_rules",
        "ai_policy",
    ]
    for gate in gates.values():
        as_json = gate.to_json()
        assert as_json["key"] == gate.key
        assert isinstance(as_json["evidence"], list)


def test_held_runs_count_what_github_listed_when_its_total_is_larger():
    runs = [run(2, "a" * 40), run(1, "b" * 40)]
    gate = ci_approval_gate(repo_data(runs={"total_count": 3, "runs": runs}))
    assert gate.summary == "2 workflow runs on 2 fork commits were held for maintainer approval"
    assert (gate.extra["held_runs"], gate.extra["held_runs_listed"]) == (3, 2)


def test_one_held_run_is_singular():
    gate = ci_approval_gate(repo_data(runs={"total_count": 1, "runs": [run(1, "a" * 40)]}))
    assert gate.summary == "1 workflow run on 1 fork commit was held for maintainer approval"


def test_a_full_page_of_held_runs_reports_the_total():
    runs = [run(n, f"{n % 40:040x}") for n in range(100)]
    gate = ci_approval_gate(repo_data(runs={"total_count": 1250, "runs": runs}))
    assert gate.summary == (
        "GitHub lists 1,250 workflow runs held for maintainer approval since 2026-03-03. "
        "Of the newest 100, 100 are on 40 fork commits in the window"
    )
    assert len(gate.evidence) == 3


def test_older_held_runs_that_were_not_read_are_noted():
    # The newest 100 are all after the end of the window, 2026-06-01.
    runs = [run(n, f"{n:040x}", created_at="2026-06-10T08:00:00Z") for n in range(100)]
    gate = ci_approval_gate(repo_data(runs={"total_count": 350, "runs": runs}))
    assert (gate.status, gate.summary) == (
        "not_observed",
        "none of the newest 100 held runs is on a fork commit in the window",
    )
    assert gate.note.endswith(
        "GitHub lists 350 held runs since 2026-03-03. The older ones were not read."
    )
    assert gate.extra == {"held_runs": 350}
    # With 100 in all, nothing is left to read.
    gate = ci_approval_gate(repo_data(runs={"total_count": 100, "runs": runs}))
    assert gate.summary == "no run is waiting for approval"
    assert "not read" not in gate.note


def test_a_held_run_on_a_branch_of_the_repository_is_not_an_outside_run():
    runs = [
        run(3, "a" * 40, head_repository="newcomer/demo"),
        run(2, "b" * 40, head_repository="octo/demo"),
        run(1, "c" * 40, head_repository="Octo/Demo"),
    ]
    gate = ci_approval_gate(repo_data(runs={"total_count": 3, "runs": runs}))
    assert gate.summary == "1 workflow run on 1 fork commit was held for maintainer approval"
    assert gate.extra["own_branch_runs"] == 2
    assert gate.note.endswith(
        "2 held runs are on a branch of the repository itself and not counted."
    )


def test_held_runs_on_own_branches_alone_show_no_outside_run_waiting():
    runs = [run(1, "a" * 40, head_repository="octo/demo")]
    gate = ci_approval_gate(repo_data(runs={"total_count": 1, "runs": runs}))
    assert (gate.status, gate.summary) == ("not_observed", "no run is waiting for approval")
    assert gate.note.endswith("1 held run is on a branch of the repository itself and not counted.")
    assert gate.extra == {"own_branch_runs": 1}


def test_a_held_run_whose_fork_was_deleted_still_counts():
    runs = [run(1, "a" * 40, head_repository=None)]
    gate = ci_approval_gate(repo_data(runs={"total_count": 1, "runs": runs}))
    assert gate.status == "observed"


def test_a_run_created_after_the_window_is_left_out():
    # The window of these tests ends on 2026-06-01.
    runs = [run(2, "a" * 40, created_at="2026-06-10T08:00:00Z"), run(1, "b" * 40)]
    gate = ci_approval_gate(repo_data(runs={"total_count": 2, "runs": runs}))
    assert gate.summary == "1 workflow run on 1 fork commit was held for maintainer approval"
    assert [e.quote for e in gate.evidence] == [
        'workflow "tests" on commit bbbbbbb, created 2026-05-02'
    ]


# ------------------------------------------- independent review, 2026-12-09


@pytest.mark.parametrize(
    ("sentence", "dco", "cla"),
    [
        # What follows "instead of" is what the project does not use.
        ("We use the DCO instead of a CLA.", FOUND, NOT_REQUIRED),
        ("Instead of a CLA, we use the Developer Certificate of Origin.", FOUND, NOT_REQUIRED),
        # Optional in so many words, in the same sentence.
        ("You may sign off your commits if you like, but it is not required.", NOT_REQUIRED, None),
        # Other projects' rules.
        ("Note that projects such as Kubernetes require a CLA, but we do not.", None, NOT_REQUIRED),
        ("Projects such as Kubernetes require a CLA.", None, MENTIONED),
        (
            "Unlike Kubernetes, which requires a CLA, we only ask for a DCO sign-off.",
            FOUND,
            MENTIONED,
        ),
        # Each requirement is read in its own clause.
        ("Commits must be signed off (DCO), but a CLA is not required.", FOUND, NOT_REQUIRED),
        ("The CLA is required, and squashing commits is optional.", None, FOUND),
        ("You must sign the CLA, although this is not required for typo fixes.", None, FOUND),
        ("We require a CLA, such as the Apache ICLA.", None, FOUND),
        ("We do not accept pull requests without a signed CLA.", None, FOUND),
        # What a command does is no rule.
        ("For example, git commit -s adds a Signed-off-by line.", MENTIONED, None),
    ],
)
def test_how_a_sentence_about_the_dco_or_a_cla_is_read(sentence, dco, cla):
    data = repo_data(files=[guide(sentence + "\n")])
    assert signoff_gate(data, {}).status == (dco or NOT_FOUND)
    assert cla_gate(data, {}).status == (cla or NOT_FOUND)
