# Test fixtures

`cache/` is a mergeodds cache that holds the 53 responses of one real report:

```bash
mergeodds marshmallow-code/marshmallow --since 2026-07-15
```

It was read without a token on 2026-12-04. The tests replay it with the clock fixed at
2026-12-04 12:45 UTC, so they need no network and always see the same data.

It also holds two answers that were added later: the 404 answers for `.github/PULL_REQUEST_TEMPLATE`
and `.github/pull_request_template` in `marshmallow-code/.github`. mergeodds asks for these names
since it also reads an owner's template without an extension. Both names were absent there when they
were checked on 2026-12-18 (UTC). The answers were written with mergeodds' own cache code and carry
the time of the other answers from that repository, 2026-12-04 12:41:54 UTC, so that the replay
stays on one day.

The pull request numbers, dates, states, author associations, commit ids, check names and workflow
runs are the real ones. `tools/make_fixture.py` changed these things when it copied the responses:

- Logins of people are replaced by `user-001`, `user-002` and so on, in the structured fields and
  in mentions inside bot comments. Bot accounts keep their names.
- Pull request titles are replaced by `pull request <number>`.
- Bot comments are cut at their first HTML tag.
- The text of each document is replaced by a stand-in from `docs/`. The stand-ins were written for
  these tests and are not the policy of any project.

To record a new fixture, run the report once so that its responses are in the cache, then:

```bash
python tools/make_fixture.py marshmallow-code/marshmallow \
    --since 2026-07-15 --now 2026-12-04T12:45:00Z --out tests/fixtures/cache \
    --doc AI_POLICY.md=tests/fixtures/docs/ai_policy.md \
    --doc CONTRIBUTING.md=tests/fixtures/docs/contributing.md
```

Several tests assert numbers from this recording (search the tests for `recorded`), so a new
recording needs those numbers updated.

## Stand-ins for three AI policies

`docs/pr_template_ai_section.md`, `docs/agents_disclosure.md`, `docs/pr_template_ai_usage.md` and
`docs/pr_template_explain.md` repeat the layout of the AI sections in three projects' files, read
on 2026-12-09: the pull request template of astropy/astropy, the `AGENTS.md` and pull request
template of scikit-learn/scikit-learn, and the pull request template of curl/curl. The layout is
kept: the headings, the `REQUIRED` and `MUST` markers, the comment blocks, the tick box and the list
of uses. The sentences are new and are not those projects' text. `tests/test_policy.py` checks the
verdict of each.
