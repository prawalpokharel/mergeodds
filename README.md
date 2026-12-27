# mergeodds

How does a GitHub repository really treat pull requests from people outside the project?

`mergeodds` counts what happened to the pull requests opened in a recent window, separately for
outside contributors and for the project's own people. Next to those numbers it lists the rules a
newcomer has to meet: who may open a pull request at all, CI runs that wait for a maintainer, a DCO
or CLA, and what the project says about AI-assisted contributions. Each rule comes with the line it
was read from and a link.

It reads GitHub's public REST API, has no dependencies and needs no token for a single report.

## Try it

Install it from PyPI, with Python 3.10 or newer:

```bash
pip install mergeodds
```

From a checkout of this repository, `pip install .` works too.

```bash
mergeodds pdm-project/pdm --since 2026-07-15
```

```text
mergeodds 0.1.2  pdm-project/pdm
Pull requests opened 2026-07-15 to 2026-12-04 (142.6 days). GitHub data read between 2026-12-04
14:40 and 2026-12-09 06:43 UTC.
178 listed: 145 from outside contributors, 21 from members, owners and collaborators, 12 from bots
(left out).

                                        outside               inside
  pull requests                         145                   21
  distinct authors                      66                    1
  merged                                120 (83%)             18 (86%)
  closed without merge                  18 (12%)              2 (10%)
  still open                            7 (5%)                1 (5%)
  merged, of those decided              87%                   90%
  median time to merge                  12.4h                 42m
  authors with a merged pull request    57 of 66 (86%)        1 of 1 (100%)

  from pull request timelines           outside (40 of 145)   inside (not read)
  median time to first human response   12.6h (n=38)          –
  no human response so far              2 of 40               –
  closed with no human comment          6 of 40 (15%)         –
    of these, closed                    2 by the author, 4 by someone else
  40 of 145 outside pull requests were read, in a fixed random order (--sample). The timeline
  numbers describe that sample.
  Set GITHUB_TOKEN to read all of them.

Gates
  Who can open pull requests    anyone
      repository field: pull_request_creation_policy: "all"
      https://api.github.com/repos/pdm-project/pdm
  Closed by a bot               none of the 40 inspected outside PRs
  CI approval for outside PRs   2 workflow runs on 2 fork commits were held for maintainer approval.
                                Outside PRs with such a run on their latest commit: 2 of 145
      workflow run awaiting approval: workflow "Tests" on commit 335b22e, created 2026-11-26
      https://github.com/pdm-project/pdm/actions/runs/45730733230
      workflow run awaiting approval: workflow "Tests" on commit db37ada, created 2026-11-17
      https://github.com/pdm-project/pdm/actions/runs/44150667592
      A run leaves this state when a maintainer approves it, so this counts runs that are
      waiting now or were never approved.
  DCO sign-off                  not found
  CLA                           not found
  Rules on branch main          none visible
  AI contribution policy        allowed with human review
      AGENTS.md line 66: AI assistants may help write code, but a human contributor is
      accountable for every change.
      https://github.com/pdm-project/pdm/blob/28a9689686069b090df7385231958c37cb07d24d/AGENTS.md?plain=1#L66
      AGENTS.md line 70: AI assistants MUST NOT open, mark ready, approve, or merge a PR on
      their own, and MUST NOT write or check the attestation on the human's behalf.
      https://github.com/pdm-project/pdm/blob/28a9689686069b090df7385231958c37cb07d24d/AGENTS.md?plain=1#L70
      AGENTS.md line 68: A human MUST personally review the full diff, understand it, and
      confirm it is correct and intended before the PR is opened or marked ready for review.
      https://github.com/pdm-project/pdm/blob/28a9689686069b090df7385231958c37cb07d24d/AGENTS.md?plain=1#L68
      read: AGENTS.md, CONTRIBUTING.md, .github/PULL_REQUEST_TEMPLATE.md

0 API requests and 0 file downloads, 57 answers from the cache, no token.
These numbers describe the past and say nothing certain about your pull request. Small counts move a
lot. Read the linked sources before you rely on a gate.
```

Version 0.1.2 printed the report on 2026-12-26 from the cache, with
`--until 2026-12-04T15:31:04Z --offline` added, so its last line counts answers from the cache.
The timelines in it were read on 2026-12-04, and the list of pull requests and the gates on
2026-12-09. The first run, on 2026-12-04 with an empty cache, made 50 API requests and 8 file
downloads: 7 requests for the repository and its gates, 2 for the list of pull requests, 40
timelines and 1 search, which has its own limit. Both outputs are in
[docs/records](https://github.com/prawalpokharel/mergeodds/blob/main/docs/records/README.md). A run
today reads live data, so its numbers will differ.

How to read it:

- The first lines say when the data was read from GitHub. A report from the cache can combine
  answers of different days, and then both dates are given.
- **outside** are authors that GitHub labels as contributor, first-time contributor or without an
  association. **inside** are members, owners and collaborators. Bot accounts are left out of both.
- "merged, of those decided" leaves out the pull requests that are still open.
- "authors with a merged pull request" counts people. A few regulars with many pull requests
  cannot carry that number.
- The timeline rows cost one request per pull request, so without a token they come from a sample
  of 40. Every such number is printed with the count it is based on.
- Under Gates, an indented line is the evidence and the line below it is its link. "not found"
  means that none of the places the tool looks at showed the gate. It does not mean that the
  project has no such rule.

`--since` takes a date or a span such as `90d` or `26w`. The default is `180d`. `mergeodds --help`
lists the other options.

### Print a report again

The cache behind the reports in this README holds other people's account names and texts, so it is
not in the repository. `--offline` cannot print them on your machine, and without it the tool reads
GitHub as it is today. That goes for the report above, the two `compare` tables, the part of the
`pallets/flask` report and the JSON below.

One recorded report is in the repository. In a checkout this command prints it without a network:

```bash
mergeodds marshmallow-code/marshmallow --since 2026-07-15 --until 2026-12-04T12:45:00Z --offline --cache-dir tests/fixtures/cache
```

```text
mergeodds 0.1.2  marshmallow-code/marshmallow
Pull requests opened 2026-07-15 to 2026-12-04 (142.5 days). GitHub data as of 2026-12-04 12:41 UTC.
123 listed: 89 from outside contributors, 15 from members, owners and collaborators, 19 from bots
(left out).
```

The rest of the output is in
[docs/records](https://github.com/prawalpokharel/mergeodds/blob/main/docs/records/README.md). The
pull requests, dates and checks in it are real. The account names are replaced, and the documents
are stand-ins written for the tests, so its CLA and AI policy rows say nothing about that project.

## Compare repositories

```bash
mergeodds compare pdm-project/pdm pytest-dev/pytest python-humanize/humanize marshmallow-code/marshmallow pallets/flask --since 2026-07-15 --sample 20 --markdown
```

| repository | outside PRs | merged | of decided | to merge | first response | closed, no comment | open | AI policy | DCO | CLA | CI approval | who can open |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdm-project/pdm | 147 | 83% | 87% | 11.9h | 12.6h (20/20 answered) | 10% (n=20) | 5% | allowed with human review | not found | not found | held runs seen | anyone |
| pytest-dev/pytest | 456 | 14% | 21% | 5.9d | 7.2h (16/20 answered) | 15% (n=20) | 34% | disclosure required | not found | not found | held runs seen | anyone |
| python-humanize/humanize | 125 | 18% | 25% | 20.5d | 36.3h (13/20 answered) | 15% (n=20) | 29% | none found | not found | not found | held runs seen | anyone |
| marshmallow-code/marshmallow | 89 | 3% | 5% | 2.8d | 30.9h (14/20 answered) | 35% (n=20) | 26% | allowed with human review | not found | not found | held runs seen | anyone |
| pallets/flask | 41 | 0% | 0% | – | 27m (20/20 answered) | 30% (n=20) | 0% | ban | not found | not found | none seen | limited |

In "first response" the median covers the pull requests that were answered, and "13/20
answered" says how many of the 20 in the sample those are. In "closed, no comment" `n` is the
number of pull requests the share is based on. Without `--markdown` the table is aligned text,
and `--json` prints the full reports.

Five reports with timelines need more than the 60 requests an hour that GitHub allows without a
token. These five were read one at a time over a few hours on 2026-12-04, and the lists and gates
of all but `pallets/flask` again on 2026-12-09. Version 0.1.2 printed the table above on 2026-12-26
from that cache, with `--until 2026-12-04T23:59:59Z --offline` added. With `--sample 0` a repository
costs 7 requests plus one for every 100 pull requests listed, and the two timeline columns show a
dash.

The last row shows why the rules belong next to the numbers. This is part of the report for
`pallets/flask`:

```text
Gates
  Who can open pull requests    limited ("collaborators_only")
      repository field: pull_request_creation_policy: "collaborators_only"
      https://api.github.com/repos/pallets/flask
      GitHub does not say when this limit was set. The newest outside pull request in the
      window is #6162, opened on 2026-09-13, so the outside numbers can come from before the
      limit.
  ...
  AI contribution policy        ban
      pallets/.github: CONTRIBUTING.md line 22: AI-generated PRs and issues are closed on
      sight, without review or discussion.
      https://github.com/pallets/.github/blob/HEAD/CONTRIBUTING.md?plain=1#L22
      pallets/.github: CONTRIBUTING.md line 23: AI-generated contributions must not be
      reopened, cleaned up, or used as a base for further work.
      https://github.com/pallets/.github/blob/HEAD/CONTRIBUTING.md?plain=1#L23-L25
      read: .github/pull_request_template.md, docs/contributing.rst, pallets/.github:
      CONTRIBUTING.md
```

## JSON

`--json` prints everything the report is built from. `-o FILE` writes it to a file. This is a
shortened copy of the output for `pdm-project/pdm`:

```json
{
  "tool": {
    "name": "mergeodds",
    "version": "0.1.2"
  },
  "repo": "pdm-project/pdm",
  "data_read_at": "2026-12-04T14:40:20Z",
  "data_read_until": "2026-12-09T06:43:13Z",
  "window": {
    "since": "2026-07-15T00:00:00Z",
    "until": "2026-12-04T15:31:04Z",
    "days": 142.6
  },
  "counts": {
    "listed": 178,
    "outside": 145,
    "inside": 21,
    "bots_excluded": 12,
    "other_excluded": 0
  },
  "groups": {
    "outside": {
      "group": "outside",
      "prs": 145,
      "authors": 66,
      "authors_merged": 57,
      "share_authors_merged": 0.8636,
      "merged": 120,
      "closed_unmerged": 18,
      "open": 7,
      "open_draft": 0,
      "merge_rate": 0.8276,
      "merge_rate_decided": 0.8696,
      "share_closed_unmerged": 0.1241,
      "share_open": 0.0483,
      "median_hours_to_merge": 12.43,
      "p90_hours_to_merge": 145.25,
      "inspected": 40,
      "responded": 38,
      "no_response": 2,
      "response_unknown": 0,
      "median_hours_to_first_response": 12.59,
      "p90_hours_to_first_response": 106.58,
      "closed_unmerged_inspected": 10,
      "closed_no_human_comment": 6,
      "closed_no_human_comment_by": {
        "author": 2,
        "other": 4
      },
      "closed_human_comment_unknown": 0,
      "share_closed_no_human_comment": 0.15
    }
  },
  "gates": {
    "pr_creation": {
      "key": "pr_creation",
      "title": "Who can open pull requests",
      "status": "open",
      "summary": "anyone",
      "evidence": [
        {
          "where": "repository field",
          "quote": "pull_request_creation_policy: \"all\"",
          "url": "https://api.github.com/repos/pdm-project/pdm",
          "rule": null
        }
      ],
      "checked": [
        "repository fields has_pull_requests and pull_request_creation_policy"
      ],
      "note": null,
      "extra": {}
    }
  }
}
```

`data_read_at` and `data_read_until` are the times of the oldest and the newest answer in use.

Every gate has these fields. `status` and `summary` give the result. `evidence` lists what it
rests on, each item with `where`, `quote`, `url` and, for policy lines, the `rule` that matched.
`checked` names what was looked at. `note` and `extra` add remarks and details of that gate.

## Rate limits, the cache and tokens

- **Without a token** GitHub allows 60 API requests an hour for each IP address. A report costs 7
  requests, one more for every 100 pull requests listed, and one for each timeline (40 by
  default). A thread with more than 100 events is read further until a person has answered, for
  up to 5 requests or 500 events. A thread without an answer up to there counts as "not known". A
  run without a token and without a cached list also asks the search API once how many pull
  requests the window holds. Search has its own limit. File contents come from
  `raw.githubusercontent.com`, which does not count.
- **The cache.** Responses are kept in `~/.cache/mergeodds` (or `$XDG_CACHE_HOME/mergeodds`) for
  24 hours, so a second run of the same report costs nothing. Answers that no longer change are
  kept for 30 days: the timeline of a pull request that was closed more than two days before it
  was read, and the file list, files, check runs and statuses of a fixed commit. `--max-age HOURS`
  changes the 24 hours, `--refresh` ignores the cache, `--offline` reads only the cache, and
  `--cache-dir` or `MERGEODDS_CACHE_DIR` moves it. Offline, a file that is not in the cache is left
  out. The report of the repository says so, and a `compare` table does not.
- **When something goes wrong.** A broken connection is tried three times. An answer that does not
  have the form GitHub documents ends the run with a one-line message. So does a list whose next
  page is one that was already read, because the rest of that list is unknown. When the cache folder
  cannot be written, the report still comes out, a line on stderr says so, and the next run asks
  GitHub again.
- **What the cache holds.** API answers are cut down to a short list of fields before they are
  stored. For a pull request these are its number, title, link, state, draft flag and dates, the
  author's login, account type and association, the head commit and its repository, and the base
  branch. Some stored fields, such as the title and the base branch, are not used by a report.
  Comment text is kept for bot accounts only, cut to 300 characters. The files that are read for
  rules are stored whole.
- **When the limit runs out** while timelines are read, the report is printed with what was read
  and says after how many outside pull requests the reading stopped. The next run continues from
  the cache. `--wait` sleeps until the reset in place of stopping.
- **A busy repository.** When the window lists more than about 300 pull requests and the list
  would not fit in the requests that are left, the tool stops before it spends them and suggests a
  shorter window.
- **With a token.** Set `GITHUB_TOKEN` (or `GH_TOKEN`) for 5,000 requests an hour. The defaults
  then rise to 300 outside and 100 inside timelines, and `--sample all` reads every one. The token
  goes to `https://api.github.com` only. It is left out when a redirect leads to another host, port
  or scheme, and it is not written to the cache. mergeodds reads the token from these two variables
  and from nowhere else.

The exit code is 0 for a report, 2 for a mistyped command, 3 when the rate limit prevented the
report, 4 when the repository was not found and 1 for any other failure. `compare` prints a row
for every repository and exits with 0 unless all of them failed.

## What is counted

**Pull requests.** Every pull request created in the window, from the repository's pull request
list. This part is complete and is not a sample. The list has no page limit on purpose, because
the shares would be wrong with a part of it. `--since` keeps it short.

**Groups.** GitHub gives each pull request an `author_association`. `CONTRIBUTOR`,
`FIRST_TIME_CONTRIBUTOR`, `FIRST_TIMER` and `NONE` are counted as outside. `MEMBER`, `OWNER` and
`COLLABORATOR` are counted as inside. Accounts of type Bot, logins that end in `[bot]`, `-bot`,
`_bot`, `-robot` or `_robot`, and a short list of known automation accounts are left out.
`--bot LOGIN` adds one.

**Outcomes.** A pull request is merged, closed without a merge, or still open. "Merged, of those
decided" divides the merged ones by the merged and closed ones. The median time to merge runs from
creation to merge. "Authors with a merged pull request" is the share of distinct authors with at
least one merge in the window.

**Timelines.** For a sample of pull requests the tool reads the timeline of comments, reviews and
close events. The sample is the first N pull requests in a fixed pseudo-random order of their
numbers. It does not favour new or old pull requests, and a later run with a larger N reuses what
was read.

- *First human response* is the earliest comment, review, merge or close by someone who is neither
  the author nor a bot. A merge or a close counts because it is the first thing the author sees
  when nobody wrote before it. A close that a maintainer takes back within 10 minutes, by reopening
  the pull request, counts as a slip and not as a response. The close still counts when it stood
  longer, or when the author or a bot reopened the pull request. Labels, assignments and review
  requests do not count.
- *Closed with no human comment* counts pull requests that were closed without a merge and never
  got a comment or review from another person. The share is of all sampled pull requests, and the
  line below it says who closed them.
- *Not known.* At most 500 events of a timeline are read. When it goes on and no person had
  answered up to there, the pull request is not counted as unanswered. The row says "2 of 39, 1 not
  known", the heading of its column says "outside (all 40, 1 cut)", and a line below explains it.
  `cut_timelines` in the JSON holds the number. The median covers the known answers.

**Gates.**

| gate | where it is read from |
|---|---|
| Who can open pull requests | the repository fields `has_pull_requests` and `pull_request_creation_policy` |
| Closed by a bot | close events by bot accounts in the sampled timelines, with the bot's comment. A close after the part that was read is not known, and the row says so. |
| CI approval for outside PRs | the newest 100 workflow runs in the state `action_required` created since the start of the window. The report says when there are older ones. Runs created after the end of the window and runs on a branch of the repository itself are not counted. |
| DCO sign-off, CLA | the repository's sign-off setting, required status checks, the checks of one recent outside pull request, a `DCO` or `CLA` file, a workflow that runs such a check, sentences in the contributing guide and the pull request templates, and the first 300 characters of bot comments in the sample |
| Rules on the default branch | required reviews, code owner review, signed commits and required status checks, as far as the public API shows them |
| AI contribution policy | sentences in the files listed below |

**Which files are read.** In the repository itself:

- `CONTRIBUTING` or `CONTRIBUTE`, with or without a file extension, in the root, `.github/`, `doc/`
  or `docs/`
- `AGENTS.md`, `CLAUDE.md` and `GEMINI.md` in the root or `.github/`, and
  `.github/copilot-instructions.md`
- `pull_request_template` with the extension `.md`, `.txt` or none, and the `.md` files in a
  `pull_request_template/` folder, in the root, `.github/`, `doc/` or `docs/`
- text files whose name marks them as an AI policy, such as `AI_POLICY.md` or
  `docs/ai-guidelines.md`, up to three folders deep and outside folders such as `tests`, `examples`
  and `vendor`

A file named only `AI`, `LLM`, `GenAI` or `generative-ai`, such as `docs/AI.md`, may describe a
program, for example the computer players of a game. It counts as an AI policy when its text names
AI tools or AI-made work and speaks of contributions. Otherwise only its sentences about AI use
count. In the root or `.github/` such a file gives "unclear" when no rule is found in it.

Upper and lower case count as the same in these names. At most 16 files are read, those nearest
the root first, and none above 400 KB. The report says when a file was left out. When that file is
an AI policy by its name, "none found" and "allowed" become "unclear". A ban, a disclosure rule or a
review rule in another file still counts.

From the owner's `.github` repository the tool tries these paths and no others: the first of
`CONTRIBUTING.md`, `.github/CONTRIBUTING.md` and `docs/CONTRIBUTING.md` that exists, the first of
`AI_POLICY.md` and `.github/AI_POLICY.md`, and, when the repository has no template of its own,
the first of `.github/PULL_REQUEST_TEMPLATE.md`, `.github/pull_request_template.md`,
`.github/PULL_REQUEST_TEMPLATE` and `.github/pull_request_template`. Text in fenced code blocks is
skipped. The report names the files it read.

**DCO and CLA.** Each gets one of four results:

| result | meaning |
|---|---|
| found | a setting, check, file, workflow or bot comment shows it, or a sentence asks for it or says that the project uses it |
| the project says it is not required | a sentence says that there is none, that it was dropped or that it is optional |
| mentioned, and the line states no requirement | it is only named, recommended or discussed, the rule belongs to another project, or only some changes are exempt and nothing is said about the others |
| not found | everything else |

A sentence is read clause by clause, and the last clause that asks for the agreement or denies it
decides. "A CLA is not needed for documentation fixes, but code changes require one" is found.
"We used to require a CLA, but we dropped it in 2024" is not required. Within a paragraph a later
sentence can take an earlier one back. When two paragraphs or files disagree, the result is
"found", and the second line of evidence is the one that says the opposite. A sentence that names
the agreement in a wording that no pattern covers ends as "mentioned".

**AI contribution policy.** Sentences that talk about AI tools are matched against the keyword rules
in `src/mergeodds/policy.py`. These are the verdicts, in the order in which they are decided. The
first one that applies is the result:

| | what matched | verdict |
|---|---|---|
| 1 | a ban, and nothing that asks for disclosure or permits AI. A rule against hiding AI use agrees with a ban | ban |
| 2 | a ban together with a sentence that asks for disclosure, permits AI, seems to permit it or only discourages it, or a ban in one part of the code only | unclear |
| 3 | AI use has to be stated, or must not be hidden. This includes a ban that is lifted once the use is stated | disclosure required |
| 4 | a person has to read, check, test, understand or answer for the work, or only unreviewed, automated, one-shot, vibe-coded or mostly AI-made work is banned | allowed with human review |
| 5 | the only AI tick box in a pull request template confirms that no AI was used | ban, or unclear beside a sentence of row 6 |
| 6 | a sentence permits AI tools or makes disclosure optional, no condition matched, and no other sentence seems to limit AI use | allowed |
| 7 | AI tools are discussed or implied and none of the rules above matched, only a narrow rule did, or a permission stands beside a sentence that seems to limit AI use | unclear |
| 8 | no sentence in the files talks about AI tools | none found |

So a ban beats a review rule, disclosure beats a review rule, and a review rule beats a plain
permission. A ban beside a disclosure rule or a permission gives "unclear". The order is the same
for every file and heading.

**What counts as a rule.** A sentence counts only when it is about using AI tools for the work or
about work made with them. Any other sentence that talks about AI is shown and decides nothing.

- *Bans and permissions* count when they cover AI use or AI-made work as a whole. Words added to
  them have to be on a short list of additions that change nothing, such as "in this project" or
  "for any reason". Any other addition makes the rule narrow: a time, a person, a place, a kind of
  work or a case ("in tests", "for documentation", "unless a maintainer asked for it"). So are rules
  about AI-written issue text or comments, AI co-author trailers, AI-made images, the size of an
  AI-written change, or what a coding agent may do on its own. Narrow rules are shown and never
  decide the verdict.
- *A restriction that is not made* is a permission when it is about AI use: "We do not limit the
  use of AI tools", "We are not opposed to AI-assisted patches", "You do not have to avoid AI
  tools", "Nobody will penalize you for using AI tools". "We do not limit the size of AI-assisted
  patches" permits nothing and gives "unclear". A later clause that forbids or limits AI use wins:
  "We do not discourage AI tools; we forbid them" is a ban. Sentences that only come close give
  "unclear": "The Linux Foundation does not oppose AI tools" speaks for somebody else, "We cannot
  police the use of AI tools" says what is not enforced, and "We do not encourage AI tools" and
  "AI-assisted patches are not automatically rejected" leave the question open.
- *Usually and sometimes.* "AI-generated pull requests will usually be closed" is a ban, because
  that is what the project does as a rule. Typically, generally, normally, probably, "in most
  cases" and similar words are read the same way. So are mostly, mainly, largely and primarily when
  they belong to the rule: "We mostly close AI-generated pull requests" is a ban. "Pull requests
  that are mostly AI-generated will be closed" says how much of the work is by AI, and gives
  "allowed with human review". With a word for "some of the time" or "perhaps", such as sometimes,
  often, possibly or "in some cases", the sentence decides nothing and gives "unclear". A
  permission with a word of either kind gives "unclear" too, because yours may be the exception.
  Only "generally", "in general" and "as a rule" leave a permission as it is.
- *A disclosure rule* counts only when what has to be told is the AI use: that AI was used, which
  tool or model, how, which parts it wrote, the prompts, or a note or label that names AI ("Put
  [AI] at the start of the title of your pull request"). "Contributors who use Copilot must mention
  the issue they fix" is shown only. "Say so" or "mention it" counts when it stands for the AI use,
  and not in "If a test is flaky, mention it". What the project says it does not require, ask for or
  expect is set aside first. "You must disclose AI use, and we do not require a special label" still
  asks for disclosure, and so does "We do not ask how you used AI, only that you say so". "We do not
  ban AI tools or require you to disclose them" makes the disclosure optional.
- *A review rule* counts only when the contributor has to read, check, test, understand or answer
  for the work itself. "If you use AI tools, go through the checklist" and "you are responsible for
  the API costs" are shown only.
- *Time.* A rule that applies now counts, also after "from now on" or "as of 2026". A rule for a
  later time ("next year", "from version 3 on") and a rule described as past ("we used to ban AI
  tools") are shown only. A named start date ("effective 1 January 2026") counts for a ban, a
  disclosure or a review rule but not for a permission. "We lifted our ban on AI-generated code"
  is a permission.
- *Wishes and advice* ("we would prefer that you not use AI tools") give "unclear" and not a ban.
- *Tick boxes* in a pull request template ask for disclosure when they state AI use, and for
  review when they confirm a review. After a condition such as "If AI tools were used, I have ...",
  only what follows the condition decides. An empty template section headed "AI usage" asks for
  disclosure, and "(optional)" in its heading makes the disclosure optional.
- *Tables.* A bare yes or no in a cell counts only when its column title asks for the rule
  ("Allowed?", "OK to use?", "Must I disclose it?") or is neutral, such as "Status" or "Policy", in
  a row about an AI tool or AI-made work. A no under any other title, and the row of titles itself,
  state no rule.

Some sentences about AI are shown and state no rule of this project today: the rules of another
project, a rule that was dropped, a plan, an opinion, a question that people ask, or what the
maintainers do themselves. A sentence that names an AI section to read ("read the section on
AI-assisted changes, otherwise your pull request is closed") is not read as a ban.

Every matched sentence is in the `--json` output, whatever the verdict, with its file, line number,
link and rule. The terminal shows three and the number of the others. A sentence that decided the
verdict comes first, followed by one of every other kind, so a line that points another way is not
hidden. No verdict is inferred from silence.

## Limits

- **The numbers describe the past.** A merge rate counts what happened to other people's pull
  requests. It is not a probability for yours.
- **Small samples.** `pallets/flask` has 41 outside pull requests in 20 weeks. Without a token the
  timeline numbers rest on 40 pull requests or fewer, and a median over 13 answers moves by hours
  when one of them changes. No confidence interval is computed. Read `n`.
- **"Outside" is GitHub's label at the time of the run.** A person who became a member later
  counts as inside for their earlier pull requests too. `CONTRIBUTOR` covers a first merged patch
  and a hundredth, so outside does not mean first-time. Others report that GitHub labels a member
  whose organisation membership is private as a contributor. That was not checked here, and such a
  maintainer would count as outside.
- **Merged means merged on GitHub.** A project that applies patches by hand and then closes the
  pull request looks as if it rejects them.
- **Open pull requests** are neither a success nor a failure yet, which is why two merge rates are
  shown.
- **Bots** are recognised by account type and by name. Automation that runs under an ordinary
  account counts as a person until you name it with `--bot`.
- **Any comment or review counts as a response**, whatever it says. Reactions do not count.
- **CI approval is a lower bound.** A run leaves the waiting state once it is approved, so the
  count covers runs that wait now or were never approved. Zero does not show that approval is off.
- **A setting has no date.** GitHub does not say when pull requests were limited to
  collaborators, so the outside numbers of such a repository can come from before the limit. The
  report names the newest outside pull request for that reason.
- **Gates are found only where the tool looks.** A CLA bot that has not commented in the sample, a
  rule on a website and settings that the public API hides are missed.
- **The rules for sentences are literal and English only.** They match words and do not understand
  them, so an unusual wording can be missed or misread. [The check below](#how-the-rules-were-checked)
  says how often, and [a table](#known-misreadings) lists sentences that are misread. A rule has to
  name an AI tool, use a term such as "AI", "LLM" or "Copilot", or stand in a file or section about
  AI. Elsewhere a sentence that only implies AI ("all code must be written by a human") gives
  "unclear" at most. "Automated pull requests are not accepted" gives "unclear" everywhere, because
  automation is not only AI.
- **Other places are not read:** `README`, the code of conduct, issue templates, wikis and websites.
  When the verdict is "none found" or "unclear" and a file that was read links to a contributing or
  policy page outside the repository, the report names up to three such links as not read and
  counts the others.
- **Policy files are found by their names.** A page of product documentation with a name such as
  `docs/ai_use_cases.md` would be read as an AI policy file. The report lists the files it read.
- **A project can have the name of a tool.** In `openai/codex` the word "Codex" is read as the
  project, so "Do not use Codex on Windows 7" states no rule there. "Written with Codex" and
  "Do not use AI tools" still count.
- **In a game "AI" can be the computer player.** A bare "No AI" or "AI is not allowed" under a
  heading about the game, such as "Map rules" or "Multiplayer", gives "unclear". Under a heading
  that is not recognised as one about a game, the line is read as a rule about contributions, so
  check the quoted line in a game's repository.
- **A verdict is what the text says.** It does not show what maintainers do, and "none found" is
  not permission.
- **Only github.com.** GitHub Enterprise hosts are not supported.

### Known misreadings

These sentences came up while the rules were checked and are still misread. In most of them two
statements stand close together. A test holds each row.

| sentence | verdict | right would be |
|---|---|---|
| In most cases, maintainers will close AI-generated pull requests without a review. | allowed with human review | ban |
| You may use AI. You must disclose it, and you must not use it for security reports, which we close without reply. | allowed | disclosure required |
| Disclose AI use. Do not use AI tools to write security reports; we close them without a reply. | unclear | disclosure required |
| You must disclose AI use, and you do not have to name the tool. | allowed | disclosure required |
| You do not need to ask first, just disclose AI use in the pull request. | allowed | disclosure required |
| AI use must be disclosed, and this does not need to be long. | allowed | disclosure required |
| You must disclose AI use, and tests are encouraged. | allowed | disclosure required |
| We ask for nothing but disclosure of AI use. | allowed | disclosure required |
| We don't care which assistant you used, but we do care that you tell us you used one. | allowed | disclosure required |
| Document AI use in the pull request. | unclear | disclosure required |
| AI tools are allowed. It is nice to mention it. | disclosure required | allowed |
| AI tools are allowed and we will never ask you to disclose them. | disclosure required | allowed |
| Nothing in these guidelines obliges you to disclose that you worked with a coding assistant. | disclosure required | allowed |
| Please note that AI tools are allowed. | disclosure required | allowed |
| GitHub Copilot is allowed. | none found | allowed |
| We do not require you to disclose AI use, just tick the box if you tested it. | disclosure required | allowed |

Version 0.1.1 gives the same verdicts, except for the last one, which it reads as allowed.

## How the rules were checked

The rules for sentences are patterns, so they misread some wordings. Three checks show how often.

**The policy files the rules were written against.** The curated list
[open-source-ai-contribution-policies](https://github.com/melissawm/open-source-ai-contribution-policies)
links to 62 policy files inside repositories, and its columns give an expected verdict for each.
The rules give that verdict for 56 of them: 24 of 25 bans, 21 of 22 with required disclosure and 11
of 15 with human review. These files were read while the rules were written.

**The policy files of other repositories.**
[ai-policy-map](https://github.com/b84330808/ai-policy-map) publishes policy labels with the status
"reviewed". Its README says that its review passes were made by an AI coding agent that read each
cited file, so the labels are not hand-verified. 207 of its reviewed repositories are not in the
first list. They were split in two by a hash of the repository name. One half was read and used to
revise the rules. The other half was sealed, which means that it is only counted.

Six of the 100 sealed repositories were read after all. Reviews reported misread sentences in
neovim, zed, curl and scikit-learn, and bevy and godot were among the games that were used to check
the word "AI". Rules were changed for some of them. The last column therefore leaves out these six.

| label in ai-policy-map | verdict that agrees | half used to revise the rules | sealed, 94 not read |
|---|---|---|---|
| `banned` | ban | 8 of 10 | 3 of 7 |
| `allowed_with_disclosure` | disclosure required | 28 of 30 | 28 of 34 |
| `allowed` | allowed, or allowed with human review | 21 of 26 | 7 of 14 |
| `not_stated` | none found | 2 of 6 | 1 of 7 |
| all four | | 59 of 72 | 39 of 62 |

With the six it is 40 of 65. Two more labels, `human_text_only` and `needs_review`, have no
counterpart in mergeodds, so 35 and 32 repositories are not scored. Of the 13 and 23 disagreements
in the table, 11 and 13 are repositories where mergeodds answered "unclear". The sealed half agrees
less often than the half the rules were revised on, so expect more misses on repositories the rules
have not seen.

All 100 were counted eight times, each time on finished rules. The first four counts sorted
the labels into four coarse classes (ban, allowed under conditions, no verdict, nothing stated) and
gave 58, then 70 three times. Sorted the same way, the fifth and the sixth count, with the rules of
0.1.0 and 0.1.1, give 75 of 100. The seventh, with a first form of the 0.1.2 rules, gives 74: one
repository labelled `allowed_with_disclosure` went from "disclosure required" to "unclear". Its
files were not opened to see why. The way a disclosure rule is read beside "we do not require" was
then changed for sentences that another check had written. That change was finished before the
eighth count, which gives the same output as the seventh. The outputs of the fourth, the sixth and
the eighth count are in
[docs/records](https://github.com/prawalpokharel/mergeodds/blob/main/docs/records/README.md), and the earlier numbers come from
notes made at the time. The labels are not ground truth, so these figures show agreement between two
readers and not accuracy.

**Invented texts.** `tools/sentences` holds two sets of short texts that were written without a
look at the rules or their tests: 120 about AI use, 20 for each verdict, and 120 about a DCO or
CLA, 60 for each.

| set | first score | wrong and naming a rule | now | wrong and naming a rule |
|---|---|---|---|---|
| AI use | 81 of 120 | 6 | 107 of 120 | 0 |
| DCO and CLA | 89 of 120 | 7 | 89 of 120 | 7 |

The first score was taken once, before anyone read the misses. The misses of the AI set were then
read and the rules were extended for the kinds of wording they showed, so its score now is not a
held-out figure. Six earlier AI sets were used to write and extend the rules. The DCO and CLA rules
were not changed for the misses of their set. The other wrong answers claim no rule: "unclear",
"none found", "mentioned" or "not found". Read the quoted lines before you rely on a verdict.

`python tools/check_policy_rules.py` and `python tools/check_sentences.py` repeat these
measurements, and their last outputs are in [docs/records](https://github.com/prawalpokharel/mergeodds/blob/main/docs/records/README.md). Both public
lists are read at a fixed commit. ai-policy-map names a commit for every file, so its files do not
change. The curated list links to branches, so its files are read as they are on the day of the
download, and that number can drift. The check reads only the files the two lists name. A report
can find more files in a repository by their names, and the effect of that is not measured. The
first run downloads about 800 files from `raw.githubusercontent.com` and needs no token.

## Compared with an earlier count

An earlier one-off count, made without this tool on 2026-11-17, covers pull requests opened since
2026-07-15 by non-members. The same window in mergeodds:

```bash
mergeodds compare marshmallow-code/marshmallow pytest-dev/pytest pdm-project/pdm python-humanize/humanize --since 2026-07-15 --until 2026-11-18 --sample 0
```

| repository | earlier count | mergeodds: merged | merged, of decided |
|---|---|---|---|
| marshmallow-code/marshmallow | 4% | 4% | 5% |
| pytest-dev/pytest | 14% | 14% | 22% |
| pdm-project/pdm | 90% | 85% | 87% |
| python-humanize/humanize | 35% | 18% | 25% |

The first two agree. For pdm the earlier count is closest to the share of decided pull requests.
humanize is the one large difference, and its cause is not established. The earlier count left no
record of its method. The mergeodds columns use the states of 2026-12-09. With the states of
2026-11-17, rebuilt from the merge and close dates, humanize stands at 18% and 26%, so the time
that passed does not explain the gap. With those same states, counting bot pull requests as
outside and leaving out the open ones gives 36% for humanize (34 of 95), but the same rule gives
20% for marshmallow (14 of 69) and 41% for pytest (122 of 300).
[docs/records/earlier_count.py](https://github.com/prawalpokharel/mergeodds/blob/main/docs/records/earlier_count.py) computes these shares, and its
output is in the same folder.

## Related tools

- [firstmerge](https://github.com/officialasishkumar/firstmerge) measures how first-time
  contributors fare across a list of repositories, with a study of 77 CNCF projects. It is written
  in Go and needs a token.
- [ai-policy-map](https://github.com/b84330808/ai-policy-map) keeps a reviewed record of AI
  contribution policies, CLA and DCO requirements and who can open pull requests for a few hundred
  well-known repositories.
- [gh-pr-trust-scan](https://github.com/taiman724/gh-pr-trust-scan) looks for signs that a
  repository rejects AI-assisted pull requests. It needs a logged-in `gh`.

mergeodds puts the measured outcomes and the gates into one report for any repository you name,
works without a token, and reads CI approval holds from workflow runs.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The tests need no network. `tests/fixtures/cache` holds the responses of one real report with the
account names replaced. See [tests/fixtures/README.md](https://github.com/prawalpokharel/mergeodds/blob/main/tests/fixtures/README.md).

## Status

mergeodds is on [PyPI](https://pypi.org/project/mergeodds/).

- Tested: the test suite on Python 3.10, 3.11, 3.12, 3.13, 3.14 and 3.15 on macOS, and real runs
  without a token, on 2026-12-04 against the repositories shown above and on 2026-12-16 against
  `nlohmann/json`. The outputs shown here were printed from the cache on 2026-12-26.
- Not tested: Linux and Windows, and any run with a real token. The token path is covered by tests
  on a fake network only.

## Changes

**0.1.2**

- A timeline that is cut after 500 events without an answer now counts as "not known". 0.1.1
  reported it as "no human response so far". `cut_timelines` in the JSON is new.
- The report says when another limit left something out: a file above 400 KB or past the first 16,
  older held runs, checks past the first 100, and links that are not named.
- A next link back to the first page is caught before that page is read again.
- "We do not discourage AI tools; we forbid them" is a ban and not a permission. What a "not"
  permits has to be AI use, and a later clause that forbids or limits it wins.
- "We mostly close AI-generated pull requests" is a ban, as with "usually".
- "There is no need to avoid AI tools" was read as a ban and is a permission.
- What a project does not ask for is set aside before a disclosure rule is read. 0.1.1 read "We do
  not ban AI tools or require you to disclose them" as a disclosure rule, and "You must disclose AI
  use, and we do not require a special label" as none.
- An AI policy file above the size limit gives "unclear" and not "none found".
- A file title such as "Copilot Policy" or "Guidelines for AI-assisted contributions" and a
  repository name such as `langchain-ai/langchain` no longer hide a rule about Copilot or AI.
- "Copyright must be assigned to the foundation" shows a CLA, like "You must assign copyright".

**0.1.1**

- Corrected several misread sentences about AI tools and CLAs, a run that never ended on a repeated
  page link, and the rule for reopened pull requests.

## License

MIT. See [LICENSE](https://github.com/prawalpokharel/mergeodds/blob/main/LICENSE).
