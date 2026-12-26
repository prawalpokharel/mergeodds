"""What is added to a rule, and where it stands.

"AI-generated code is not accepted" is a ban. "... in tests" makes it a rule for some of the work,
"... without disclosure" a disclosure rule, and "... in this project" changes nothing. Every
addition is tried at the end of a rule, after a comma, in brackets, after a dash, in front of the
rule and in the middle of it.
"""

import pytest

from mergeodds import policy
from mergeodds.policy import ALLOWED, BAN, DISCLOSURE, NONE_FOUND, REVIEW, UNCLEAR

BANS = (
    "AI-generated code is not accepted",
    "We do not accept AI-generated code",
    "The use of AI tools is forbidden",
    "Do not submit AI-generated pull requests",
)
PERMITS = (
    "AI tools are allowed",
    "You may use AI tools",
    "AI-generated code is accepted",
    "We welcome AI-assisted contributions",
)
IN_THE_MIDDLE = {
    BAN: ("AI-generated code {} is not accepted", "The use of AI tools {} is forbidden"),
    ALLOWED: ("AI-generated code {} is allowed", "The use of AI tools {} is permitted"),
}
AFTER = ("{0} {1}.", "{0}, {1}.", "{0} ({1}).", "{0} - {1}.")


def verdict_of(text, path="CONTRIBUTING.md", kind=policy.KIND_CONTRIBUTING):
    return policy.classify([(path, text + "\n", kind)]).verdict


def with_front(addition, rule):
    rest = rule if rule.startswith("AI") else rule[0].lower() + rule[1:]
    return f"{addition[0].upper()}{addition[1:]}, {rest}."


def everywhere(addition, rules, category, front=True, middle=True):
    """The rule with the addition in every place where it reads as English."""
    texts = [form.format(rule, addition) for rule in rules for form in AFTER]
    if front:
        texts += [with_front(addition, rule) for rule in rules]
    if middle:
        texts += [form.format(addition) + "." for form in IN_THE_MIDDLE[category]]
        texts += [
            form.format(f", {addition},").replace(" ,", ",") for form in IN_THE_MIDDLE[category]
        ]
    return texts


def wrong(texts, accepted):
    return [(verdict, text) for text in texts if (verdict := verdict_of(text)) not in accepted]


HARMLESS = [
    "in this project",
    "in our repositories",
    "at this time",
    "for now",
    "for legal reasons",
    "from anyone",
    "in general",
    "under our current policy",
    "for all contributions",
    "as a matter of principle",
    "regardless of size",
]


@pytest.mark.parametrize("addition", HARMLESS)
def test_a_harmless_addition_changes_nothing(addition):
    assert not wrong(everywhere(addition, BANS, BAN), (BAN,))
    assert not wrong(everywhere(addition, PERMITS, ALLOWED), (ALLOWED,))


LIMITS = [
    "in tests",
    "in the core module",
    "in some cases",
    "in small amounts",
    "in release branches",
    "for small fixes",
    "for security fixes",
    "for the website",
    "for version 2",
    "from new contributors",
    "from trusted contributors",
    "during the freeze",
    "on weekends",
    "on Windows",
    "under certain conditions",
    "with a few exceptions",
    "with approval",
    "with caution",
    "as a last resort",
    "as an experiment",
    "via the bounty program",
    "upon request",
    "subject to approval",
    "between releases",
    "at the discretion of the maintainers",
    "some of the time",
    "temporarily",
    "before the release",
    "outside of tests",
    "except in tests",
]


@pytest.mark.parametrize("addition", LIMITS)
def test_an_addition_that_limits_a_rule_makes_the_verdict_unclear(addition):
    middle = addition not in ("as a last resort", "at the discretion of the maintainers")
    assert not wrong(everywhere(addition, BANS, BAN, middle=middle), (UNCLEAR,))
    assert not wrong(everywhere(addition, PERMITS, ALLOWED, middle=middle), (UNCLEAR,))


# "As a rule" and "probably": the project still closes it, so the ban stands. A permission
# with such a word may be refused, so there the reader has to decide.
AS_A_RULE = [
    "usually",
    "typically",
    "normally",
    "probably",
    "likely",
    "mostly",
    "ordinarily",
    "almost always",
    "most of the time",
    "for the most part",
    "more often than not",
    "by and large",
    "in most cases",
    "in all likelihood",
]
IN_GENERAL = ["generally", "in general", "generally speaking", "as a rule", "as a general rule"]
# "Some of the time" and "perhaps": nobody can tell what happens to one contribution.
SOME_OF_THE_TIME = [
    "sometimes",
    "occasionally",
    "often",
    "frequently",
    "rarely",
    "possibly",
    "perhaps",
    "partly",
    "at times",
    "now and then",
    "every so often",
    "once in a while",
    "some of the time",
    "half the time",
    "in part",
    "to some extent",
    "here and there",
    "more or less",
]


@pytest.mark.parametrize("addition", AS_A_RULE)
def test_a_ban_that_holds_as_a_rule_is_a_ban_wherever_the_word_stands(addition):
    assert not wrong(everywhere(addition, BANS, BAN), (BAN,))
    assert not wrong(everywhere(addition, PERMITS, ALLOWED), (UNCLEAR,))


@pytest.mark.parametrize("addition", IN_GENERAL)
def test_in_general_changes_neither_a_ban_nor_a_permission(addition):
    assert not wrong(everywhere(addition, BANS, BAN), (BAN,))
    assert not wrong(everywhere(addition, PERMITS, ALLOWED), (ALLOWED,))
    assert verdict_of(f"AI tools are {addition} allowed.") == ALLOWED
    assert verdict_of(f"AI-generated code is, {addition}, not accepted.") == BAN


@pytest.mark.parametrize("addition", SOME_OF_THE_TIME)
def test_a_rule_that_holds_only_some_of_the_time_decides_nothing(addition):
    assert not wrong(everywhere(addition, BANS, BAN), (UNCLEAR,))
    assert not wrong(everywhere(addition, PERMITS, ALLOWED), (UNCLEAR,))


@pytest.mark.parametrize("word", ["typically", "usually", "generally", "normally", "probably"])
def test_every_hedge_word_before_closed_is_read_alike(word):
    for text in (
        f"AI-generated pull requests will {word} be closed.",
        f"AI-generated pull requests will *{word}* be closed without a review.",
        f"AI-generated pull requests are {word} closed.",
        f"AI-generated pull requests will, {word}, be closed.",
        f"We {word} close AI-generated pull requests.",
    ):
        assert verdict_of(text) == BAN, text


@pytest.mark.parametrize("word", ["sometimes", "often", "occasionally", "possibly", "rarely"])
def test_a_weak_hedge_before_closed_decides_nothing(word):
    for text in (
        f"AI-generated pull requests will {word} be closed.",
        f"AI-generated pull requests are {word} closed.",
        f"We {word} close AI-generated pull requests.",
    ):
        assert verdict_of(text) == UNCLEAR, text


@pytest.mark.parametrize(
    ("addition", "expected"),
    [
        ("with disclosure", DISCLOSURE),
        ("with a label", DISCLOSURE),
        ("if you disclose it", DISCLOSURE),
        ("as long as you say so", DISCLOSURE),
        ("after human review", REVIEW),
        ("with human oversight", REVIEW),
        ("if you have reviewed it", REVIEW),
        ("as long as you understand it", REVIEW),
    ],
)
def test_a_permission_with_a_condition(addition, expected):
    texts = everywhere(addition, PERMITS, ALLOWED, middle=False)
    assert not wrong(texts, (expected, UNCLEAR))
    assert verdict_of(f"AI tools are allowed {addition}.") == expected
    assert verdict_of(with_front(addition, "AI tools are allowed")) == expected


@pytest.mark.parametrize(
    ("addition", "expected"),
    [
        ("without disclosure", DISCLOSURE),
        ("unless you disclose it", DISCLOSURE),
        ("if it is not labelled", DISCLOSURE),
        ("without human review", REVIEW),
        ("unless you have reviewed it", REVIEW),
        ("if you have not tested it", REVIEW),
    ],
)
def test_a_ban_with_a_condition(addition, expected):
    rules = BANS[:2]
    assert not wrong(everywhere(addition, rules, BAN, middle=False), (expected, UNCLEAR))
    assert verdict_of(f"AI-generated code is not accepted {addition}.") == expected


@pytest.mark.parametrize(
    "text",
    [
        "With the rise of AI tools, we no longer accept AI-generated code.",
        "As a small team, we do not accept AI-generated code.",
        "While we like new tools, AI-generated code is not accepted.",
        "While the copyright question is open, AI-generated code is not accepted.",
        "Until the legal questions are settled, AI-generated code is not accepted.",
        "AI-generated code is not accepted as long as the licence is unclear.",
        "To keep the code clean, we do not accept AI-generated code.",
        "After a long discussion, we do not accept AI-generated code.",
        "Given the number of bad patches, AI-generated code is not accepted.",
        "As of 2026, AI-generated code is not accepted.",
        "No matter which tool you use, AI-generated code is not accepted.",
        "AI-generated code, which wastes our time, is not accepted.",
        "AI-generated code, text or images, are not accepted.",
        "AI-generated code, as stated in our policy, is not accepted.",
        "Even for small fixes, AI-generated code is not accepted.",
        "We close AI-generated pull requests before anyone reads them.",
        "Anything from an LLM is rejected.",
    ],
)
def test_background_is_no_limit(text):
    assert verdict_of(text) == BAN


@pytest.mark.parametrize(
    "subject",
    [
        "from students",
        "in the core module",
        "for the website",
        "for small fixes",
        "on weekends",
        "during the freeze",
        "against the stable branch",
        "with breaking changes",
    ],
)
def test_a_phrase_in_the_subject_limits_a_ban(subject):
    for text in (
        f"Contributions {subject} must not be AI-generated.",
        f"Code {subject} must not be written by AI.",
        f"Pull requests {subject} may not contain AI-generated code.",
        f"We do not accept pull requests {subject} that were generated by AI.",
    ):
        assert verdict_of(text) == UNCLEAR, text


@pytest.mark.parametrize("subject", ["", " to this project", " from anyone", " in our code base"])
def test_a_harmless_phrase_in_the_subject(subject):
    for text in (
        f"Contributions{subject} must not be AI-generated.",
        f"Code{subject} must not be written by AI.",
        f"Pull requests{subject} may not contain AI-generated code.",
    ):
        assert verdict_of(text) == BAN, text


@pytest.mark.parametrize(
    "inserted",
    ["copied from other projects", "that breaks the build", "not covered by tests"],
)
def test_a_phrase_between_commas_limits_a_rule(inserted):
    assert verdict_of(f"AI-generated code, {inserted}, is not accepted.") == UNCLEAR
    assert verdict_of(f"AI-generated code, {inserted}, is allowed.") == UNCLEAR


# What a condition is about decides and not a word in it.
NOT_ABOUT_AI = [
    "the issue is labelled",
    "you state your reasons",
    "you are specific",
    "you mention the issue number",
    "the code is in a good state",
    "you add a feature flag",
    "the tests pass",
    "it has tests",
    "you test on Linux",
    "you read the contributing guide",
    "a maintainer reviews it",
    "you explain the motivation",
]


@pytest.mark.parametrize("condition", NOT_ABOUT_AI)
def test_a_condition_about_something_else_is_neither_disclosure_nor_review(condition):
    for text in (
        f"AI tools are allowed as long as {condition}.",
        f"You may use AI tools if {condition}.",
        f"AI-generated code is not accepted unless {condition}.",
        f"We do not accept AI-generated code unless {condition}.",
    ):
        assert verdict_of(text) == UNCLEAR, text


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("you state which tool you used", DISCLOSURE),
        ("you label it as such", DISCLOSURE),
        ("it is clearly marked", DISCLOSURE),
        ("you tell us", DISCLOSURE),
        ("you have tested it", REVIEW),
        ("you can explain every line", REVIEW),
        ("a human has checked it", REVIEW),
        ("you take responsibility for it", REVIEW),
    ],
)
def test_a_condition_about_the_use_of_ai(condition, expected):
    for text in (
        f"AI tools are allowed as long as {condition}.",
        f"AI-generated code is not accepted unless {condition}.",
    ):
        assert verdict_of(text) == expected, text


# ------------------------------------------------------------------ tables
@pytest.mark.parametrize(
    ("title", "cell", "expected"),
    [
        ("Allowed?", "No", BAN),
        ("Allowed?", "Yes", ALLOWED),
        ("Can I use it?", "Yes", ALLOWED),
        ("Do we accept it?", "No", BAN),
        ("Allowed?", "Yes, with disclosure", DISCLOSURE),
        ("Disclosure required?", "Yes", DISCLOSURE),
        ("Blocks the merge?", "Yes", None),
        ("Blocks the merge?", "No", None),
        ("Takes longer?", "Yes", None),
        ("Accepted in the core?", "No", None),
        ("Can be merged automatically?", "No", None),
        ("Allowed without disclosure?", "No", None),
    ],
)
def test_the_title_of_a_column_is_read_whole(title, cell, expected):
    table = f"| What | {title} |\n|---|---|\n| AI-generated code | {cell} |"
    verdict = verdict_of(table)
    if expected is None:
        assert verdict in (UNCLEAR, NONE_FOUND)
    else:
        assert verdict == expected


# ------------------------------------------------- statements that are no rule
NO_RULE = [
    "If we ever ban AI-generated code, we will say so here.",
    "AI-generated code would not be accepted under the proposed policy.",
    "This draft says that AI-generated code is not accepted.",
    "The old policy said that AI-generated code is not accepted.",
    "A contributor told us that AI-generated code is not accepted by their employer.",
    "One of our users claimed that AI tools are allowed.",
    "The previous guidelines banned AI-generated code.",
    "The chatbot must not be used by children.",
    "The AI assistant in the editor must be reviewed before each release.",
    "Our model must disclose that it is an AI.",
    "We welcome feedback on our AI policy.",
    "You must review the AI policy before you contribute.",
    "We accept patches for the AI opponent.",
    "Tell us if you want to work on the AI engine.",
]


@pytest.mark.parametrize("text", NO_RULE)
def test_a_statement_that_only_looks_like_a_rule(text):
    for path, frame, kind in (
        ("CONTRIBUTING.md", "{}", policy.KIND_CONTRIBUTING),
        ("CONTRIBUTING.md", "# Contributing\n\n## AI tools\n\n{}", policy.KIND_CONTRIBUTING),
        ("AI_POLICY.md", "# AI policy\n\n{}", policy.KIND_AI_POLICY),
    ):
        assert verdict_of(frame.format(text), path, kind) in (UNCLEAR, NONE_FOUND), path


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Our policy says that AI-generated code is not accepted.", BAN),
        ("The council has stated that AI-generated code is not accepted.", BAN),
        ("AI tools must not be used by contributors.", BAN),
        ("If we find AI-generated code, we close the pull request.", BAN),
        ("Contributions must be written without AI tools.", BAN),
        ("We close pull requests generated by AI.", BAN),
        ("You may write your patch with Copilot.", ALLOWED),
        ("We have no problem with ChatGPT.", ALLOWED),
        ("Make sure the description states that AI was used.", DISCLOSURE),
        ("The pull request description must mention AI use.", DISCLOSURE),
        ("AI-generated pull requests will be closed without disclosure.", DISCLOSURE),
        ("AI-generated pull requests will be closed without review.", BAN),
        ("You must understand code written by an LLM before you submit it.", REVIEW),
        ("You no longer have to disclose AI use.", ALLOWED),
    ],
)
def test_a_statement_of_the_project_is_a_rule(text, expected):
    assert verdict_of(text) == expected


# ------------------------------------------------- credit for a tool, and mentioning it
FILES = (
    ("CONTRIBUTING.md", "{}", policy.KIND_CONTRIBUTING),
    ("AI_POLICY.md", "# AI policy\n\n{}", policy.KIND_AI_POLICY),
    ("AGENTS.md", "# AGENTS\n\n## Commits\n\n- {}", policy.KIND_AGENTS),
)


def in_every_file(text):
    return {verdict_of(frame.format(text), path, kind) for path, frame, kind in FILES}


@pytest.mark.parametrize(
    "text",
    [
        "Commits must not carry `Co-authored-by` lines for AI tools such as Copilot.",
        "Never list any agent, model or tool (AI-powered or not) in a `Co-authored-by` line.",
        'Never include "Generated with Claude Code" in a pull request.',
        "Do not write `Generated by ChatGPT` in commit messages.",
        "AI agents MUST NOT add Signed-off-by tags.",
        "Do not sign commits as an AI agent.",
        "Never attribute commits to an AI tool.",
        "Do not commit with an AI tool as the author.",
        "Leave out Generated-by trailers for AI tools.",
        "Strip the Co-authored-by trailer that Claude Code adds.",
        "Keep AI tools out of the list of authors.",
        "Please do not mention AI use in the title.",
        "Do not mark commits as AI-generated.",
        "Do not write that AI was used.",
        "We ask you not to list the AI tools that you used.",
        "Please do not add the AI label yourself.",
    ],
)
def test_turning_down_credit_or_a_mention_is_no_rule_on_ai_use(text):
    assert in_every_file(text) <= {UNCLEAR, NONE_FOUND}


@pytest.mark.parametrize(
    "text",
    [
        "Do not remove the Co-authored-by trailer that Claude adds.",
        "Do not use Co-authored-by for AI tools; use Assisted-by.",
        "AI tools must not be listed as co-authors. Use an Assisted-by trailer for them.",
        "Disclose AI use in the description, but do not add Co-authored-by trailers.",
        "Commits made with AI tools must not omit the Assisted-by trailer.",
        "Do not use AI tools without an Assisted-by trailer.",
        "If you do not mention AI use in the description, we will close the pull request.",
        "Do not mark AI-generated code as your own.",
        "Do not forget to mention AI use.",
    ],
)
def test_a_negation_can_still_ask_for_disclosure(text):
    assert in_every_file(text) == {DISCLOSURE}


def test_a_rule_beside_a_line_about_credit_is_still_read():
    assert in_every_file("Do not submit AI-generated code and do not add AI co-authors.") == {BAN}
    assert in_every_file("You may use AI tools, but do not add them as co-authors.") == {ALLOWED}
    text = "You must understand AI-generated code before you submit it, and never sign as an agent."
    assert in_every_file(text) == {REVIEW}


# What is missing can be said in many ways.
NOT_DISCLOSED = [
    "that do not mention AI use",
    "that don't say that AI was used",
    "that lack an AI disclosure",
    "missing an AI disclosure",
    "with no AI disclosure",
    "without an AI disclosure",
    "that omit the AI disclosure",
    "that hide the use of AI",
    "that fail to disclose AI use",
]
NOT_LABELLED = [
    "that do not have an AI label",
    "that are not labelled as such",
    "that do not say so",
    "that have no label",
    "with no disclosure",
    "lacking disclosure",
    "not labelled as such",
    "whose author did not disclose it",
]
NOT_REVIEWED = [
    "that have not been reviewed by a human",
    "that nobody has reviewed",
    "that you have not tested",
    "with no human review",
    "lacking human review",
    "that their author cannot explain",
]
REFUSED = (
    "{} will be closed.",
    "{} are not accepted.",
    "{} will not be merged.",
    "We do not accept {}.",
    "We close {}.",
    "Please do not submit {}.",
)


@pytest.mark.parametrize(
    ("subject", "endings", "expected"),
    [
        ("pull requests", NOT_DISCLOSED, DISCLOSURE),
        ("AI-generated pull requests", NOT_LABELLED, DISCLOSURE),
        ("AI-generated pull requests", NOT_REVIEWED, REVIEW),
    ],
)
def test_a_refusal_of_work_that_lacks_something(subject, endings, expected):
    for ending in endings:
        for form in REFUSED:
            text = form.format(f"{subject} {ending}")
            text = text[0].upper() + text[1:]
            assert verdict_of(text) == expected, text


def test_attribution_of_copied_work_is_no_disclosure_of_ai():
    text = "Do not submit AI output that copies from external sources without attribution."
    assert verdict_of(text) == UNCLEAR
    assert verdict_of("Never submit AI-generated code without attribution.") == DISCLOSURE


def test_a_review_rule_about_written_text_says_nothing_about_code():
    assert verdict_of("AI-generated comments must be reviewed by a human.") == UNCLEAR
    assert verdict_of("Do not post AI-generated comments without reviewing them.") == UNCLEAR
    text = "You must review AI-generated text and code before you submit it."
    assert verdict_of(text) == REVIEW


# ------------------------------------------------- AI as a topic and not as the tool
@pytest.mark.parametrize(
    "text",
    [
        "We take AI-generated pull requests seriously.",
        "We take more time to review AI-generated pull requests.",
        "We accept that AI tools are here to stay.",
        "We allow maintainers to close AI-generated pull requests.",
        "We welcome discussion about AI tools.",
        "We welcome your thoughts on AI-generated code.",
        "AI tools can create more work than they save.",
        "We do not accept pull requests about AI tools.",
        "We do not accept new features for the AI assistant.",
        "We reject the idea that AI tools will replace maintainers.",
        "We do not tolerate insults against people who use AI tools.",
        "Complaints about AI tools will be closed.",
        "Do not use this data to train AI models.",
        "AI crawlers are not allowed.",
        "Do not send AI vendors our way.",
        "Tell us what you think about AI tools.",
        "State your opinion on AI tools in the forum.",
        "Let us know which AI tools you recommend.",
        "Let us know if our AI rules are unclear.",
        "Label AI-generated samples in the data set with 1.",
        "Please read the section on AI tools before you open a pull request.",
        "You are responsible for your own AI costs.",
        "Review the AI roadmap before you open a feature request.",
        "If you used AI, expect a slower review.",
        "AI-generated code must be approved by a maintainer.",
    ],
)
def test_ai_as_a_topic_is_no_rule_on_ai_made_work(text):
    for path, frame, kind in FILES[:2]:
        assert verdict_of(frame.format(text), path, kind) in (UNCLEAR, NONE_FOUND), path


def test_the_lead_in_of_a_list_is_no_topic_of_its_items():
    policy_text = (
        "# AI policy\n\nThis project has strict rules for AI usage:\n\n"
        "- The person behind the pull request must fully understand all code.\n"
    )
    assert verdict_of(policy_text, "AI_POLICY.md", policy.KIND_AI_POLICY) == REVIEW


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We welcome contributions made with the help of AI tools.", ALLOWED),
        ("We welcome bug reports, patches and AI-assisted pull requests.", ALLOWED),
        ("We are happy to take AI-generated patches.", ALLOWED),
        ("You may use any editor, linter or AI tool.", ALLOWED),
        ("If you used AI, we do not mind.", ALLOWED),
        ("If an AI tool wrote the code, you are welcome to contribute it.", ALLOWED),
        ("There is no rule against AI tools.", ALLOWED),
        ("Under no circumstances may you submit code written by an LLM.", BAN),
        ("In no case do we accept code generated by AI.", BAN),
        ("At no time may code generated by AI be submitted.", BAN),
        ("We have a zero-tolerance policy for AI-generated pull requests.", BAN),
        ("Where AI was involved, we will close it.", BAN),
        ("If you used AI, mark it as such.", DISCLOSURE),
        ("AI-generated code requires a careful review by its author.", REVIEW),
    ],
)
def test_the_same_verbs_about_ai_made_work(text, expected):
    assert verdict_of(text) == expected


# ------------------------------------------------- tick boxes of a pull request template
def verdict_of_box(text):
    template = f"## Checklist\n\n- [ ] I added tests\n- [ ] {text}\n- [ ] I updated the docs\n"
    return verdict_of(template, ".github/PULL_REQUEST_TEMPLATE.md", policy.KIND_PR_TEMPLATE)


@pytest.mark.parametrize(
    "text",
    [
        "AI was used to write this code",
        "I used an LLM to draft the description",
        "This PR contains AI-generated code",
        "AI-assisted",
        "Written with AI assistance",
        "Any AI use is described above",
        "Copilot helped me with this change",
        "An AI agent wrote this pull request",
        "I worked with an AI assistant",
        "I have marked AI-generated parts",
    ],
)
def test_a_box_that_states_ai_use_asks_for_disclosure(text):
    assert verdict_of_box(text) == DISCLOSURE


@pytest.mark.parametrize(
    "text",
    [
        "I have reviewed all AI-generated code",
        "AI-generated code was tested by me",
        "All AI output was checked by hand",
        "I understand every line that the AI wrote",
        "The output of AI tools has been verified",
    ],
)
def test_a_box_that_confirms_a_review(text):
    assert verdict_of_box(text) == REVIEW


@pytest.mark.parametrize(
    "text",
    [
        "I have tested the AI module",
        "The AI engine passes its tests",
        "The chatbot still answers",
        "I ran the AI benchmark",
        "New AI backend",
        "AI features",
        "I have added the new model to the list of LLM providers",
        "The LLM client has tests",
        "I have not requested an AI review",
        "I have checked that the AI player can finish the level",
        "I have read the AI policy",
    ],
)
def test_a_box_about_something_else_that_is_called_ai(text):
    assert verdict_of_box(text) in (UNCLEAR, NONE_FOUND)


def test_a_box_with_only_the_name_of_a_tool_needs_a_heading_about_tools():
    asked = "### Which AI tools did you use?\n\n- [ ] Copilot\n- [ ] Claude\n- [ ] None\n"
    area = "### Area\n\n- [ ] Parser\n- [ ] AI\n- [ ] Docs\n"
    template = ".github/PULL_REQUEST_TEMPLATE.md"
    assert verdict_of(asked, template, policy.KIND_PR_TEMPLATE) == DISCLOSURE
    assert verdict_of(area, template, policy.KIND_PR_TEMPLATE) in (UNCLEAR, NONE_FOUND)


# ------------------------------------------------- rules that start later or ended
STATED = [
    ("AI-generated code is not accepted", BAN),
    ("you may use AI tools", ALLOWED),
    ("AI use must be disclosed", DISCLOSURE),
    ("you must review AI-generated code before you submit it", REVIEW),
]


@pytest.mark.parametrize(("rule", "expected"), STATED)
@pytest.mark.parametrize(
    "time",
    [
        "from now on",
        "effective immediately",
        "starting today",
        "as of 2026",
        "since last year",
        "going forward",
    ],
)
def test_a_rule_that_already_applies(rule, expected, time):
    front = f"{time[0].upper()}{time[1:]}, {rule}."
    end = f"{rule[0].upper()}{rule[1:]} {time}."
    assert (verdict_of(front), verdict_of(end)) == (expected, expected)


@pytest.mark.parametrize("rule", [rule for rule, _expected in STATED])
@pytest.mark.parametrize(
    "time",
    [
        "starting next year",
        "beginning next month",
        "from the next release on",
        "with version 3",
        "later this year",
        "in the future",
        "soon",
        "eventually",
        "once the new policy is approved",
        "by the end of the year",
    ],
)
def test_a_rule_that_starts_later_is_only_shown(rule, time):
    front = f"{time[0].upper()}{time[1:]}, {rule}."
    end = f"{rule[0].upper()}{rule[1:]} {time}."
    assert (verdict_of(front), verdict_of(end)) == (UNCLEAR, UNCLEAR)


@pytest.mark.parametrize(("rule", "expected"), STATED)
@pytest.mark.parametrize("time", ["starting in March", "effective 1 January 2026"])
def test_a_named_start_date_counts_but_not_for_a_permission(rule, expected, time):
    # The file outlives the date in it. Nobody should use AI tools before they are allowed.
    front = f"{time[0].upper()}{time[1:]}, {rule}."
    end = f"{rule[0].upper()}{rule[1:]} {time}."
    wanted = UNCLEAR if expected == ALLOWED else expected
    assert (verdict_of(front), verdict_of(end)) == (wanted, wanted)


@pytest.mark.parametrize(
    "text",
    [
        "Last year, AI-generated code was not accepted.",
        "In 2024, AI use had to be disclosed.",
        "We asked contributors to disclose AI use in 2024.",
        "For a while, AI-generated code had to be reviewed by a human.",
        "You used to have to disclose AI use.",
        "Disclosure of AI use will become mandatory.",
        "We will start to require disclosure of AI use in spring.",
        "We will soon stop accepting AI-generated code.",
        "During the freeze, all code must be written by humans.",
    ],
)
def test_a_rule_that_does_not_apply_today_is_only_shown(text):
    for path, frame, kind in FILES[:2]:
        assert verdict_of(frame.format(text), path, kind) in (UNCLEAR, NONE_FOUND), path


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("AI-generated code is not accepted, but this may change in the future.", BAN),
        ("AI-generated code is not accepted; we may revisit this next year.", BAN),
        ("We do not accept AI-generated code now or in the future.", BAN),
        ("Disclose AI use as soon as you open the pull request.", DISCLOSURE),
        ("Please disclose AI use in future pull requests.", DISCLOSURE),
        ("If you use AI, disclose it, or your pull request will eventually be closed.", DISCLOSURE),
        ("AI-generated code must be reviewed by a human before the next release.", REVIEW),
        ("You may use AI tools. This may change soon.", ALLOWED),
    ],
)
def test_a_time_that_is_not_the_start_of_the_rule(text, expected):
    assert verdict_of(text) == expected


# ------------------------------------------------- what is done with AI
@pytest.mark.parametrize("ruling", ["is allowed", "is welcome", "is not allowed", "is forbidden"])
@pytest.mark.parametrize(
    "doing",
    [
        "Reporting AI tools",
        "Discussing AI tools",
        "Discussion of AI-generated code",
        "Avoiding AI tools",
        "Criticism of AI tools",
        "Feedback on AI tools",
        "Disclosure of AI use",
        "Mentioning AI tools",
        "Banning AI-generated code",
    ],
)
def test_a_rule_on_something_else_done_with_ai(doing, ruling):
    assert verdict_of(f"{doing} {ruling}.") == UNCLEAR


@pytest.mark.parametrize(
    "doing",
    [
        "Using AI tools",
        "The use of AI tools",
        "Submitting AI-generated code",
        "Writing code with AI tools",
        "Copying code from ChatGPT",
    ],
)
def test_ways_to_make_work_with_ai(doing):
    assert verdict_of(f"{doing} is not allowed.") == BAN
    assert verdict_of(f"{doing} is allowed.") == ALLOWED


@pytest.mark.parametrize(
    "text",
    [
        "We recommend that you do not use AI tools.",
        "We would prefer that you do not use AI tools.",
        "We would rather you did not use AI tools.",
        "Our preference is that you do not use AI tools.",
        "It is better not to use AI tools.",
        "We are happy if you do not use AI tools.",
        "We hope that you do not submit AI-generated code.",
    ],
)
def test_a_wish_is_less_than_a_ban(text):
    assert verdict_of(text) == UNCLEAR


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We kindly ask that you do not use AI tools.", BAN),
        ("We have decided against any use of AI tools.", BAN),
        ("You agree that no AI tool was used to create your contribution.", BAN),
        ("AI use must be documented.", DISCLOSURE),
        ("The use of AI has to be made clear in the description.", DISCLOSURE),
        ("We expect transparency about AI use.", DISCLOSURE),
        ("A note about AI use is mandatory.", DISCLOSURE),
        ("Add a note when you had help from an AI.", DISCLOSURE),
        ("Leave a comment if an AI tool helped you.", DISCLOSURE),
        ("Write in the description whether you used AI.", DISCLOSURE),
        ("AI can assist, but you own the code.", REVIEW),
        ("We are happy for you to use Copilot.", ALLOWED),
        ("Feel free to let an AI write your patch.", ALLOWED),
        ("AI-generated comments must be clearly labelled.", UNCLEAR),
        ("You own the copyright of AI-generated code.", UNCLEAR),
    ],
)
def test_more_everyday_wordings(text, expected):
    assert verdict_of(text) == expected


# ------------------------------------------------- what a duty is about
def verdict_in_ai_section(text):
    return verdict_of(
        f"# Contributing\n\n## Using AI tools\n\nYou may use AI tools here.\n\n{text}"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Contributors who use Copilot must mention the issue they fix.",
        "If you used AI, state the licence of every dependency.",
        "When you use AI tools, please list the files you changed.",
        "Pull requests written with AI must name the issue they close.",
        "AI-assisted pull requests must have a ready label.",
        "If you used AI, the licence of the code must be stated.",
        "If you used AI, add the needs-review label.",
        "If you used AI, add a note to the changelog.",
        "If you used AI, start the title of your pull request with a verb.",
    ],
)
def test_a_duty_to_tell_something_else_is_no_disclosure_rule(text):
    assert verdict_of(text) in (UNCLEAR, NONE_FOUND)


@pytest.mark.parametrize(
    "text",
    [
        "You must document your use of AI tools.",
        "If an AI agent helped with your code, credit the tools you used.",
        "If an AI tool helped you, you must record which tool you used.",
        "The disclosure must describe how far the AI was involved.",
        "If you used AI, tell us about it.",
        "Explain how you used AI in this change.",
        "If you used AI, add a note saying so.",
        "Add the ai-assisted label to your pull request.",
        "Put [AI] at the start of the title of your pull request.",
        "Start the title of your pull request with [AI].",
        "If you used AI, put [AI] at the start of the title.",
        "If you used AI, say so at the end of the description.",
        "Commits made with Copilot get the [AI] prefix in their subject line.",
    ],
)
def test_a_duty_to_tell_the_ai_use(text):
    assert verdict_of(text) == DISCLOSURE


def test_the_name_of_the_tool_may_stand_a_few_words_away():
    text = "# AI policy\n\nEvery such change must include the full product name of the tools used."
    assert verdict_of(text, "AI_POLICY.md", policy.KIND_AI_POLICY) == DISCLOSURE


@pytest.mark.parametrize(
    "text",
    [
        "Issues about the [AI] opponent get the `ai` label.",
        "Use the [AI] label for issues about the bot opponent.",
        "Prefix the title of your pull request with [docs] or [fix].",
    ],
)
def test_a_tag_for_an_issue_or_another_kind_of_change(text):
    assert verdict_of(text) in (UNCLEAR, NONE_FOUND)


@pytest.mark.parametrize(
    "text",
    [
        "If a test is flaky, mention it.",
        "If you are unsure, say so.",
        "If you copied code from another project, say so.",
        "When the tests pass, say so.",
        "If you think the pull request was closed by mistake, say so.",
    ],
)
def test_a_pronoun_that_stands_for_something_else(text):
    assert verdict_in_ai_section(text) == ALLOWED


@pytest.mark.parametrize(
    "text",
    [
        "If you used one, say so.",
        "If you did, mention it in the pull request.",
        "If one wrote part of your change, say so.",
        "If you used one, let us know.",
    ],
)
def test_a_pronoun_that_stands_for_the_ai_use(text):
    assert verdict_in_ai_section(text) == DISCLOSURE


@pytest.mark.parametrize(
    "text",
    [
        "If you use AI tools, check that your email address is correct.",
        "If you use AI tools, go through the checklist.",
        "When you use AI tools, please look at the open issues.",
        "If you use AI tools, understand that maintainers are volunteers.",
        "If you use AI tools, review the checklist.",
        "If you use AI tools, you are responsible for the API costs.",
        "If you use AI tools, you are responsible for your own costs.",
        "If you use AI tools, the maintainers are responsible for releases.",
        "If you use AI tools, we take no responsibility for its output.",
    ],
)
def test_a_review_duty_about_something_else(text):
    assert verdict_of(text) in (UNCLEAR, NONE_FOUND)


@pytest.mark.parametrize(
    "text",
    [
        "If you used AI, review the code yourself.",
        "If an AI tool helped you, you must go through it line by line.",
        "If you use AI tools, you are responsible for the code you submit.",
        "If you use AI tools, you take full responsibility for it.",
        "If you use AI tools, you are accountable for the outcome.",
    ],
)
def test_a_review_duty_about_the_work(text):
    assert verdict_of(text) == REVIEW


# ------------------------------------------------- more wordings of a ban or a permission
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We neither want nor accept AI-generated code.", BAN),
        ("We do not accept AI-generated code or AI-generated tests.", BAN),
        ("No ChatGPT or Copilot may be used.", BAN),
        ("Contrary to what you may have heard, we do not ban AI-generated code.", ALLOWED),
        ("We lifted our ban on AI-generated code.", ALLOWED),
        ("We won't reject a pull request because AI wrote it.", ALLOWED),
        ("At the start of next year, AI-generated code will be banned.", UNCLEAR),
        ("AI use must be disclosed at the start of 2027.", UNCLEAR),
        ("Previously, AI use had to be disclosed.", UNCLEAR),
        ("We used to ban AI-generated code.", UNCLEAR),
    ],
)
def test_more_wordings_of_rules(text, expected):
    assert verdict_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I confirm that I wrote this change and that no AI tool was involved", BAN),
        ("This change was made without the help of AI", BAN),
        ("If AI tools were used, I have reviewed every line", REVIEW),
        ("If AI tools were used, I have said so in the description", DISCLOSURE),
    ],
)
def test_more_boxes(text, expected):
    assert verdict_of_box(text) == expected


def test_a_box_that_asks_for_other_work_after_a_condition_on_ai():
    assert verdict_of_box("If AI tools were used, I have updated the docs") in (UNCLEAR, NONE_FOUND)


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("## Description\n\n## AI usage\n\n", DISCLOSURE),
        ("## Description\n\n## AI usage (optional)\n\n", ALLOWED),
    ],
)
def test_an_empty_template_section_about_ai_use(template, expected):
    assert (
        verdict_of(template, ".github/PULL_REQUEST_TEMPLATE.md", policy.KIND_PR_TEMPLATE)
        == expected
    )


@pytest.mark.parametrize(
    "text",
    [
        "Say in the pull request that an agent wrote the change.",
        "Name the model you ran on in the commit message.",
    ],
)
def test_an_agent_file_that_asks_the_agent_to_say_so(text):
    assert (
        verdict_of(f"# Instructions for agents\n\n{text}", "AGENTS.md", policy.KIND_AGENTS)
        == DISCLOSURE
    )


# ------------------------------------------------- what a column title asks
def verdict_of_table(header, row):
    return verdict_of(f"# AI tools\n\n| {header} |\n|---|---|\n| {row} |")


@pytest.mark.parametrize(
    ("header", "row", "expected"),
    [
        ("Tool | Allowed?", "Copilot | Yes", ALLOWED),
        ("Tool | OK to use?", "ChatGPT | Yes", ALLOWED),
        ("Tool | Allowed?", "Copilot | No", BAN),
        # Only one kind of use is allowed.
        ("AI use | OK to use?", "Code completion | Yes", UNCLEAR),
    ],
)
def test_a_column_title_that_asks_for_permission(header, row, expected):
    assert verdict_of_table(header, row) == expected


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("Tool | Works offline?", "Copilot | Yes"),
        ("Tool | Free?", "Copilot | No"),
        ("Case | Human review required?", "AI-generated code | No"),
        ("Tool | Can open pull requests?", "Copilot | Yes"),
    ],
)
def test_a_column_title_about_something_else(header, row):
    assert verdict_of_table(header, row) in (UNCLEAR, NONE_FOUND)
