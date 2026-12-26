"""How sentences about a CLA or a DCO sign-off read, seen through the two gates."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from helpers import typographic
from mergeodds import policy
from mergeodds.collect import Options, RepoData, SourceFile
from mergeodds.gates import FOUND, MENTIONED, NOT_FOUND, NOT_REQUIRED, cla_gate, signoff_gate

WHEN = datetime(2026, 6, 1, tzinfo=timezone.utc)


def repo_with(text: str, kind: str = policy.KIND_CONTRIBUTING, owner: str = "octo") -> RepoData:
    repo = {"full_name": f"{owner}/demo", "default_branch": "main"}
    data = RepoData(owner=owner, name="demo", repo=repo, options=Options(WHEN, WHEN))
    data.branch = {"name": "main", "sha": "abc", "protected": False, "required_contexts": []}
    data.rules = []
    data.files = [SourceFile("CONTRIBUTING.md", kind, text, "https://example.invalid/blob")]
    return data


def status_of(gate, text: str, **fields) -> str:
    """The status of a text, which is the same with typographic quotes and hyphens."""
    written = (text, typographic(text))
    statuses = {gate(repo_with(version + "\n", **fields), {}).status for version in written}
    assert len(statuses) == 1
    return statuses.pop()


def cla(text: str, **fields) -> str:
    return status_of(cla_gate, text, **fields)


def dco(text: str, **fields) -> str:
    return status_of(signoff_gate, text, **fields)


# ------------------------------------------------- one sentence about a CLA


@pytest.mark.parametrize(
    ("sentence", "status"),
    [
        # The four sentences of the review of 2026-12.
        ("Unlike many projects, we do not ask you to sign a CLA.", NOT_REQUIRED),
        ("We used to require a CLA, but we dropped it in 2024.", NOT_REQUIRED),
        ("A CLA is not needed for documentation fixes, but code changes require one.", FOUND),
        # What the small changes do not need, the others do.
        ("Typo fixes don't need a CLA, but anything larger does.", FOUND),
        ("Typo fixes don't need a CLA, but anything more than that will.", FOUND),
        ("Typo fixes don't need a CLA, but bigger ones do.", FOUND),
        ("Typo fixes don't need a CLA. More substantial ones do.", FOUND),
        ("You don't need a CLA for typo fixes, but you do for anything larger.", FOUND),
        ("A CLA is not needed for typo fixes, but it is for anything larger.", FOUND),
        ("A CLA is not required for docs, but is for code.", FOUND),
        ("For typo fixes you do not need a CLA, for everything else you do.", FOUND),
        ("Typo fixes are exempt from the CLA. Larger changes are not.", FOUND),
        ("Typo fixes don't need a CLA, and neither do docs.", MENTIONED),
        ("Typo fixes are exempt from the CLA, and docs are too.", MENTIONED),
        ("Typo fixes don't need a CLA, but they do need a test.", MENTIONED),
        ("Typo fixes don't need a CLA, but please say what the change does.", MENTIONED),
        ("Typo fixes don't need a CLA. Tell us what the fix does.", MENTIONED),
        ("Typo fixes don't need a CLA. Ask the bot, it will know.", MENTIONED),
        # Who owns the copyright, and not what a contributor signs.
        ("The code belongs to its authors or those who have been assigned copyright.", NOT_FOUND),
        ("It stays with the author, or whoever was assigned copyright by them.", NOT_FOUND),
        ("It belongs to those to whom the author has assigned the copyright.", NOT_FOUND),
        ("You have to assign the copyright of your patch to the foundation.", FOUND),
        # The project says that it has none.
        ("We do not have a CLA.", NOT_REQUIRED),
        ("There is no need to sign a CLA.", NOT_REQUIRED),
        ("Nobody here will make you sign a contributor agreement.", NOT_REQUIRED),
        ("You can contribute without signing a CLA.", NOT_REQUIRED),
        ("This is a no-CLA project.", NOT_REQUIRED),
        ("We have decided against a CLA.", NOT_REQUIRED),
        ("We have never required a CLA and have no plans to.", NOT_REQUIRED),
        ("CLAs scare people away, which is why we don't use one.", NOT_REQUIRED),
        ("Copyright assignment is not required.", NOT_REQUIRED),
        ("Neither a CLA nor a DCO is needed.", NOT_REQUIRED),
        ("CLA or copyright assignment: neither is needed here.", NOT_REQUIRED),
        ("Contributor agreements: none.", NOT_REQUIRED),
        # It is a choice.
        ("Signing the CLA is optional.", NOT_REQUIRED),
        ("A CLA is optional for larger changes and unnecessary for small ones.", NOT_REQUIRED),
        # It is over.
        ("The CLA has been replaced by the DCO.", NOT_REQUIRED),
        ("We stopped asking for a CLA in 2021.", NOT_REQUIRED),
        ("Until 2022 we asked for a CLA.", NOT_REQUIRED),
        ("In the early days we asked for a CLA. We stopped doing that.", NOT_REQUIRED),
        ("The days of the CLA are over.", NOT_REQUIRED),
        ("We no longer close pull requests without a CLA.", NOT_REQUIRED),
        # Other projects ask for one, this one does not.
        ("Many foundations make you sign a CLA. This one does not.", NOT_REQUIRED),
        ("While some projects insist on a CLA, ours does not.", NOT_REQUIRED),
        # One thing is denied and the CLA is asked for.
        ("You don't need to open an issue, but you do need to sign the CLA.", FOUND),
        ("You must sign the CLA. Opening an issue first is optional.", FOUND),
        ("We don't like paperwork either, but our lawyers insist on a CLA.", FOUND),
        ("It is not enough to add your name to AUTHORS; we need a signed CLA.", FOUND),
        # Two negatives ask for it.
        ("Nothing gets merged until the CLA check is green.", FOUND),
        ("We cannot merge your work – not even a typo fix – without a signed CLA.", FOUND),
        ("If you don't sign the CLA, we cannot merge your change.", FOUND),
        ("Don't forget to sign the CLA.", FOUND),
        ("You cannot skip the CLA.", FOUND),
        ("The CLA is not optional.", FOUND),
        ("Our CLA takes no rights away, but we cannot merge without it.", FOUND),
        # Some changes or people are exempt, and the rest is not.
        ("Except for typo fixes, all contributions require a CLA.", FOUND),
        ("The CLA is mandatory for code, and optional for documentation.", FOUND),
        ("Trivial patches are exempt from the CLA. All others need it.", FOUND),
        ("You do not have to sign the CLA again for every pull request.", FOUND),
        ("You do not need a CLA unless your change is larger than ten lines.", FOUND),
        # "If you want to contribute" does not make it a choice.
        ("If you want to contribute, you must sign the CLA.", FOUND),
        ("This project uses a CLA.", FOUND),
        ("We switched from the DCO to a CLA in 2022.", FOUND),
        # Only some changes or people are exempt, and nothing is said about the rest.
        ("Docs-only pull requests do not need a CLA.", MENTIONED),
        ("For typo fixes, we do not need a CLA.", MENTIONED),
        ("If your change is small, you do not need a CLA.", MENTIONED),
        # A pointer, a question, a plan and the rules of others.
        ("The text of the CLA is in the legal folder.", MENTIONED),
        ("Questions about the CLA have to go to the legal team.", MENTIONED),
        ("Should we introduce a CLA?", MENTIONED),
        ("We may introduce a CLA in the future.", MENTIONED),
        ("If your employer requires a CLA, tell us.", MENTIONED),
        ("Apache and Google both require a CLA.", MENTIONED),
        ("The plugin comes from a project that asks for a CLA.", MENTIONED),
        # What happens without it, in both directions.
        ("We do not accept pull requests without a signed CLA.", FOUND),
        ("By law we are prevented from merging work whose author has not signed the CLA.", FOUND),
        ("The CLA scares some people, but we cannot do without it.", FOUND),
        ("A bot walks you through the CLA; it blocks the merge until you are done.", FOUND),
        ("We have never turned a patch away for lack of a CLA.", NOT_REQUIRED),
        ("Our lawyers are happy without a CLA.", NOT_REQUIRED),
        ("The licence covers your work, which makes a separate CLA unnecessary.", NOT_REQUIRED),
        ("We neither want nor accept copyright assignments.", NOT_REQUIRED),
        # A condition in front is no denial, and the reader is sent somewhere else.
        ("If you haven't already, complete the CLA.", FOUND),
        ("Did the author sign the CLA? If not, ask them to.", FOUND),
        ("Don't worry about the CLA, the bot will guide you.", MENTIONED),
        ("Ask your employer whether you may sign a CLA.", MENTIONED),
        # The sentence before says who or what is meant.
        ("Other projects ask for a CLA. We do not.", NOT_REQUIRED),
        ("Other tools have dropped their CLAs. We haven't.", FOUND),
        ("Fixing a typo? No CLA needed. For everything else we need your signature.", FOUND),
        # Another meaning of the three letters.
        ("The CLA (control law accelerator) has its own memory.", NOT_FOUND),
        # The name is inside an address or in the licence header of a source file.
        ("See https://example.org/2014/you-do-not-need-cla/ for more.", NOT_FOUND),
        ("Licensed to the Foundation under one or more contributor license agreements.", NOT_FOUND),
        ("Name the class Cla and not CLA_Parser.", NOT_FOUND),
    ],
)
def test_a_sentence_about_a_cla(sentence, status):
    assert cla(sentence) == status


@pytest.mark.parametrize(
    ("sentence", "status"),
    [
        (
            "Copyright must be assigned to the Free Software Foundation before your patch can be"
            " accepted.",
            FOUND,
        ),
        ("The copyright of your patch has to be assigned to the foundation.", FOUND),
        ("Copyright in your contribution needs to be transferred to us.", FOUND),
        ("Copyright of all contributions must first be assigned to the project.", FOUND),
        ("Copyright ownership must be transferred to the foundation.", FOUND),
        ("Before we can merge your patch, copyright must be assigned to the foundation.", FOUND),
        ("We cannot accept patches until copyright has been assigned to the foundation.", FOUND),
        ("We cannot merge a patch unless its copyright is assigned to the foundation.", FOUND),
        ("Patches are only accepted once the copyright has been transferred to us.", FOUND),
        ("We require that copyright be assigned to the foundation.", FOUND),
        ("We require the copyright to be assigned to the foundation.", FOUND),
        ("Copyright does not have to be assigned to us.", NOT_REQUIRED),
        ("Copyright doesn't need to be transferred to anyone.", NOT_REQUIRED),
        ("Copyright need not be assigned.", NOT_REQUIRED),
        ("Copyright no longer has to be assigned to the foundation.", NOT_REQUIRED),
        ("Copyright is not assigned to the project; you keep it.", NOT_REQUIRED),
        # Who owns it, a notice, and things that are assigned to somebody.
        ("Copyright is assigned to the respective authors.", NOT_FOUND),
        ("The copyright of each file must be assigned to its author in the header.", NOT_FOUND),
        ("The copyright was assigned to the foundation in 2012.", NOT_FOUND),
        ("The copyright of this guide is assigned to the foundation.", NOT_FOUND),
        ("Ask the person to whom the copyright has been assigned.", NOT_FOUND),
        ("Files whose copyright has been assigned to the foundation have a notice.", NOT_FOUND),
        ("Copyright notices must be assigned a year.", NOT_FOUND),
        ("Copyright headers must be added to new files.", NOT_FOUND),
        ("Copyright must be respected. Tasks will be assigned to volunteers.", NOT_FOUND),
    ],
)
def test_a_copyright_assignment_with_the_noun_in_front(sentence, status):
    assert cla(sentence) == status


def test_the_words_agreement_and_certificate_ask_for_nothing():
    assert cla("It is not a Contributor License Agreement.") == MENTIONED
    assert dco("The Developer Certificate of Origin is a short text of 2004.") == MENTIONED


def test_a_post_about_the_end_of_a_cla_is_no_requirement():
    text = "For details, please refer to the blog post Hello DCO, Goodbye CLA."
    assert cla(text) == NOT_REQUIRED
    assert dco(text) != NOT_REQUIRED


def test_a_named_project_is_this_one_when_the_owner_has_its_name():
    sentence = "Kubernetes requires a CLA."
    assert cla(sentence) == MENTIONED
    assert cla(sentence, owner="kubernetes") == FOUND


def test_the_foundation_of_a_project_speaks_for_it():
    assert cla("The Example Software Foundation requires a CLA.") == FOUND


# -------------------------------------------- one sentence about a sign-off


@pytest.mark.parametrize(
    ("sentence", "status"),
    [
        # The fourth sentence of the review of 2026-12.
        ("Signing off commits is optional.", NOT_REQUIRED),
        ("Commits must be signed off.", FOUND),
        ("Sign your work with git commit -s.", FOUND),
        ("Commit with the -s flag.", FOUND),
        ("Each commit message ends with a Signed-off-by line.", FOUND),
        ("Contributions are governed by the Developer Certificate of Origin.", FOUND),
        ("We cannot take commits that were not signed off by their author.", FOUND),
        ("If you do not sign off your commits, the check fails.", FOUND),
        ("Missing sign-offs block the merge.", FOUND),
        ("Our process requires that you sign off on your work.", FOUND),
        ("We do not need a CLA, just a DCO sign-off.", FOUND),
        ("Squashing is optional, the sign-off is not.", FOUND),
        ("AI agents must not add Signed-off-by tags. Only humans can certify the DCO.", FOUND),
        ("Is a sign-off required? Yes, on every commit.", FOUND),
        ("Sign-offs are welcome but not required.", NOT_REQUIRED),
        ("There's no need for git commit -s.", NOT_REQUIRED),
        ("If you like, you can sign off your commits.", NOT_REQUIRED),
        ("Although not strictly required, we appreciate DCO sign-offs.", NOT_REQUIRED),
        ("You can skip the sign-off.", NOT_REQUIRED),
        ("Please do not add Signed-off-by lines. We do not use them.", NOT_REQUIRED),
        ("A CLA is required. A DCO sign-off is not.", NOT_REQUIRED),
        ("We used to reject commits without a sign-off, but not any more.", NOT_REQUIRED),
        ("Is a sign-off required? Not any more.", NOT_REQUIRED),
        # How it is done and what is recommended are less than a rule.
        ("While not required, we recommend signed-off commits.", NOT_REQUIRED),
        ("We recommend a sign-off.", MENTIONED),
        ("A Signed-off-by line is not enough to meet this requirement.", MENTIONED),
        ("You can leave out the -s, a plain git commit will do.", NOT_REQUIRED),
        # "Do not add it" and "do not add it by hand"
        ("Please don't add Signed-off-by lines.", NOT_REQUIRED),
        ("Do not add the Signed-off-by line by hand, use git commit -s.", FOUND),
        # What happens without it.
        ("We only merge commits that have a sign-off.", FOUND),
        ("The bot looks for a missing sign-off before a pull request is merged.", FOUND),
        ("It is no problem if your commits have no Signed-off-by line.", NOT_REQUIRED),
        # Whose commits are meant.
        ("Your commit messages don't need a Signed-off-by trailer.", NOT_REQUIRED),
        ("Reverts made with the button on the website do not need a sign-off.", MENTIONED),
        ("Fixes for the parser belong upstream, where they want a sign-off.", MENTIONED),
        ("Merge commits do not need a sign-off.", MENTIONED),
        ("git commit -s and git commit -S are easily confused.", MENTIONED),
        ("The Linux kernel requires a Signed-off-by line.", MENTIONED),
        ("We are discussing whether to adopt the DCO.", MENTIONED),
        # Approval by a person, a GPG signature and the option of another program.
        ("A change to the schema needs sign-off from the database team.", NOT_FOUND),
        ("After QA has signed off, the branch is merged.", NOT_FOUND),
        ("Once signed off, the release is published.", NOT_FOUND),
        ("Use git commit -S to add a GPG signature.", NOT_FOUND),
        ("Use the --sourcemap or -s flag to build with source maps.", NOT_FOUND),
        ("In this guide, `dco` is short for `docker compose`.", NOT_FOUND),
    ],
)
def test_a_sentence_about_a_sign_off(sentence, status):
    assert dco(sentence) == status


# ----------------------------------------------------- documents and templates


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # A heading, and "it" or "one" below it.
        ("## Contributor License Agreement\n\nWe do not have one.", NOT_REQUIRED),
        ("## Contributor License Agreement\n\nNot required.", NOT_REQUIRED),
        ("## CLA\n\nYou must sign it before we can merge your work.", FOUND),
        ("## CLA\n\nThe text of the agreement is in the legal folder.", MENTIONED),
        # A later sentence takes an earlier one back.
        ("All contributors must sign a CLA. Update: this is no longer needed.", NOT_REQUIRED),
        ("You must sign the CLA.\n\nA changelog entry is not required.", FOUND),
        ("Sign the CLA. A changelog entry is not required.", FOUND),
        # A list with the sentence that introduces it.
        ("We do not ask for:\n\n- a CLA\n- a design document", NOT_REQUIRED),
        ("To get a change merged you need:\n\n- passing tests\n- a signed CLA", FOUND),
        ("### Not required\n\n- a CLA\n- an issue", NOT_REQUIRED),
        ("To send us a patch you do **not** need\n\n- a signed CLA\n- an issue", NOT_REQUIRED),
        ("Before you start:\n\n- If you haven't already, sign the CLA", FOUND),
        # Tables.
        ("| Rule | Needed |\n| --- | --- |\n| CLA | no |\n| Tests | yes |", NOT_REQUIRED),
        ("| Rule | Needed |\n| --- | --- |\n| CLA | yes |\n| Tests | no |", FOUND),
        ("| Change | CLA |\n| --- | --- |\n| code | needed |\n| docs | not needed |", FOUND),
        ("| Change | CLA |\n| --- | --- |\n| docs | not needed |", MENTIONED),
        # A question and its answer.
        ("Do I have to sign a CLA? No.", NOT_REQUIRED),
        ("### Do I have to sign a CLA?\n\nYes, once.", FOUND),
        ("Can I contribute without a CLA? Yes.", NOT_REQUIRED),
        ("### Why do you need a CLA?\n\nIt protects both sides.", FOUND),
        ("Is a CLA a good idea? Opinions differ.", MENTIONED),
        # The target of a link is no sentence.
        ("Read the guide first.\n\n[cla]: https://example.invalid/sign-the-cla", NOT_FOUND),
    ],
)
def test_a_document_that_talks_about_a_cla(text, status):
    assert cla(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # How it is done does not outweigh that it is not required.
        ("Sign-offs are not required.\n\nTo sign off a commit, use the -s flag.", NOT_REQUIRED),
        ("## Sign your work\n\nThe sign-off is a simple line at the end of the message.", FOUND),
        ("Each commit must\n\n- have a short subject\n- end with a Signed-off-by line", FOUND),
        ("### The DCO check blocks my pull request\n\nA commit has no sign-off.", FOUND),
        # A backslash ends a line, and the sentence with it.
        (
            "Opening a pull request counts as your agreement to the DCO. \\\n"
            "No further action is required. \\\n"
            "You can also decide to sign off your commits by adding this line:",
            NOT_REQUIRED,
        ),
    ],
)
def test_a_document_that_talks_about_a_sign_off(text, status):
    assert dco(text) == status


def test_what_the_dco_certifies_is_not_read_as_a_rule():
    text = "Sign-offs are optional.\n\nThe DCO confirms that you have the right to submit the code."
    assert dco(text) == NOT_REQUIRED


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("- [ ] I have signed the CLA", FOUND),
        ("- [ ] CLA signed", FOUND),
        ("Have you signed the CLA?", FOUND),
        ("We have no CLA, so there is nothing to sign.", NOT_REQUIRED),
    ],
)
def test_a_cla_in_a_pull_request_template(text, status):
    assert cla(text, kind=policy.KIND_PR_TEMPLATE) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("- [ ] Commits are signed off", FOUND),
        ("- [ ] Commits are signed off (optional)", NOT_REQUIRED),
        ("- [ ] Signed-off-by line is present (git commit -s), recommended but not required", "n"),
        ("By making a contribution to this project, I certify that:", FOUND),
    ],
)
def test_a_sign_off_in_a_pull_request_template(text, status):
    expected = NOT_REQUIRED if status == "n" else status
    assert dco(text, kind=policy.KIND_PR_TEMPLATE) == expected


def test_a_quote_keeps_the_characters_of_the_file():
    text = "We don\u2019t ask for a CLA.\n"
    gate = cla_gate(repo_with(text), {})
    assert (gate.status, gate.evidence[0].quote) == (NOT_REQUIRED, text.strip())


def test_a_question_is_quoted_with_its_answer():
    gate = cla_gate(repo_with("## CLA\n\nDo I have to sign a CLA?\nNo, never.\n"), {})
    (evidence,) = gate.evidence
    assert evidence.quote == "Do I have to sign a CLA? No, never."
    assert evidence.where == "CONTRIBUTING.md line 3"


# ------------------------------------------ when a line is not enough to go by


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # "Run", "ask", "share" and "add" are about something else than the CLA.
        ("The CLA and the GLA have the same bus, so run the replay tests for both.", MENTIONED),
        ("We have talked about a CLA more than once.", MENTIONED),
        ("The history of our CLA is in the wiki.", MENTIONED),
        ("The CLA came up again. Nobody ever signed it.", MENTIONED),
        # The rule of others, also without the word "project".
        ("Most crates get by without a CLA.", MENTIONED),
        ("Most crates get by without a CLA. This one does not.", FOUND),
        # It covers some changes only.
        ("Typo fixes can go in without a CLA.", MENTIONED),
        ("Generated files are merged without a CLA.", MENTIONED),
        # Stated outright, in forms that have no "must".
        ("A signed CLA is a precondition for a merge.", FOUND),
        ("Our CLA bot comments on your first pull request.", FOUND),
        ("Every pull request is checked by the CLA bot.", FOUND),
        ("Step 2. Sign the CLA.", FOUND),
        ("Only patches from people who have signed the CLA are accepted.", FOUND),
        ("By sending a patch you agree to the Grant and Contributor License Agreement.", FOUND),
        ("Patches go in once you have assigned your copyright to the foundation.", FOUND),
        # A denial further away from the name.
        ("Assigning your copyright to us used to be mandatory.", NOT_REQUIRED),
        ("The CLA bot that some of you may remember has been retired.", NOT_REQUIRED),
        ("The CLA, a relic of our first year, is no longer needed.", NOT_REQUIRED),
        ("We don't need a CLA from you, only a note if you copied code.", NOT_REQUIRED),
        ("There was a CLA here for a while. That rule is void.", NOT_REQUIRED),
    ],
)
def test_a_cla_is_found_only_when_the_words_are_about_it(text, status):
    assert cla(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("You can read the Developer Certificate of Origin on its own site.", MENTIONED),
        ("You can add the Signed-off-by line with git commit -s.", FOUND),
        ("We hope to add a DCO check next year.", MENTIONED),
        ("People ask whether the sign-off is optional.", MENTIONED),
        ("`git commit -s` writes a Signed-off-by line, `git commit -S` uses your key.", MENTIONED),
        ("In those years every commit had to carry a sign-off.", MENTIONED),
        ("## Sign-off\n\nWe have no such requirement.", NOT_REQUIRED),
        ("## Sign off\n\nAdd the line with git commit -s.", FOUND),
        ("Keep your sign-off if your tools write one, we just don't require it.", NOT_REQUIRED),
        ("Sign-off of commits is not require.", NOT_REQUIRED),
        ("The -s, which adds a Signed-off-by line, is not necessary.", NOT_REQUIRED),
        ("Large or small, a patch goes in with a sign-off or not at all.", FOUND),
        ("Rebase your branch, sign off what is left and push.", FOUND),
        ("The bot looks for a sign-off and refuses a patch in which it is missing.", FOUND),
    ],
)
def test_a_sign_off_is_found_only_when_the_words_are_about_it(text, status):
    assert dco(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # Asked about every single time, "no" does not deny the agreement.
        ("Do I have to sign the CLA for every pull request?\n\nNo, once is enough.", FOUND),
        ("### Do I need to sign the CLA each time?\n\nNo. You only sign it once.", FOUND),
        ("Do I need to sign a CLA? No, unless your change is longer than 20 lines.", FOUND),
        ("Do I need to sign a CLA? No, only if you contribute for a company.", FOUND),
        ("Do I need to sign a CLA? Only for code changes.", FOUND),
        ("Do I need to sign a CLA? Only if you want to.", NOT_REQUIRED),
        # Asked about some changes, it is an exemption.
        ("Do I need to sign the CLA for a typo fix? No.", MENTIONED),
        ("Is a CLA needed for documentation changes? No, just open the pull request.", MENTIONED),
        ("Do I need to sign the CLA? Not for small fixes.", MENTIONED),
        ("Do I need to sign the CLA before opening a pull request? No.", MENTIONED),
        # Asked about the agreement itself, it is a denial.
        ("Do I need to sign a CLA? No.", NOT_REQUIRED),
        ("Is a CLA required? Not any more.", NOT_REQUIRED),
        ("Must I sign a CLA before you look at my patch? No, we have no CLA.", NOT_REQUIRED),
    ],
)
def test_a_question_about_a_cla_and_its_answer(text, status):
    assert cla(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Do I have to sign off every commit? No, only the first one.", FOUND),
        ("Do I have to sign off every commit? No, we do not use the DCO.", NOT_REQUIRED),
        ("Do you have to sign off merge commits? No, only your own commits.", FOUND),
        ("Do Renovate commits need a sign-off? No.", MENTIONED),
        ("Do my commits need a sign-off? No.", NOT_REQUIRED),
    ],
)
def test_a_question_about_a_sign_off_and_its_answer(text, status):
    assert dco(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # A name in front of "commits" makes them a part of all commits.
        ("Renovate commits don't need a sign-off.", MENTIONED),
        ("Vendored patches do not need a sign-off.", MENTIONED),
        ("Your commits do not need a sign-off.", NOT_REQUIRED),
        ("External pull requests do not need a sign-off.", NOT_REQUIRED),
        # "For them" after "check" is about the sign-offs and not about some changes.
        ("Sign-offs are welcome but we do not check for them.", NOT_REQUIRED),
        ("You can add sign-offs, but we will not ask for them.", NOT_REQUIRED),
        ("Signed-off-by lines are neither required nor checked.", NOT_REQUIRED),
        # A check that fails is a sign-off that is missing.
        ("We will not accept a PR if the DCO check isn't green.", FOUND),
        ("A pull request cannot be merged while the DCO check is failing.", FOUND),
        ("The DCO check may fail, but we will merge your pull request anyway.", NOT_REQUIRED),
        ("There is no CLA, but we do want your commits signed off.", FOUND),
        ("Every commit is signed off, no matter how small it is.", FOUND),
    ],
)
def test_who_and_what_a_sentence_about_a_sign_off_covers(text, status):
    assert dco(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Eclipse projects need a CLA for large contributions.", MENTIONED),
        ("Octo projects need a CLA for large contributions.", FOUND),
        ("No exceptions: every contributor signs the CLA.", FOUND),
        ("You won't find a CLA here.", NOT_REQUIRED),
        ("A CLA is neither needed nor wanted here.", NOT_REQUIRED),
    ],
)
def test_who_and_what_a_sentence_about_a_cla_covers(text, status):
    assert cla(text) == status


@pytest.mark.parametrize(
    ("text", "status"),
    [
        # What stands in brackets is about the changes that the box is for.
        ("- [ ] Documentation only (no CLA needed)", MENTIONED),
        ("- [ ] My change is under the MIT license (there is no CLA to sign)", NOT_REQUIRED),
        ("- [ ] I have signed the CLA (not needed for typo fixes)", FOUND),
    ],
)
def test_a_tick_box_with_a_note_in_brackets(text, status):
    assert cla(text, kind=policy.KIND_PR_TEMPLATE) == status


def test_a_tick_box_for_an_optional_sign_off():
    text = "- [ ] My commits are signed off (optional)"
    assert dco(text, kind=policy.KIND_PR_TEMPLATE) == NOT_REQUIRED


def quotes(gate) -> list[str]:
    return [evidence.quote for evidence in gate.evidence]


def test_a_line_that_says_the_opposite_is_shown_second():
    data = repo_with("We do not require a CLA.\n")
    text = "- [ ] I have signed the CLA\n- [ ] The CLA covers my employer\n"
    address = "https://example.invalid/template"
    data.files.append(SourceFile("template.md", policy.KIND_PR_TEMPLATE, text, address))
    gate = cla_gate(data, {})
    assert gate.status == FOUND
    assert quotes(gate) == [
        "I have signed the CLA",
        "We do not require a CLA.",
        "The CLA covers my employer",
    ]


def test_every_line_that_was_matched_is_in_the_result():
    text = "\n\n".join(f"Contribution number {n} requires a signed CLA." for n in range(9))
    assert len(quotes(cla_gate(repo_with(text), {}))) == 9


def test_lines_that_explain_how_to_sign_off_follow_the_line_that_decides():
    text = "To sign off a commit, use the -s flag.\n\nSign-offs are not required.\n"
    gate = signoff_gate(repo_with(text), {})
    assert gate.status == NOT_REQUIRED
    assert quotes(gate) == [
        "Sign-offs are not required.",
        "To sign off a commit, use the -s flag.",
    ]


def test_a_table_row_is_quoted_once():
    text = "| Rule | Code | Docs |\n| --- | --- | --- |\n| CLA | required | required |\n"
    gate = cla_gate(repo_with(text), {})
    assert gate.status == FOUND
    assert len({evidence.quote for evidence in gate.evidence}) == len(gate.evidence)


@pytest.mark.parametrize(
    "unit",
    [
        "CLA or ",
        "we do not need ",
        "the CLA is not ",
        "a CLA, a DCO, ",
        "git commit -a ",
        # Tables of reStructuredText are drawn with long rows of dashes.
        "+------------------------",
        "a-",
    ],
)
def test_a_long_run_of_the_same_words_is_read_quickly(unit):
    text = unit * (4000 // len(unit)) + "CLA"
    start = time.process_time()
    cla(text)
    dco(text)
    assert time.process_time() - start < 5
