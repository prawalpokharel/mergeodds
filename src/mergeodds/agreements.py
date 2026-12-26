"""How a document's sentences about a CLA or a DCO sign-off read.

A sentence that names a CLA does not always ask for one. "We dropped the CLA in
2024", "projects such as X require a CLA, but we do not" and "a CLA is not needed
for typo fixes, but code changes require one" all name it. Each sentence is read
clause by clause and gets one of four readings:

* ``REQUIRED``: the project asks for it ("must", "please sign", "we cannot merge
  without").
* ``IN_USE``: the project uses it, and no word such as "must" says so.
* ``DENIED``: the project says that it does not ask for it, that it is optional
  or that it stopped asking.
* ``NAMED``: it is only named. This is a pointer, a question, the rule of another
  project, or an exemption for some changes with no rule beside it.

The last clause that states or denies the requirement decides.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import cache

from .policy import KIND_PR_TEMPLATE, Sentence, split_sentences

REQUIRED = "required"
IN_USE = "in_use"
DENIED = "denied"
NAMED = "named"
# A clause that says who or what does not need it. It changes nothing on its own.
_EXEMPT = "exempt"

# ------------------------------------------------------------------- terms

_SIGN_OFF = r"\bsign(?:s|ed|ing)?[- ]?offs?\b"
# "git commit -s", "git commit -a -s", "git commit -sm". With a capital S it is a
# GPG signature and no sign-off.
_GIT_COMMIT_S = (
    r"\bgit\s+commit\s+(?:(?:--?[\w-]+(?:=\S+)?|\"[^\"]{0,80}\"|'[^']{0,80}')\s+){0,6}?"
    r"(?:(?-i:-[a-z]*s[a-z]*)|--signoff)(?![\w-])"
)
_DCO_FULL_NAME = (
    r"\bSigned-off-by\b|\bDeveloper(?:['’]?s)?\s+Certificates?\s+of\s+Origin\b"
    rf"|{_GIT_COMMIT_S}|(?<![\w-])--signoff\b"
    r"|\bcommit(?:s|ting)?\s+(?:[\w'’]+\s+){0,4}?(?-i:-s)(?![\w-])"
    r"|\bBy\s+making\s+a\s+contribution\s+to\s+this\s+project,?\s+I\s+certify\b"
)
# The abbreviations are written in capitals. In small letters they count in "the dco
# check" and in "sign the cla".
_DCO_SHORT = r"|(?-i:\bDCO\b)|\bdco[- ](?:check|bot|app|sign\w*|policy)\b"
_DCO_NAME = rf"(?:{_DCO_FULL_NAME}{_DCO_SHORT})"
_DCO_TERM = rf"(?:{_DCO_NAME}|{_SIGN_OFF})"
_AFTER_SIGN = r"(?:(?<=\bsign )|(?<=\bsigned )|(?<=\bsigning ))"
_CLA_FULL_NAME = (
    r"\b(?:Contribut(?:or|ion)(?:s|['’]s|s['’])?|Fiduciary)\s+Licen[cs](?:e|ing)\s+Agreements?\b"
    r"|\bContribut(?:or|ion)(?:s|['’]s|s['’])?\s+Agreements?\b"
    rf"|{_AFTER_SIGN}(?:an?|any|our|such)\s+(?:(?!NDA|non|confid)\w+\s+)?agreements?\b"
    r"|\bcopyright\s+(?:assignments?|transfers?)\b"
    r"|\b(?:assign|transfer)(?:s|red|ed|ring|ing)?\s+(?:(?:your|the|its|their|us|any|all|over)\s+){0,2}"
    r"copyrights?\b"
    r"|\bagreements?\s+to\s+sign\b"
)
_CLA_SHORT = (
    r"|(?-i:\b[IC]?CLAs?\b)"
    rf"|{_AFTER_SIGN}(?:the|an?|our|your)\s+(?-i:cla)\b"
    r"|\bcla[- ](?:assistant|bot|check)\b"
)
_CLA_TERM = rf"(?:{_CLA_FULL_NAME}{_CLA_SHORT})"
_ANY_TERM = rf"(?:{_CLA_TERM}|{_DCO_TERM})"
_ANY_NAME = re.compile(_ANY_TERM, re.IGNORECASE)

# "A maintainer has to sign off on the design" is about approval and not about the DCO.
_APPROVER = (
    r"(?:maintainers?|reviewers?|leads?|managers?|owners?|approvers?|committees?|council|counsel"
    r"|legal|security|QA|design(?:ers?)?|architects?|board|editors?|mentors?|stakeholders?"
    r"|product|release|teams?|supervisors?|directors?)"
)
_COMMITS = r"(?:(?:your|the|each|every|all|any|a|their|its|new|individual|git)\s+){0,2}commits?\b"
_AUTHOR = (
    r"(?:(?:the|its|their|your|an?)\s+)?(?:own\s+)?(?:authors?|contributors?|submitters?|you)\b"
)
_APPROVAL = re.compile(
    rf"\b{_APPROVER}\s+(?:(?!ask|requir|need|want|check|enforc)[\w'’]+\s+){{0,4}}?{_SIGN_OFF}"
    rf"(?!\s+(?:on\s+)?{_COMMITS})"
    rf"|{_SIGN_OFF}\s+(?:on|by|from|of|for)\s+(?!{_COMMITS})(?!{_AUTHOR})(?!the\s+DCO\b)"
    r"(?!contribut)(?!your\s+(?:own\s+)?(?:work|code|changes?|contribut|patch|pull))"
    r"|\b(?:wait\w*\s+for|await\w*|get(?:ting)?|obtain\w*|receiv\w+|seek\w*|gain\w*|giv\w+|final"
    rf"|formal|written|explicit)\s+(?:(?:an?|the|your|their|final|formal|explicit)\s+)*{_SIGN_OFF}"
    r"|\bsign[- ]?off\s+(?:process|meeting|sheet|stage|phase|criteria)\b",
    re.IGNORECASE,
)
# "Once signed off, the release is published": nothing here is a commit.
_SIGNED_OFF = re.compile(r"\bsigned[- ]?off\b", re.IGNORECASE)
_WORK = re.compile(
    r"\b(?:commits?|committed|patch(?:es)?|contributions?|changes?|pull\s+requests?|PRs?|code"
    r"|work|lines?|trailers?)\b",
    re.IGNORECASE,
)

_URL = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
# The header of source files of the Apache Software Foundation says under which
# terms the file is licensed. It asks nothing of a contributor.
_LICENSE_HEADER = re.compile(
    r"(?:\b(?:under\s+)?one\s+)?\bor\s+more\s+contributor\s+license\s+agreements\b", re.IGNORECASE
)
# "Those who have been assigned copyright", "the one to whom the author transferred the
# copyright": who owns it, and not what a contributor signs.
_OWNERS = re.compile(
    r"\b(?:been|being|be|is|are|was|were|gets?|got)\s+(?:\w+ly\s+)?(?:assigned|transferred)\s+(?:the\s+)?"
    r"copyrights?\b"
    r"|\bwhom\s+(?:[\w'’]+\s+){1,5}?(?:assigned|transferred)\s+(?:(?:the|their|its)\s+)?copyrights?\b"
    # "The person to whom the copyright has been assigned", "files whose copyright is ..."
    r"|\b(?:whom|whose)\s+(?:(?:the|its|their)\s+)?copyrights?\b[^.;,]{0,60}?\b(?:assigned|transferred)\b",
    re.IGNORECASE,
)
# "a Contributor License Agreement (CLA)" is one name.
_GLOSS = re.compile(
    rf"({_ANY_TERM})\s*\(\s*(?:(?:the|an?|or|aka|i\.e\.,?)\s+)?{_ANY_TERM}\s*\)", re.IGNORECASE
)

# ----------------------------------------------------------------- clauses

# In "the grant and Contributor License Agreement" no contributor is the subject.
_PRONOUN = (
    r"(?:we|ours|you|they|it|this|that|there|nobody|no\s+one|everyone|everybody"
    r"|contributors?(?!['’]|\s+(?:licen[cs]\w+|agreements?|covenant)\b)"
    r"|the\s+project|our|individuals|everything|anything)\b"
)
# "..., but we do not". What was said of one side does not hold for the other.
_CONTRAST = re.compile(
    r"\s*;\s*|,?\s+(?=(?:but|while|whereas|although|though)\s)"
    r"|,?\s+(?=(?:however,?|yet|so)\s+(?:the|an?|no|please|that|all|every\w*|if|when|here)\b)"
    rf"|,?\s+(?=(?:however,?|yet|so|and)\s+{_PRONOUN})",
    re.IGNORECASE,
)
_PARTS = re.compile(r"\s*[()]\s*|\s+[–—]\s*|\s+--?\s+|(?<=\w)—(?=\w)")
_JOINT = re.compile(r",\s+(?:(?:and|or|nor)\s+)?|\s+(?:and|or|nor)\s+", re.IGNORECASE)
_AUXILIARY = (
    r"(?:is|are|was|were|has|have|had|do|does|did|must|should|shall|will|would|can|cannot|could"
    r"|may|might|needs?|requires?|asks?|insists?|wants?|demands?|\w+n['’]t)\b"
)
_STARTS_WITH_PRONOUN = re.compile(_PRONOUN, re.IGNORECASE)
_STARTS_WITH_SUBJECT = re.compile(
    rf"(?!to\b)(?:(?!{_AUXILIARY})[\w'’/.-]+\s+){{1,6}}?{_AUXILIARY}", re.IGNORECASE
)
_HAS_VERB = re.compile(
    rf"\b(?:{_AUXILIARY}|uses?\b|accepts?\b|merges?\b|enforces?\b|expects?\b|keeps?\b"
    r"|(?:end|stopp|start|mov|switch|dropp|chang|ask|us|adopt)ed\b|took\b|got\b|went\b|came\b)"
    r"|^\W*(?:please\s+)?(?:sign|add|make|see|read|run|use|open|fork|write|follow|submit|send"
    r"|include|ensure|check|keep)\b",
    re.IGNORECASE,
)
# "For typo fixes, we need no CLA": the phrase in front limits the clause behind it.
_LEADS_IN = re.compile(
    r"^\W*(?:(?:and|but|so|also|while|although|though)\s+)?(?:for|if|when|unless|until|before"
    r"|after|once|since|as|in|at|on|with|up\s+to|prior\s+to|formerly|previously|historically"
    r"|originally|initially|back|years|optionally)\b",
    re.IGNORECASE,
)


def _clauses(text: str) -> list[list[str]]:
    """The clauses of a sentence, in groups. A new group is a new statement.

    "If you do not sign the CLA, we cannot merge" is one group of two clauses.
    "We need no CLA, but we ask for a sign-off" is two groups.
    """
    groups: list[list[str]] = []
    for side in _CONTRAST.split(text):
        group: list[str] = []
        for part in _PARTS.split(side):
            start = 0
            for joint in _JOINT.finditer(part):
                if joint.start() < start:
                    continue
                comma = joint[0].startswith(",")
                left, behind = part[start : joint.start()], joint.end()
                if (comma and _STARTS_WITH_PRONOUN.match(part, behind)) or (
                    _STARTS_WITH_SUBJECT.match(part, behind) and _HAS_VERB.search(left)
                ):
                    group.append(left)
                    if joint[0].strip() != ",":
                        # "..., and a changelog is optional"
                        groups.append(group)
                        group = []
                    start = behind
            group.append(part[start:])
        groups.append(group)
    return [kept for group in groups if (kept := [c.strip() for c in group if c.strip()])]


# ----------------------------------------------------------------- denials


def _words(limit: int) -> str:
    """Up to ``limit`` words of the same clause.

    "Nothing other than a sign-off" does not deny the sign-off, and "do not worry if
    the bot asks you to sign" denies nothing.
    """
    stop = (
        r"(?!(?:other|except|besides|beyond|apart|until|unless|without|before|only|if|when|that"
        r"|which|who|because)\b)"
    )
    return rf"(?:{stop}[\w'’/-]+\s+){{0,{limit}}}?"


_NO = (
    r"(?:\bnot|\bno|\bnever|n['’]t|\bwithout|\bnobody|\bno[- ]one|\bnone(?:\s+of\s+\w+)?|\bneither"
    r"|\bnor)"
)
_DEMAND = (
    r"(?:requir\w+|need\w*|necessary|mandatory|ask(?:s|ed|ing)?|hav(?:e|ing)(?=\s+to\b)"
    r"|ha[sd](?=\s+to\b)|expect(?:s|ed|ing)?|oblig\w+|forc\w+|demand\w*|insist\w*|request\w*"
    r"|impos\w+|mak(?:e|es|ing)\s+(?:you|anyone|contributors|people)|bother\w*)"
)
_PROJECT = (
    r"\b(?:we|us|project|repo|repository|team|community|organi[sz]ation|maintainers?|there|here"
    r"|who\s+\w+)\b"
)
_DROPPED = (
    r"(?:dropped|removed|retired|abandoned|discontinued|scrapped|ditched|abolished|eliminated"
    r"|waived|lifted|replaced|superseded|phased\s+out|gone|history|behind\s+us|void|obsolete|moot"
    r"|over(?!\s+\d)|a\s+thing\s+of\s+the\s+past)"
)
_NEEDED = (
    r"(?:required?|needed|necessary|mandatory|compulsory|obligatory|enforced|used|checked|expected"
    r"|asked|demanded|requested)"
)
_UNNEEDED = (
    rf"(?:(?:not|never|no\s+longer|neither)\s+(?:\w+\s+){{0,2}}?(?:{_NEEDED}|a\s+requirement"
    r"|an?\s+(?:obligation|must|condition)|part\s+of|something|our\s+(?:thing|way|style))"
    r"|optional|voluntary|unnecessary|unneeded|superfluous|unused|nice\s+to\s+have|advisory"
    r"|informational|a\s+bonus|up\s+to\s+you|only\s+(?:recommended|encouraged|a\s+recommendation))\b"
)
_SKIP = r"(?:skip|omit|ignore|forget(?:\s+about)?|disregard|do\s+without|leave\s+(?:out|off))"
_SKIPPED = r"(?:skipped|omitted|ignored|disregarded|left\s+(?:out|off))"


def _denials(term: str, *, pronoun: bool = False) -> re.Pattern[str]:
    """Clauses in which the project does not ask for what ``term`` names."""
    if pronoun:
        # "It" and "that" need a verb, and "you do not have to do this by hand" is
        # about something else.
        bare, listed = r"(?!)", ""
        after = r"(?:(?:you|anyone|people|contributors|to|for|sign|have|use|such|any|of)\s+){0,6}?"
    else:
        bare = r"[\s:,(–—-]{1,4}"
        # "a CLA or a DCO sign-off": the term may be a later item of a list.
        article = r"(?:(?:an?|the|any|our|your|signed|to|for|sign)\s+){0,3}"
        listed = (
            rf"(?:(?:{_ANY_TERM}\s*,\s*{article}){{0,2}}{_ANY_TERM}\s*,?\s*(?:or|and|nor|/)\s*"
            rf"{article}|{_ANY_TERM}\s*,\s*{article}(?={term}\s*,?\s*(?:or|and|nor)\b))?"
        )
        after = _words(8)
    few = rf"{_words(4)}{listed}{term}"
    gap = r"\s+(?:[\w'’-]+\s+)"
    forms = [
        # "we do not ask you to sign a CLA", "nobody has to sign a CLA", "no need for a CLA"
        rf"{_NO},?\s+{_words(4)}{_DEMAND}[:,]?\s+{after}{listed}{term}",
        rf"\bneed(?:n['’]t|\s+not)\s+{few}",
        # "we don't have a CLA", "this project does not use the DCO"
        rf"(?:{_PROJECT}|\b(?:and|but|so))\s+(?:\w+\s+)?"
        r"(?:(?:do|does|did)\s*(?:not|n['’]t)|never|no\s+longer"
        r"|(?:have|has|had)\s+never|won['’]t|will\s+(?:not|never))"
        r"\s+(?:\w+\s+)?(?:have(?!\s+to\b)|had|use|used|do|want|wanted|like|enforced?|check|run|operate"
        r"|collect(?:ed)?|believe\s+in|work\s+with|care\s+about|find|adopt(?:ed)?|introduced?"
        r"|impos(?:e|ed)|set\s+up|establish(?:ed)?|bring\s+in|see\s+the\s+point\s+of),?\s+"
        rf"(?:for\s+)?{few}",
        # "we neither want nor accept copyright assignments", "do not worry about a CLA".
        # "Do not worry about the CLA, the bot will guide you" says that there is one.
        rf"\bneither\s+(?:\w+\s+){{1,3}}?nor\s+\w+\s+(?:for\s+)?{few}",
        r"(?:\bnot|n['’]t|\bnever)\s+(?:worry|bother|fuss|care)\s+(?:about|with|over)\s+"
        rf"(?!(?:(?:signing|doing|getting)\s+)?(?:the|our|your|it|this|that)\b){few}",
        # "better off without a CLA", "removes the need for a CLA"
        rf"\b(?:better\s+off|fine|happy|happier|well|easier|get(?:ting)?\s+by|got\s+by|get(?:ting)?"
        rf"\s+along|go(?:ing)?)\s+(?:(?:just|quite|very)\s+)?(?:\w+\s+)?without\s+{few}",
        r"\b(?:remov\w+|eliminat\w+|obviat\w+)\s+(?:the|any)\s+need\s+(?:for|of|to\s+have)\s+"
        rf"{few}",
        r"\b(?:(?:do|does|did)n['’]t\s+(?:you|we|they)|(?:do|does|did)\s+(?:you|we|they)\s+not)\s+"
        rf"(?:have|use|require|need|want|ask(?:\s+for)?)\s+{few}",
        # "you will not sign a CLA here"
        r"\b(?:you|contributors?|and)\s+(?:(?:do|will)\s*(?:not|n['’]t)|won['’]t|never)\s+"
        rf"(?:sign|see|find|meet|encounter)\s+{few}",
        r"\b(?:do|does|did|will)\s*(?:not|n['’]t)\s+(?:involve|entail|include|come\s+with)\s+"
        rf"{few}",
        # "we chose the DCO over a CLA"
        rf"\b(?:choos\w+|chose|prefer\w*|pick\w*|favou?r\w*)\s+(?:[\w'’-]+\s+){{1,6}}?over\s+{few}",
        # "we avoid CLAs"
        rf"{_PROJECT}\s+(?:\w+\s+)?(?:avoid|reject|refuse|oppose|dislike)s?\s+{few}",
        # "we decided against a CLA", "we chose not to have one", "no plans to add a CLA"
        rf"\b(?:decid\w+|opt(?:ed|s)?|vot(?:ed|es?)|chose|ruled)\s+against\s+{few}",
        r"\bnot\s+to\s+(?:have|use|require|ask(?:\s+for)?|introduce|adopt|add|demand|impose)\s+"
        rf"{few}",
        r"\b(?:no\s+(?:plans?|intentions?|wish|desire|interest)|not\s+(?:plan\w*|intend\w*|going"
        rf"|interested))\s+(?:to|on|of|in|for)\s+{few}",
        # "we dropped the CLA", "we have stopped asking for a CLA", "moved away from the CLA"
        r"\b(?:drop(?:ped|s)?|remov(?:ed|es?)|retired?|abandon(?:ed)?|discontinued?|scrap(?:ped)?"
        r"|ditch(?:ed)?|abolish(?:ed)?|eliminated?|waived?|lifted|replac(?:ed|es?|ing)"
        r"|phased\s+out|g[eo]t(?:ten)?\s+rid\s+of|d(?:o|oes|id|one)\s+away\s+with"
        r"|(?<!\bnot )(?<!cannot )(?<!n['’]t )d(?:o|oes|id|oing)\s+without"
        r"|stopped(?:\s+\w+ing)?(?:\s+for)?"
        r"|(?:moved|switched|migrated|shifted|changed|gone)\s+(?:away\s+)?from"
        r"|goodbye(?:,|\s+to)?|free\s+(?:of|from)|(?:gave|given)\s+up(?:\s+on)?)\s+"
        rf"(?:(?!with\b|by\b|to\b|for\b|in\b)[\w'’-]+\s+){{0,3}}?{term}",
        # "this project is exempt from the CLA", "you can skip the sign-off"
        rf"\b(?:exempt(?:ed)?|excused|excluded)\s+from\s+{few}",
        rf"\b(?:can|may|could|to|safely|we|ours|project)\s+(?:(?!not\b)\w+\s+)?{_SKIP}\s+{few}",
        rf"\bleave\s+{_words(2)}{term}\s+(?:out|off|away)\b",
        # "the CLA was dropped", "the CLA bot that some will remember has been removed"
        rf"{term}(?:{gap}{{0,3}}?|\s+(?:\w+\s+)?(?:that|which|who)\s+[^.;,]{{3,60}}?\s)"
        r"(?:(?:has|have|had)\s+been|was|were|is|are|got)\s+"
        rf"(?:(?!not\b|never\b|n['’]t)\w+\s+)?(?:{_DROPPED}|{_SKIPPED})\b",
        rf"{term}{gap}{{0,3}}?(?:can|may|could)\s+(?:(?!not\b)\w+\s+)?be\s+{_SKIPPED}\b",
        # "a CLA is not required", "sign-offs are optional", "CLA: not needed"
        rf"{term}(?:(?:{gap}{{0,4}}?|(?:\s+\w+){{0,2}},\s+(?:[^,.;:()]{{3,60}},\s+)?)(?:is|are|was|were|be|being)\s+|{bare})"
        rf"(?:(?!not\b|never\b|no\b)\w+\s+){{0,2}}?{_UNNEEDED}",
        rf"{term}{gap}{{0,4}}?(?:is|are|was|were)n['’]t\s+(?:\w+\s+){{0,2}}?"
        rf"(?:{_NEEDED}|part\s+of|something)\b",
        # "the CLA will not be asked for", "a CLA has never been required"
        rf"{term}{gap}{{0,6}}?(?:(?:do|does|did|will|would)\s*(?:not|never|n['’]t)|won['’]t"
        r"|need\s+not|needn['’]t)\s+(?:(?:need|have)\s+to\s+)?(?:be\s+)?"
        rf"(?:(?:\w+\s+)?{_NEEDED}|signed|exist|apply|matter)\b",
        rf"{term}{gap}{{0,3}}?(?:has|have|had)\s*(?:never|not|n['’]t)\s+(?:\w+\s+)?been\s+"
        rf"(?:\w+\s+)?{_NEEDED}\b",
        # "makes a separate CLA unnecessary", "the CLA went away"
        rf"{term}\s+(?:\w+\s+)?(?:unnecessary|redundant|superfluous|needless|pointless|obsolete)\b",
        rf"{term}\s+(?:\w+\s+){{0,2}}?(?:went\s+away|disappeared|ended|expired|fell\s+away"
        r"|no\s+longer\s+(?:exists?|applies|apply))\b",
        # "the DCO is not.", "the CLA used to be mandatory", "we used to have a CLA"
        rf"{term}\s+(?:is|are|does|do)\s*(?:not|n['’]t)\W*$",
        rf"{term}{gap}{{0,6}}?(?<!\bis )(?<!\bare )used\s+to\s+(?:be|apply|exist|have\s+to)\b",
        # "we took the CLA out"
        r"\b(?:took|taken|threw|thrown|ripped|struck|crossed|turned|switched)\s+"
        rf"(?:(?:the|our|that|this)\s+)?{term}\s+(?:\w+\s+)?(?:out|away|off|down)\b",
        r"(?<!\bis )(?<!\bare )(?<!\bbe )\bused\s+to\s+(?:require|ask|have|need|use|enforce"
        rf"|want|demand|insist|collect|be|make)\s+{after}{listed}{term}",
        # "a CLA or a sign-off: neither is needed"
        rf"{term}[^.;]{{0,60}}?\b(?:neither|none)\s+(?:of\s+(?:them|these|those|the\s+two)\s+)?"
        rf"(?:is|are)\s+(?:\w+\s+)?{_NEEDED}\b",
        # "a CLA is something that we decided not to have"
        rf"{term}[^.;,]{{0,60}}?\b(?:decided|chose|opted)\s+(?:not\s+to|against)\b",
        rf"{term}[^.;]{{0,60}}?\b(?:find|have|has|use|need|want|is|are)\s+none\b",
        # "CLA: none"
        rf"{term}\s*[:?=]+\s*(?:no|none|nope|never|n/a)\b(?!\s+(?:merge|review))",
    ]
    if not pronoun:
        forms += [
            # "no CLA", "without signing a CLA", "a DCO sign-off, not a CLA". "The DCO is
            # not a CLA" only says what the DCO is, and "you have not signed the CLA yet"
            # says that it is still to be signed.
            r"\b(?:no|nor|neither|never|without|zero)\s+(?:(?:an?|the|our|any|such|of|for|to|even"
            r"|longer|signed|separate|formal|kind|form|sort|additional|extra|other|further"
            rf"|signing|having|adding|using)\s+){{0,4}}{listed}{term}",
            r"(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )(?<!\bbe )\bnot\s+"
            rf"(?:(?:an?|the|our|any|even|of|for|with)\s+){{0,3}}{listed}{term}",
            rf"\bthere\s+(?:is|are|was|were)(?:n['’]t|\s+not)\s+(?:\w+\s+){{0,3}}?{term}",
            rf"\bnothing\s+like\s+{few}",
            # "Please do not add Signed-off-by lines." With more behind it, such as "by
            # hand" or "for others", it only says how the line is to be used.
            r"^\W*(?:please,?\s+)?(?:do\s+not|don['’]t|never)\s+(?:(?:add|include|use|put|append"
            rf"|insert|write|attach|send|submit|sign)\s+{_words(4)}{listed})?{term}"
            r"(?:\s+(?:lines?|trailers?|tags?|footers?|to|in|on|your|the|any|commits?|messages?"
            r"|patch(?:es)?))*\W*$",
            # "instead of a CLA", "rather than asking for a CLA"
            r"\b(?:instead\s+of|rather\s+than|in\s+place\s+of|as\s+opposed\s+to|in\s+lieu\s+of)\s+"
            rf"(?:(?!we\b|you\b|this\b)[\w'’-]+\s+){{0,6}}?{term}",
            rf"{term}(?:-|\s+)(?:free|less)\b|\bno-{term}",
        ]
    return re.compile("|".join(forms), re.IGNORECASE)


# Words that point back to the agreement named before: "it", "one", "the form".
# "This project", "one commit" and "we ask that you add tests" do not, so that all but
# "it" and "them" count only in front of a verb or at the end of what is said.
_ENDS = r"\s*(?:$|[^\w\s'’]|['’](?!s\s+\w+\s+(?:is|are|has)\b))"
_VERB_FOLLOWS = (
    r"\s+(?:is|are|was|were|has|have|had|must|will|would|can|could|should|shall|may|do|does|did"
    r"|went|ended|changed|applies|apply|happens|too|either|again|any\s*more|any\s+longer"
    r"|any\s+more|no\s+longer|also|still|never|not)\b"
)
_ALONE = (
    rf"(?={_ENDS}|{_VERB_FOLLOWS}|\s+(?:before|after|first|once|only|when|if|at|in|on|to|for|by|as"
    r"|now|yet|here|there|with|from|and|or|but|because|since|so|until|unless|via|through|using"
    r"|while|during|every\s+time|each\s+time|per|electronically|online|automatically|twice"
    r"|yourself|later|anyway|regardless|either)\b)"
)
_THIS = (
    rf"(?:\b(?:it|them)\b|\b(?:this|these|those)\b{_ALONE}|\bone\b{_ALONE}"
    rf"|\bthat\b(?={_ENDS}|{_VERB_FOLLOWS})"
    r"|\b(?:the|this|that|these|those)\s+(?:agreement|form|paperwork|requirement|rule|trailer"
    r"|certificate|contract|one)s?\b"
    r"|\b(?:your|their|an?)\s+signature\b)"
)
_IT = rf"(?:{_THIS}|\b(?:either|any)\b{_ALONE})"
_IT_IS_DENIED = _denials(_IT, pronoun=True)
_AND = r"(?:(?:but|and|though|although|while|whereas|yet|however,?|so|also|or)\s+)*"
# "..., but we do not.", "not here", "recommended but not required", "that is no longer the case"
_SAID_NO = re.compile(
    rf"^\W*{_AND}"
    r"(?:(?:we|this\s+(?:project|repo\w*|one)|the\s+project|our\s+project|ours|you|they"
    r"|contributors)\s+"
    r"(?:(?:do|does|did|are|is|have|has)\s*(?:not|n['’]t)|won['’]t|will\s+not|need\s+not"
    r"|never\s+(?:did|do|does|have|will))\s*\W*$"
    r"|not\s+(?:here|any\s*more|any\s+longer|in\s+this|for\s+(?:us|this)|with\s+us)\b"
    r"|(?:(?:it|this|that|they|which)\s+)?(?:(?:is|are|was|were)\s+)?(?:(?:entirely|completely"
    rf"|strictly|purely|absolutely|also|just)\s+)?{_UNNEEDED}(?!\s*[:=])"
    r"|(?:(?:there\s+(?:is|are)|we\s+have)\s+)?none\b"
    r"|(?:we|there|this\s+(?:project|repo\w*)|the\s+project)\s+(?:have|has|is|are)\s+no\s+(?:such\s+)?"
    r"(?:requirement|rule|obligation|policy|need)s?\b(?!\s+(?:to|for|on|about|against)\b)"
    r"|[^.;]{0,60}?\bnone\s+of\s+(?:that|this|those|these|them|it)\b"
    # "If you like.", "Today it is your own choice"
    r"|(?:(?:only|just)\s+)?if\s+you\s+(?:like|want|wish|prefer|insist)(?:\s+to)?\s*\W*$"
    r"|(?:(?:today|now|nowadays|these\s+days|since\s+then|currently),?\s+)?(?:it|this|that)"
    r"(?:['’]s|\s+is)\s+(?:\w+\s+)?(?:up\s+to\s+you|your\s+(?:own\s+)?(?:choice|call|decision))\b"
    r"|no\s+need\b"
    # "... are welcome, but nobody is going to chase you for one"
    r"|(?:nobody|no\s+one)\s+(?:(?:is|will|would)\s+)?(?:going\s+to\s+)?(?:\w+\s+)?"
    r"(?:checks?|asks?|minds?|complains?|chases?|cares?|insists?|nags?|bothers?)\b"
    r"|we\s+(?:(?:do|will|would|are)\s*(?:not|n['’]t)|won['’]t)\s+(?:going\s+to\s+)?(?:\w+\s+)?"
    r"(?:check|mind|complain|chase|insist|nag|bother|enforce)\b"
    # "That went away with the move", "This ended in 2020"
    r"|(?:(?:it|this|that|they|all\s+of\s+(?:it|that|this))\s+)(?:\w+\s+)?(?:went\s+away|ended"
    r"|stopped|ceased|disappeared|fell\s+away|changed\s+in)\b"
    # "..., we merge either way"
    r"|[^.;]{0,80}?\b(?:either\s+way|anyway|regardless)\s*\W*$"
    r"|(?:[\w'’]+\s+){0,5}?(?:signs?\s+nothing|nothing\s+to\s+sign)\b"
    r"|(?:this|that|it)\s+(?:is|['’]s|has)\s*(?:no\s+longer|not)\s+(?:the\s+case|true|so|changed)"
    r"|(?:(?:it|this|that|they)\s+)?(?:is|are|was|were|has\s+been|have\s+been)\s+"
    rf"(?:(?!not\b|never\b)\w+\s+)?{_DROPPED}"
    r"|those\s+days\s+are\s+(?:over|gone))",
    re.IGNORECASE,
)
# Words that make it a choice. "If you want to contribute" does not.
_CHOICE = re.compile(
    r"\bif\s+you\s+(?:(?:would|['’]d)\s+)?(?:like|want|wish|prefer|choose|care|feel\s+like\s+it"
    r"|insist)(?:\s+to(?:\s+(?:sign|do|add|have|use)\b[^,;.]{0,60})?)?\s*(?:[,.;:!)]|$)"
    r"|\bup\s+to\s+you\b|\b(?:feel\s+free|welcome)\s+to\s+(?:sign|add|use|skip|omit|leave|include)\b"
    r"|\byou\s+(?:can|may|could)\s+(?:also\s+)?(?:decide|choose|opt)\s+(?:to|whether|not)\b"
    r"|(?<!\bnot )(?<!n['’]t )(?<!\bnon-)\b(?:optional(?:ly)?|voluntar(?:y|ily))\b"
    r"|\bnice\s+to\s+have\b|\b(?:advisory|informational|non-?blocking|a\s+bonus)\b"
    r"|\bsign(?:ed)?[- ]?off\s+or\s+(?:don['’]t|not)\b(?!\s+at\s+all)"
    r"|\bat\s+your\s+(?:own\s+)?discretion\b|\bnothing\s+(?:stops|prevents|keeps)\s+(?:you|anyone)\b",
    re.IGNORECASE,
)
_YEAR = r"(?:(?:early|late|mid|\w+)[\s-]+)?(?:19|20)\d\d"
_WE_WANTED = (
    r"(?:(?:\b(?:we|project|repo\w*|team|foundation|contributors?|you|everyone|everybody)\s+"
    r"(?:(?:all|still|also|once|formerly|previously|originally|initially|historically)\s+)?"
    r"|\b(?:was|were)\s+)"
    r"(?:had|required|asked|used|needed|wanted|demanded|enforced|mandatory|collected"
    r"|made\s+(?:you|people|contributors))\b"
    r"|\bhad\s+to\s+(?:be\s+)?(?:sign|carry|have|add|include|complete|agree|submit|contain|fill)\w*)"
)
_LONG_AGO = (
    r"(?:in\s+the\s+(?:past|beginning|early\s+days)|formerly|previously|historically|originally"
    r"|initially|at\s+first|ago|back\s+then|back\s+in|at\s+one\s+(?:time|point)|once"
    rf"|(?:until|before|up\s+to|prior\s+to)\s+(?:{_YEAR}|recently|last\s+\w+))\b"
)
# "Until 2022 we required a CLA", "we once had a CLA"
_PAST = re.compile(
    rf"\b{_LONG_AGO}[^.;]{{0,40}}?{_WE_WANTED}|{_WE_WANTED}[^.;]{{0,60}}?\b{_LONG_AGO}"
    r"|\b(?:we|project|repo\w*|team|foundation)\s+(?:once|formerly|previously|originally|initially"
    r"|historically)\s+(?:had|required|asked|used|needed|wanted|demanded|enforced)\b",
    re.IGNORECASE,
)
# "We asked for a CLA." Without a time it is not clear whether the project still does.
_PAST_TENSE = re.compile(_WE_WANTED, re.IGNORECASE)

# A denial with one of these covers some changes or some people only.
_CHANGES = (
    r"(?:changes?|fix(?:es)?|patch(?:es)?|contributions?|PRs?|pull\s+requests?|edits?|commits?"
    r"|corrections?|improvements?|updates?|tweaks?|submissions?)"
)
_SMALL = (
    r"(?:small(?:er)?|minor|trivial|tiny|simple|short(?:er)?|one[- ]lin\w+|single[- ]line|cosmetic"
    r"|obvious|non[- ]code|typo|documentation|docs?|spelling|translation|whitespace|formatting"
    r"|automated|bot|generated|dependency|first)"
)
_SOME_CHANGES = (
    r"(?:documentation|docs?|typos?|small|smaller|minor|trivial|tiny|simple|short|one[- ]lin\w+"
    r"|single[- ]line|translations?|tests?|spelling|cosmetic|obvious|non[- ]code|whitespace"
    r"|formatting|bug\s+reports?|issues?|comments?|examples?|readme)(?!\s+(?:project|team|repo))"
)
_SOME_PEOPLE = (
    r"(?:employees?|staff|members?|maintainers?|committers?|collaborators?|existing|returning"
    r"|first[- ]time|individuals?|students?|interns?)"
)
_SCOPED = re.compile(
    rf"\b(?:for|on|with|to|in)\s+(?:[\w'’-]+\s+){{0,3}}?(?:{_SOME_CHANGES}|{_SOME_PEOPLE})\b"
    r"|(?<!\bask )(?<!\basking )(?<!\bcheck )(?<!\bchecking )(?<!\blook )(?<!\blooking )"
    r"(?<!\bcare )\bfor\s+(?:those|these|them|such|this\s+(?:kind|sort|type))\b"
    rf"|^\W*(?:(?:only|just)\s+)?(?:fix|correct|chang|improv|updat|translat|add)ing\s+"
    rf"(?:[\w'’-]+\s+){{0,2}}?{_SOME_CHANGES}\b"
    rf"|\b{_SMALL}\s+(?:\w+\s+)?{_CHANGES}\b|\bmerge\s+commits?\b"
    rf"|\b{_CHANGES}\s+(?:(?:of|with)\s+(?:less|fewer|under|up|a\s+few|one|two|\d)|under|below"
    r"|smaller|shorter|less|up\s+to|that|which|from\s+(?!any|every|all|the\s+community)"
    r"|by(?!\s+\w+ing\b)|made"
    r"|authored|touching)\b"
    rf"|^\W*{_AND}(?:\w+\s+)?"
    rf"(?:{_SOME_CHANGES}\b|{_SOME_PEOPLE}\s+(?:(?:do|does|are|is)\s*(?:not|n['’]t)\s+"
    r"(?:need|have\s+to|required|asked|expected)|are\s+exempt|can|may|need\s+not))"
    r"|\bas\s+an?\s+(?:individual|employee|member|student)\b"
    r"|\b(?:if|when|as\s+long\s+as|provided)\s+(?:you|your|the|it|a|an|they|only)\b"
    r"(?!\s+(?:(?:would|['’]d)\s+)?(?:like|want|wish|prefer|choose|care|contribut|open|submit|send"
    r"|insist))",
    re.IGNORECASE,
)
# "Reverts made with the revert button do not need one." Any subject that is not the
# project, the reader or contributions as a whole limits what is said.
_HAS_NO_NEED = re.compile(
    rf"^\W*{_AND}(?P<subject>(?:(?!{_AUXILIARY})[^\s,;:]+\s+){{1,12}}?)"
    r"(?:(?:just|simply|really|actually|currently|still|also|usually|generally|normally|certainly"
    r"|deliberately|intentionally)\s+)?"
    r"(?:(?P<verb>(?:do|does|did|is|are|has|have|had|will|would)\s*(?:not|never|n['’]t)|never"
    r"|need\s+not|needn['’]t)\s+"
    r"(?:\w+\s+)?(?:need|requir\w+|have\s+to|subject\s+to|covered|expected|asked)\b"
    # "Generated files can be committed without a sign-off."
    r"|(?:(?:can|may|could|will)\s+(?:\w+\s+){0,4}?|(?:are|is)\s+(?:\w+\s+){0,2}?(?:accepted|merged"
    r"|taken|reviewed|allowed|fine|welcome|ok(?:ay)?)\s+)without\b)",
    re.IGNORECASE,
)
_EVERYBODY = re.compile(
    r"\b(?:we|us|ours|you|yours|i|it|this|that|they|there|here|nobody|one|everyone|everybody"
    r"|anyone|contributors?|contributions?|commits?|patch(?:es)?|requests?|PRs?|changes?|authors?"
    r"|developers?|people|projects?|repo|repository|team|community|foundation|code|work"
    r"|submissions?|process|workflow|rules?|policy|organi[sz]ation|maintainers|messages?|titles?"
    r"|branch(?:es)?|history)\s*$"
    r"|^(?:contribut|submitt|send|open|participat|join|merg)ing\b",
    re.IGNORECASE,
)
_A_NAME = re.compile(r"(?:[Tt]he\s+)?[A-Z][\w.-]*(?:\s+[A-Z][\w.-]*)*\s*")
# "Dependabot commits", "vendored patches": a word in front of the commits that is not
# one of these makes them a part of all commits.
_A_PART = re.compile(
    r"^\W*(?:the\s+)?(?!(?:all|any|each|every|no|your|our|my|their|the|these|those|this|its|new|own"
    r"|individual|single|git|external|outside|community|regular|ordinary|normal|code|future"
    r"|incoming|other|of|from|for|and|or|in|to)\b)[\w'’-]+\s+"
    r"(?:commits?|PRs?|pull\s+requests?|merge\s+requests?|patch(?:es)?|updates?|changes?)\s*$",
    re.IGNORECASE,
)


def _limits_who(clause: str, name: re.Pattern[str]) -> bool:
    """True when "... do not need a CLA" has some changes or some people as its subject."""
    found = _HAS_NO_NEED.match(clause)
    if found is None or name.search(found["subject"]):
        return False
    return _is_a_part(found["subject"], found["verb"] or "are")


def _is_a_part(subject: str, verb: str) -> bool:
    """True for "reverts" and "Dependabot commits", False for "you" and "commits"."""
    if _A_PART.match(subject):
        return True
    if _EVERYBODY.search(subject):
        return False
    # "Tidewater does not require a CLA", and not "Reverts do not require one".
    singular = not verb.lower().startswith(("do ", "don", "are", "have"))
    return not (singular and _A_NAME.fullmatch(subject))


_LARGE = re.compile(
    rf"\b(?:larger?|bigger?|substantial|significant|major|any|every)\s+(?:\w+\s+)?{_CHANGES}\b",
    re.IGNORECASE,
)
# "Not needed unless your change is large", "you do not have to sign it again" and
# "no need to sign until we have reviewed" say that it is needed at some point.
_UNLESS = re.compile(
    r"\b(?:unless|except\s+(?:for|when|if|that|on|in)|other\s+than\s+for|twice"
    r"|already\s+(?:signed|have|on\s+file)|signed\s+(?:\w+\s+){0,2}?already"
    r"|more\s+than\s+once|a\s+second\s+time|(?:for\s+)?(?:each|every)\s+(?:time|PR|pull|commit"
    r"|contribution|patch|change))\b"
    r"|\b(?:sign\w*|do\s+(?:it|this|that|so))\b[^.;]{0,60}\bagain\b"
    r"|\b(?:not|no|n['’]t)\b[^.;]{0,120}\buntil\b",
    re.IGNORECASE,
)
# "You do not need to sign the CLA before you open a pull request." Perhaps later.
_LATER = re.compile(
    r"\bbefore\s+(?:opening|submitting|you\s+(?:open|submit)|we\s+(?:review|look)"
    r"|(?:the|your)\s+(?:first\s+)?(?:review|pull|PR))\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------ requirements

# What can happen to a contribution, or to the person who sends it.
_GOOD = (
    r"(?:merg(?:e|es|ed|ing|eable)(?!\s+(?:commits?|requests?|queue|conflicts?))"
    r"|accept(?:s|ed|ing|able)?|tak(?:e|es|en|ing)|review(?:s|ed|ing)?|land(?:s|ed|ing)?"
    r"|pull(?:ed|ing)?\s+in|consider(?:s|ed)?|appl(?:y|ied)|approv(?:e|es|ed|ing)"
    r"|contribut(?:e|es|ing)|submit(?:ted|ting)?|participat(?:e|ing)|push(?:ed|ing)?|includ(?:e|ed)"
    r"|look(?:ed)?\s+at|welcome|fine|okay|ok|allowed|eligible|happy|happily|gladly|work\s+with"
    r"|send\s+(?:us|a|your|in)|open\s+(?:a|your)\s+(?:PR|pull)|get(?:s|ting)?\s+in|go(?:es)?\s+in"
    r"|commit\s+access|merge\s+button)"
)
_ONLY = rf"\bonly\s+(?:(?!with\b)\w+\s+)?(?:{_GOOD}|merge)\b[^.;]{{0,80}}?"
_BAD = (
    r"(?:reject(?:s|ed|ing)?|refus(?:e|es|ed|ing)|declin(?:e|es|ed|ing)|clos(?:e|es|ed|ing)"
    r"|block(?:s|ed|ing)?|fail(?:s|ed|ing)?|bounc(?:e|es|ed|ing)|ignor(?:e|es|ed|ing)"
    r"|stall(?:s|ed)?|complain(?:s|ed)?|flag(?:s|ged)?|hold(?:s|ing)?\s+(?:up|back)|held|returned"
    r"|turn(?:s|ed|ing)?\s+(?:[\w'’-]+\s+){0,4}?(?:away|down|back)|sen[dt]\s+(?:\w+\s+)?back"
    r"|red|stuck|(?:an?|any|no|the)\s+(?:problem|issue|blocker|obstacle)|matter(?:s|ed)?"
    r"|(?:sit|wait)(?:s|ing)?\b)"
)
_FATE = re.compile(rf"\b(?:(?P<good>{_GOOD})|(?P<bad>{_BAD}))\b", re.IGNORECASE)
# In "rejects any push" and "blocks the merge", the second word is a noun.
_A_NOUN = re.compile(r"\b(?:any|the|an?|your|every|each|all|this|our|for|of)\s+$", re.IGNORECASE)
# "We cannot merge", "marked as open and cannot be merged": where a statement starts.
# How far what happens can be from what is missing, in characters.
_NEAR = 100
_STATEMENT = re.compile(
    r"[,;:()–—]|\b(?:and|but|or|so)\s+(?=(?:\w+\s+)?(?:cannot|can|will|won|is|are|do|does|must|may"
    r"|would|should|get|gets)\b)",
    re.IGNORECASE,
)
# "No commit without a sign-off", "we cannot do without it"
_NO_ENTRY = re.compile(
    r"\b(?:cannot|can\s+not|can['’]t|could\s+not|couldn['’]t)\s+(?:\w+\s+)?(?:do|live|manage|go)"
    r"\s+without\b|"
    r"\bno\s+(?:\w+\s+)?(?:commits?|merges?|PRs?|pull\s+requests?|patch(?:es)?|contributions?|code"
    r"|reviews?|changes?|push(?:es)?)\s+(?:[\w'’]+\s+){0,3}?(?:without|until|unless|before)\b",
    re.IGNORECASE,
)
# "Not", "nobody" and also "prevents us from": each turns the verb after it around.
_NEGATOR = re.compile(
    r"\bno\s+(?:longer|one)\b|\b(?:not|never|cannot|nobody|nothing|none|no|neither|nor|unable"
    r"|hardly|rarely)\b|n['’]t\b"
    r"|\b(?:prevent|stop|keep|kept|barr?|prohibit|forb[ia]d)\w*\s+(?:[\w'’]+\s+){0,3}?(?:from|to)\b",
    re.IGNORECASE,
)
# In "before we merge", "when merging" and "in order to be accepted", the word is the
# occasion and not what happens.
_OCCASION = re.compile(
    r"\b(?:before|until|till|when(?:ever)?|while|after|once|prior\s+to|as\s+soon\s+as|by\s+the\s+time"
    r"|so\s+that|in\s+order|if|unless|ready|(?:want|wish|like)\s+(?:us\s+)?to)\b[^,;:()]*$",
    re.IGNORECASE,
)


def _lacking(term: str) -> re.Pattern[str]:
    """ "Without a CLA", "who have not signed the CLA", "the sign-off is missing"."""
    # In "we do not accept patches without a CLA", what is lacking starts at "without".
    few = (
        r"(?:(?!(?:without|w/o|lack\w*|missing|no|not|until|unless|that|who|which|whose|with"
        r"|from)\b)[\w'’-]+\s+){0,5}?"
    )
    return re.compile(
        rf"\b(?:without|w/o|lack(?:s|ed|ing)?|missing|for\s+want\s+of)\s+{few}{term}"
        rf"|\bno\s+(?:(?!longer\b|one\b|without\b|until\b|unless\b)[\w'’-]+\s+){{0,3}}?{term}"
        # "Commits that are not signed off"
        rf"|(?:\bnot|n['’]t|\bnever)\s+(?:(?:yet|been|properly|being)\s+)?{term}"
        r"|(?:\bnot|n['’]t|\bnever|\bforg[eo]t(?:ten)?(?:\s+to)?|\byet\s+to)\s+(?:yet\s+|actually\s+)?"
        r"(?:sign(?:ed)?|hav(?:e|ing)(?!\s+to\b)|has(?!\s+to\b)|add(?:ed)?|includ(?:e|ed)"
        r"|contain|carry|agreed?(?:\s+to)?|accept(?:ed)?|completed?|submit(?:ted)?|got|filled)\s+"
        rf"{few}{term}"
        rf"|{term}\s+(?:\w+\s+)?(?:(?:is|are|was|were|has\s+been|have\s+been)\s+)?"
        r"(?:missing|absent|unsigned|(?:not|n['’]t)\s+(?:yet\s+)?(?:signed|there|present|complete"
        r"|on\s+file))\b",
        re.IGNORECASE,
    )


def _failing(term: str) -> re.Pattern[str]:
    """ "While the CLA check is red", "if the DCO check isn't green"."""
    return re.compile(
        rf"{term}\s+{_CHECKER}\s+(?:(?:is|are|has|have|does|do|did)\s*(?:not|n['’]t)\s+(?:\w+\s+)?"
        r"(?:green|pass(?:ed|ing)?|succe\w+|ok(?:ay)?|happy|satisfied)"
        r"|(?:is\s+|are\s+)?(?:still\s+)?(?:red|fail(?:s|ed|ing)?))\b",
        re.IGNORECASE,
    )


def _until(term: str) -> re.Pattern[str]:
    """ "Until the CLA is signed", "unless you sign off", "only with a CLA"."""
    return re.compile(
        rf"\b(?:unless|until|till|before)\s+(?:[\w'’-]+\s+){{0,8}}?{term}", re.IGNORECASE
    )


def _only_with(term: str) -> re.Pattern[str]:
    return re.compile(
        rf"{_ONLY}\b(?:with|that|which|who|whose|if|when|once|after|under)\b[^.;]{{0,60}}?{term}"
        # "Only code from people who have signed the CLA can be accepted."
        rf"|\bonly\b[^.;]{{0,100}}?{term}[^.;]{{0,40}}?\b(?:can|may|will|are|is)\s+(?:be\s+)?"
        r"(?:accepted|merged|reviewed|considered|taken)\b"
        # "Patches go in once you have signed the CLA."
        rf"|\b{_GOOD}\s+(?:[\w'’-]+\s+){{0,4}}?(?:once|after|as\s+soon\s+as)\s+(?:you|the\s+author"
        rf"|everyone|all|your\s+\w+)\s+(?:[\w'’-]+\s+){{0,4}}?{term}"
        # "with a sign-off or not at all"
        rf"|\bwith\s+(?:[\w'’-]+\s+){{0,3}}?{term}[^.;]{{0,20}}?\bor\s+not\s+at\s+all\b",
        re.IGNORECASE,
    )


def _without(
    text: str, lacking: re.Pattern[str], until: re.Pattern[str], only_with: re.Pattern[str]
) -> str:
    """What follows from a contribution that lacks the agreement.

    "We cannot merge without a CLA" asks for one, "we merge without a CLA" and "we
    never closed a pull request for lack of one" do not. A bad end, or a good one
    that is denied, is a requirement. A good end is the opposite. When the two are
    mixed, the answer is open.
    """
    if only_with.search(text):
        return REQUIRED
    lack = lacking.search(text)
    phrase = lack or until.search(text)
    if phrase is None:
        return ""
    if _NO_ENTRY.search(text):
        return REQUIRED
    rest = text[: phrase.start()] + " " * (phrase.end() - phrase.start()) + text[phrase.end() :]
    ends_well = set()
    starts = [0, *(mark.end() for mark in _STATEMENT.finditer(rest))]
    for end in _FATE.finditer(rest):
        if end.start() - phrase.end() > _NEAR or phrase.start() - end.end() > _NEAR:
            continue
        begin = max(start for start in starts if start <= end.start())
        if end["good"] and (
            _A_NOUN.search(rest, begin, end.start()) or _OCCASION.search(rest, begin, end.start())
        ):
            continue
        turned = len(_NEGATOR.findall(rest, begin, end.start()))
        if end["bad"] and end["bad"].lower().startswith("no "):
            turned += 1
        ends_well.add((end["good"] is not None) == (turned % 2 == 0))
    if ends_well == {False}:
        return REQUIRED
    return DENIED if lack and ends_well == {True} else ""


# "Commits with no sign-off trigger the bot": somebody looks for it.
_LACKING = re.compile(
    rf"\b{_CHANGES}\s+(?:[\w'’-]+\s+){{0,5}}?(?:without|with\s+no|lack\w*|missing|ha(?:s|ve)\s+no)"
    r"\s+(?:[\w'’-]+\s+){0,3}?§\s+(?!(?:is|are|will\s+be|get)\s+(?:\w+\s+)?(?:accepted|welcome"
    r"|fine|ok(?:ay)?|merged|allowed)\b)(?:is|are|will|gets?|triggers?|causes?|makes?|shows?)\b",
    re.IGNORECASE,
)
# "Do not forget the sign-off", "you cannot skip the CLA"
_DO_NOT_SKIP = re.compile(
    r"\b(?:(?:do|to|must|may|can|should)\s*(?:not|n['’]t)|cannot|never)\s+(?:ever\s+)?"
    r"(?:forget|skip|omit|ignore|bypass|neglect|avoid|miss|leave\s+out)\b",
    re.IGNORECASE,
)
# "The CLA is not optional", "this is not negotiable"
_NO_CHOICE = re.compile(
    r"(?:\bnot|n['’]t|\bnon|\bnever)[\s-]+(?:(?:at\s+all|really|actually)\s+)?"
    r"(?:optional|voluntary|negotiable)\b",
    re.IGNORECASE,
)
# "No exceptions", "no matter how small" deny nothing.
_NO_MATTER = re.compile(
    r"\b(?:(?:there\s+(?:are|is)\s+)?no\s+exceptions?|without\s+(?:any\s+)?exceptions?"
    r"|no\s+matter(?:\s+(?:how|what|who|which|where|if|whether))?|without\s+fail)\b",
    re.IGNORECASE,
)
# "Do not add a Signed-off-by line" asks for nothing. "Not only" is no negation.
_NEGATED_VERB = re.compile(
    r"(?:\b(?:do|does|did|must|shall|should|can|could|may|will|would|please|to)\s+(?:not|never)"
    r"|\b(?:do|does|must|should|ca|could|wo|would)n['’]t|\bcannot|\bnever)"
    r"\s+(?!only\b|just\b|merely\b)(?:be\s+)?\w+",
    re.IGNORECASE,
)
_NEGATED_NEED = re.compile(
    rf"(?:\bnot|\bnever|\bno\s+longer|n['’]t|\bhardly|\brarely|\bnor|\bneither)\s+(?!only\b|just\b)"
    rf"(?:\w+\s+){{0,2}}?(?:{_NEEDED}|a\s+(?:must|requirement|condition))\b",
    re.IGNORECASE,
)
_MODAL = re.compile(
    r"\b(?:must|shall|should|need(?:s|ed)?|requir\w+|ha(?:ve|s)\s+to|mandatory|compulsory"
    r"|prerequisite|precondition|an?\s+condition\s+(?:for|of)"
    r"|obligat\w+|enforc\w+|insist\w*|(?:not|n['’]t|non)[\s-]+(?:optional|voluntary))\b",
    re.IGNORECASE,
)
# In the patterns below "§" stands for the name of the agreement. A word such as "sign",
# "ask" or "use" counts only when it is tied to that name. In "the Mercedes CLA differs,
# so run the replay tests" it is not.
_TO_NAME = r"\b[^.;§]{0,60}?§"
_SIGNING = (
    r"(?:sign(?:s|ed)?|add|includ(?:e|ed)|put|append(?:ed)?|attach|type|write|insert|enter"
    r"|complete[sd]?|fill(?:s|ed)?\s+(?:out|in)|submit(?:s|ted)?|accept(?:s|ed)?|agree[sd]?\s+to"
    r"|provide|send|certify)"
)
_FILLERS = (
    r"(?:(?:please|also|always|then|first|now|all|both|only|still|just|simply|have|has|to|be|been|who|that"
    r"|already|must|each|or|and|read\s+and)\s+){0,3}?"
)
_ASKS = re.compile(
    # "make sure that every commit is signed off", "remember the sign-off"
    rf"\b(?:ensure|make\s+sure|be\s+sure|remember){_TO_NAME}"
    # "Sign the CLA", "please add a sign-off", "contributors sign a CLA"
    r"|(?:^\W*|[,:;]\s*|\.\s+|\b(?:you|contributors?|authors?|everyone|everybody|individuals?|persons?"
    r"|people|compan(?:y|ies)|employers?|please|and|or|then|to|I)(?:['’]ve|['’]ll)?\s+)"
    rf"{_FILLERS}{_SIGNING}{_TO_NAME}"
    # "the bot asks you to sign the CLA", "you will be asked to sign the CLA"
    rf"|(?<!\bpull )(?<!\bmerge )(?<!\bfeature )\b(?:asks?|prompts?|requests?|expects?){_TO_NAME}"
    rf"|\b(?:is|are|be|gets?)\s+(?:\w+\s+)?(?:asked|prompted|requested|expected){_TO_NAME}"
    # "we want every commit signed off"
    r"|\bwe\s+(?:(?:do|also|still|just|only|really)\s+)*want\s+(?:you\b|(?:[\w'’-]+\s+){0,2}?"
    rf"(?:{_CHANGES}|contributors?|everyone|everybody|authors?)\b)[^.;§]{{0,60}}?§"
    # "every patch ends with a sign-off"
    rf"|\b(?:accompan\w+|end(?:s|ing)?\s+with|carr(?:y|ies)){_TO_NAME}"
    # "Before we merge, the CLA ...", "the CLA before your first pull request"
    rf"|\b(?:in\s+order\s+to|before\s+(?:we|you|your|any|an?|it|the)){_TO_NAME}"
    r"|§[^.;§]{0,60}?\b(?:in\s+order\s+to|before\s+(?:we|you|your|any|an?|it|the))\b"
    r"|§\s+(?:\w+\s+)?(?:is\s+|are\s+)?signed\b",
    re.IGNORECASE,
)
_HERE = (
    r"(?:we|project|repo\w*|team|community|foundation|organi[sz]ation|maintainers?|contributors?"
    rf"|authors?|you|{_CHANGES}|code|work|merges?|bots?|CI|checks?|hooks?|workflows?|actions?)"
)
_CHECKER = (
    r"(?:check(?:er)?|bot|app|action|workflow|job|status|assistant|integration|hook|process"
    r"|system)s?"
)
_USES = re.compile(
    # "we use the DCO", "contributions are covered by a CLA", "you accept the CLA"
    rf"\b{_HERE}\b[^.;§]{{0,60}}?\b(?:us(?:e|es|ing)|follow(?:s|ing)?|appl(?:y|ies)|adopt(?:s|ed)"
    r"|rel(?:y|ies)\s+on|operates?|enforces?|checks?|looks?\s+for|verif(?:y|ies)|accept(?:s|ed|ing)?"
    r"|agree(?:s|d|ing)?(?:\s+to)?|certif(?:y|ies)|compl(?:y|ies)\s+with|under|governed\s+by"
    rf"|covered\s+by|subject\s+to){_TO_NAME}"
    # "we have a DCO check", and not "we have talked about a CLA"
    r"|\b(?:we|project|repo\w*)\s+(?:do\s+)?(?:have|has)\b(?!\s+(?:\w+\s+)?(?:\w+ed|been)\b)"
    r"[^.;§]{0,40}?§"
    # "the DCO applies to every commit", "the CLA bot comments on your pull request"
    rf"|§(?:\s+{_CHECKER})?\s+(?:(?:also|then|always|automatically|still|only|just|will|now)\s+)*"
    r"(?:appl(?:y|ies)|governs?|covers?|checks?|verif\w+|looks?|fails?|pass(?:es)?|comments?|posts?"
    r"|leaves?|tells?|asks?|reminds?|turns?|blocks?|sends?|suffices?|refuses?|rejects?"
    r"|(?:is|are)\s+(?:(?:also|still|currently|now|always|only)\s+)?(?:in\s+(?:place|use|force"
    r"|effect)|checked|verified|enforced|used|enough|sufficient|collected|handled|managed"
    r"|all\s+(?:we|you|it)))\b"
    r"|\ball\s+(?:we|you|it)\s+(?:ask|need|require|takes)\b"
    # "every commit has a sign-off", "a sign-off in every commit"
    rf"|\b(?:each|every|all)\s+(?:[\w'’-]+\s+){{0,3}}?(?:contributors?|{_CHANGES}){_TO_NAME}"
    r"|§[^.;§]{0,30}?\b(?:in|on|for|from|with|to|by)\s+(?:each|every|all|your)\b"
    # "it is checked by the CLA bot"
    r"|\b(?:checked|verified|enforced|handled|managed|tracked|collected)\s+(?:\w+\s+)?(?:by|with"
    rf"|through|via){_TO_NAME}"
    # "our CLA bot", "the CLA that you sign"
    r"|(?<!\bof )(?<!\babout )(?<!\bon )\bour\s+(?:\w+\s+)?§"
    # "Use git commit -s", "Signing the CLA takes a minute", "by signing off you certify"
    r"|(?:^\W*|[,:;]\s*)(?:(?:please|then|also|just|simply|and|or|now)\s+)*"
    rf"(?:use|run|pass|try|execute|commit|amend|redo|confirm|check|verify){_TO_NAME}"
    r"|\bsigning\s+(?:(?:the|our|an?|your)\s+)?(?:\w+\s+)?§"
    rf"|\bcertify(?:ing)?{_TO_NAME}"
    r"|§[^.;§]{0,40}?\byou\s+(?:\w+\s+)?(?:certify|confirm|agree|state|declare|attest|accept|sign)\b",
    re.IGNORECASE,
)
# The trailer or the first words of the DCO, written out in the document.
_WRITTEN_OUT = re.compile(
    r"^\W*Signed-off-by\s*:\s*\S|\bBy\s+making\s+a\s+contribution\b|\bincluding\s+my\s+sign-?off\b",
    re.IGNORECASE,
)
# "You can add the line with git commit -s." Neither a rule nor a choice. "You can read
# the DCO on its website" is not even that.
_YOU_CAN = re.compile(
    r"\byou\s+(?:can|may|could)\s+(?:(?:also|then|easily|simply|just|even)\s+)?(?:sign|add|use|pass"
    r"|commit|amend|append|include|do|configure|set|run|type|complete|agree|accept|fix|rebase"
    r"|automate|alias|create|enable|squash|make)\b",
    re.IGNORECASE,
)
# "If you have signed the CLA, the check passes", "once you sign the CLA"
_ONCE_SIGNED = re.compile(
    rf"^\W*{_AND}(?:if|once|when|after|as\s+soon\s+as)\s+you(?:\s+have|['’]ve)?\s+(?:already\s+)?"
    r"sign(?:ed)?\b[^,]*§",
    re.IGNORECASE,
)
# "please see", "please refer to": a pointer and no request to sign anything.
_POINTER = re.compile(
    r"\bplease\s+(?:see|refer|consult|visit|contact|direct|note|ask|read\s+about)\b", re.IGNORECASE
)
_ABOUT = re.compile(
    r"\b(?:questions?|problems?|trouble|help|information|details|advice)\s+"
    r"(?:about|on|regarding|concerning|with)\s+(?:[\w'’-]+\s+){0,3}?§",
    re.IGNORECASE,
)
# "Sign off your commits.", "Commit with the -s flag." The verb at the start of a
# clause is an instruction.
_INSTRUCTION = re.compile(
    r"(?:^\W*|,\s*)"
    r"(?:(?:please|then|also|always|and|so|finally|next|first|just|simply|kindly|to\s+\w+)\s+)*"
    # "Sign-off" with nothing behind it, or with "of", is a noun.
    r"(?:(?:sign\s+off\b(?=\W*$)|sign[- ]?off\s+(?=(?:on\s+)?(?:your|the|each|every|all|any|both"
    r"|their|its|it|them|what\w*|these|those|individual|new|git|with|using|via|by|when|and|in"
    r"|commits?|patch\w*|changes?|work|contribut\w*)\b)(?!(?:by|in|with)\s+(?:an?|the)\b))"
    r"|commit\s+(?:[\w'’]+\s+){0,4}?(?-i:-s)(?![\w-]))"
    r"|\b(?:please|must|should)\s+(?:also\s+|always\s+)?sign[- ]?off\b",
    re.IGNORECASE,
)
# "To sign off a commit, use the -s flag" says how it is done.
_HOW_TO = re.compile(
    r"^\W*(?:(?:if|when)\s+you\s+(?:(?:would\s+)?like|want|wish|decide|choose)\s+to|to|how\s+(?:to"
    r"|(?:do|can|should)\s+\w+))\s+(?:(?:easily|quickly|automatically|also)\s+)?"
    r"(?:sign\b(?!\s+(?:up|in|on)\b)|(?:add|create|include)\s+(?:[\w'’-]+\s+){0,3}?§)",
    re.IGNORECASE,
)
# "We recommend a sign-off" is less than a rule.
_RECOMMENDS = re.compile(
    r"\b(?:recommend\w*|encourag\w+|suggest\w*|prefer(?:red|able|ably)?|appreciat\w+|good\s+practice"
    r"|good\s+idea|best\s+practice|would\s+be\s+(?:nice|great|good|helpful))\b",
    re.IGNORECASE,
)
# "The sign-off certifies that you have the right to submit the code": "submit" is
# part of what is certified.
_CERTIFIES = re.compile(
    r"(§[^.;]*?\b(?:certif(?:y|ies|ying)|confirm(?:s|ing)?|attest(?:s|ing)?|stat(?:es|ing)"
    r"|verif(?:y|ies|ying)|declar(?:es|ing)|says?|means?|indicat(?:es|ing)|assert(?:s|ing)?))\b"
    r"(?:\s+that\b|\s+you\b)[^§]*$",
    re.IGNORECASE,
)
_IS_REQUIRED = (
    r"(?:(?!not\b|never\b|no\b)\w+\s+)?(?:required|mandatory|needed|necessary|signed|enforced"
    r"|compulsory|accepted)\b"
)
_IT_IS_REQUIRED = re.compile(
    r"\b(?:sign(?:ed|ing)?|agree(?:d)?\s+to|accept(?:ed)?|complete[d]?|fill(?:ed)?\s+(?:out|in)"
    r"|submit(?:ted)?|requir\w+|need\w*|ask(?:s|ed)?\s+(?:you\s+)?for|wants?|insists?\s+on"
    r"|enforce[ds]?)\s+"
    rf"(?:\w+\s+){{0,2}}?{_THIS}"
    rf"|\b(?:must|ha(?:ve|s)\s+to|needs?\s+to|should)\s+(?:(?!not\b|never\b)\w+\s+){{1,4}}?{_THIS}"
    rf"|{_THIS}\s+(?:is|are|must\s+be|has\s+to\s+be|have\s+to\s+be|needs?\s+to\s+be|should\s+be)\s+"
    rf"{_IS_REQUIRED}"
    # "A CLA (see below) is required.", "sign-off (required)"
    rf"|^\W*(?:which\s+)?(?:is|are|must\s+be|has\s+to\s+be|needs?\s+to\s+be)\s+{_IS_REQUIRED}"
    r"|^\W*(?:(?:always|still|also|strictly|currently)\s+)?(?:required|mandatory|compulsory"
    r"|obligatory)\b(?:\s+(?:for|before|by|on|in|to)\b[^.;]*)?\W*$"
    # "New contributors have to sign.", "Everyone must sign before the first merge."
    r"|\b(?:must|ha(?:ve|s)\s+to|needs?\s+to)\s+sign\b(?!\s+(?:up|in|on|out)\b)"
    r"(?=\s*(?:$|[.,;:!]|before|first|once|only|electronically|online|here|there|when))",
    re.IGNORECASE,
)
# "For everything else we need your signature."
_EVERYTHING_ELSE = re.compile(
    r"\b(?:everything|anything|everyone|everybody|anyone|all)\s+(?:else|others?)\b|\bthe\s+rest\b",
    re.IGNORECASE,
)
# "We cannot merge without it", "until you have signed", "only commits that have it"
_IT_ALONE = rf"{_THIS}(?!\s+\w)"
_IT_LACKING = re.compile(
    rf"\bwithout\s+(?:(?:signing|having|adding)\s+(?:\w+\s+)?)?{_IT_ALONE}"
    rf"|(?:\bnot|n['’]t|\bnever)\s+(?:yet\s+)?(?:signed?|have|has|got|added?)\s+{_IT_ALONE}"
    r"|(?:\bnot|n['’]t|\bnever)\s+(?:yet\s+)?signed\b(?!\s+(?:up|in|on|out)\b)"
    rf"|{_THIS}\s+(?:is|are|was|were)\s+(?:missing|absent|not\s+(?:there|present))\b",
    re.IGNORECASE,
)
_IT_UNTIL = re.compile(
    r"\b(?:unless|until|till|before)\s+(?:[\w'’-]+\s+){0,4}?"
    rf"(?:{_IT_ALONE}|sign(?:ed)?\b(?!\s+(?:up|in|on|out)\b))"
    r"|\b(?:unless|until|till)\s+(?:you|it|that|this|they|all)(?:['’]\w+)?\s+(?:(?:is|are|have|has)"
    r"\s+)?(?:been\s+)?(?:done|complete[d]?|finished|settled|sorted|in\s+place)\b",
    re.IGNORECASE,
)
_ONLY_WITH_IT = re.compile(
    rf"{_ONLY}\b(?:with|if|once|after|when|that|which|who)\s+"
    rf"(?:[\w'’-]+\s+){{0,3}}?(?:{_IT_ALONE}|signed\b)",
    re.IGNORECASE,
)
# "..., everything else needs one", "..., but code changes do."
_ALL_ELSE = re.compile(
    # not "please say what the change does"
    r"(?<!what )(?<!what the )(?<!what your )(?<!what this )"
    r"(?<!how )(?<!how the )(?<!how your )(?<!how this )"
    rf"\b(?:else|others?|{_CHANGES}|code|features?|work)\s+(?:do|does|must|is|are"
    r"|needs?\s+(?:one|it|to)|requires?\s+(?:one|it))\s*\W*$",
    re.IGNORECASE,
)


def _adopted(term: str) -> re.Pattern[str]:
    """ "We replaced the CLA with the DCO", "we moved to the DCO", "the DCO replaces the CLA"."""
    return re.compile(
        r"\b(?:replac\w+|swapp\w+|exchang\w+)\b[^.;]{0,60}?\b(?:with|by|for)\s+"
        rf"(?:[\w'’-]+\s+){{0,3}}?{term}"
        r"|\b(?:moved|switched|migrated|shifted|changed)\b[^.;]{0,60}?\bto\s+"
        rf"(?:[\w'’-]+\s+){{0,3}}?{term}"
        rf"|\bin\s+favou?r\s+of\s+(?:[\w'’-]+\s+){{0,3}}?{term}"
        rf"|\b(?:choos\w+|chose|prefer\w*|pick\w*)\s+(?:[\w'’-]+\s+){{0,3}}?{term}\s+over\b"
        rf"|{term}\s+(?:\w+\s+){{0,2}}?(?:replac(?:ed|es)|supersed(?:ed|es))\b(?!\s+by\b)"
        rf"|{term}\s*[:?=]+\s*(?:yes|required|mandatory|needed)\b"
        # "We need no CLA, only a sign-off."
        r"|[,:–—-]\s*(?:only|just|merely|simply)\s+"
        rf"(?:(?:an?|the|your|our|simple|valid|regular)\s+){{0,3}}{term}",
        re.IGNORECASE,
    )


def _not_optional(term: str) -> re.Pattern[str]:
    """ "Squashing is optional, the sign-off is not."."""
    return re.compile(
        rf"\b(?:optional|voluntary)\b[^.]{{0,80}}?{term}(?:\s+\w+){{0,2}}?\s+(?:is|are)\s*"
        r"(?:not|n['’]t)\W*$",
        re.IGNORECASE,
    )


# ------------------------------------------------------------- other projects

_OTHER_PROJECTS = (
    r"(?:(?:(?:some|many|most|several|certain|various|countless|(?:a\s+)?few|plenty\s+of|lots\s+of"
    r"|a\s+lot\s+of)(?:\s+(?:of\s+the\s+)?other)?|other|sister|similar|larger?|bigger?)"
    r"\s+(?:(?!other\b)[\w'’-]+\s+){0,3}?(?:projects?|compan(?:y|ies)|repositor(?:y|ies)|repos"
    r"|organi[sz]ations?|foundations?|communit(?:y|ies)|ones|vendors|tools|librar(?:y|ies)"
    r"|frameworks|packages|apps|teams|groups|employers|distributions|distros|languages|crates|gems"
    r"|modules|plugins|programs|codebases)"
    r"|(?:projects?|foundations?|compan(?:y|ies)|organi[sz]ations?)\s+(?:such\s+as|like))\b"
)
_OTHERS = re.compile(rf"\b(?:{_OTHER_PROJECTS}|unlike\b|such\s+as\b)", re.IGNORECASE)
# "Many foundations make you sign a CLA." Here "you" is not the reader.
_OTHERS_DO = re.compile(
    rf"^\W*{_AND}(?:note\s+that\s+)?(?:(?:in|at|with)\s+)?{_OTHER_PROJECTS}", re.IGNORECASE
)
_SOME_OTHER = (
    r"(?:projects?|compan(?:y|ies)|librar(?:y|ies)|repositor(?:y|ies)|vendors?|foundations?|forks?"
    r"|upstreams?)"
)
_ANOTHER = re.compile(
    rf"\b(?:an?|another|any|the)\s+(?:(?!this\b|our\b)[\w'’-]+\s+){{0,2}}?{_SOME_OTHER}\s+"
    r"(?:(?:that|which|whose|where)\s+[^,.;]{0,60}?§"
    r"|(?:that\s+)?we\s+(?:\w+\s+)?(?:track|follow|fork|depend|build|use|vendor|import)\w*\b)"
    r"|^\W*(?:the\s+)?upstream\b",
    re.IGNORECASE,
)
_WE = re.compile(r"\b(?:we|us|our|ours|this\s+(?:project|repo\w*)|here)\b", re.IGNORECASE)
# "Fixes for runc belong upstream, where they want every commit signed off."
_ELSEWHERE = re.compile(
    r"\bupstream\b|\b(?:report|send|submit|file|open|fix|post|belongs?)\s+(?:\w+\s+){0,2}?"
    r"(?:there|to\s+them)\b|\bover\s+there\b"
    r"|\bthey\s+(?:\w+\s+)?(?:wants?|requires?|asks?|insists?|expects?|demands?|enforces?)\b",
    re.IGNORECASE,
)
_READER = re.compile(r"\b(?:you|your|contributors?|everyone|anyone)\b", re.IGNORECASE)
# "There is no CLA to sign" is about the project, wherever it stands.
_GENERAL = re.compile(
    r"\b(?:we|us|our|this\s+(?:project|repo\w*)|the\s+project|there\s+is|there['’]s)\b",
    re.IGNORECASE,
)
_VERB_OF_RULE = (
    r"(?:requires?|asks?\s+for|uses?|ha(?:s|ve)|demands?|needs?|wants?|insists?|enforces?|expects?)"
)
_BEFORE_NAME = r"^\W*(?:(?:but|and|while|whereas|though|although)\s+)?"
_NAMED_PROJECT = (
    # "Apache projects need a CLA"
    re.compile(
        rf"{_BEFORE_NAME}(?:(?:[Aa]ll|[Mm]ost|[Mm]any|[Oo]ther|[Tt]he)\s+)*(?P<name>[A-Z][\w.-]*)"
        r"(?:\s+[A-Z][\w.-]*){0,2}\s+(?:projects|repositories|repos)\s+"
        rf"(?:(?:\w+ly|still|also|now|both|all|often)\s+)?(?:{_VERB_OF_RULE}|ask)\b"
    ),
    # "Kubernetes requires a CLA"
    re.compile(
        rf"{_BEFORE_NAME}(?:[Tt]he\s+)?(?P<name>[A-Z][\w.-]*)"
        r"(?:\s+(?:and|,)?\s*[A-Z][\w.-]*){0,3}\s+"
        rf"(?:(?:still|also|now|both|all)\s+)?{_VERB_OF_RULE}\b"
    ),
    # "The Linux kernel requires a sign-off"
    re.compile(
        rf"{_BEFORE_NAME}[Tt]he\s+(?P<name>[A-Z][\w.-]*)\s+[a-z][\w-]*\s+"
        r"(?:(?:still|also|now)\s+)?"
        r"(?:requires|asks\s+for|uses|has|demands|needs|wants|insists|enforces|expects)\b"
    ),
    # "The website repository requires a CLA"
    re.compile(
        r"^\W*(?:the|our)\s+(?P<name>[\w.-]+)\s+(?:repo|repository|project)\s+"
        rf"(?:(?:still|also|now)\s+)?{_VERB_OF_RULE}\b",
        re.IGNORECASE,
    ),
)
_NOT_A_NAME = re.compile(
    r"(?:this|that|it|each|every\w*|any\w*|i|we|you|they|contribut\w+|submitting|merging|all|our"
    r"|first|new|please|code|changes?|commits?|patch(?:es)?|pull|corporate|individuals?|companies"
    r"|employers?|authors?|developers?|people|legal|github|no\w*|there|here|now|today|currently"
    r"|whole|entire|main|current|same|\w+(?:ing|[ts]ion|ment|ship)s?)",
    re.IGNORECASE,
)
# The foundation that a project belongs to speaks for it.
_COMPANY = re.compile(r"\b(?:Foundation|Inc|LLC|Corporation|Conservancy|GmbH|Ltd)\b")
_UNSETTLED = re.compile(
    r"\b(?:consider(?:ing|ed)?|discuss\w*|debat\w+|thinking\s+(?:about|of)|undecided|proposal"
    r"|propos(?:e|ed|ing)|(?<!no )plan(?:s|ning)?\s+to"
    r"|(?<!\bnot )(?<!n['’]t )(?<!\bno )(?:hop(?:e|es|ing)|aim(?:s|ing)?|intend(?:s|ing)?"
    r"|would\s+like|want)\s+to\s+(?:\w+\s+)?(?:add|set\s*up|introduce|adopt|switch|move|bring|start"
    r"|require|install|enable)"
    r"|(?:next|later\s+this)\s+(?:year|month|quarter|release)|eventually|one\s+day"
    r"|might\s+(?:add|adopt|introduce|require|switch|ask)"
    r"|may\s+(?:add|adopt|introduce|require|switch)\b(?!\s+you)"
    r"|whether\s+(?:to|we|or\s+not|an?|(?:you|they)\s+(?:may|can|are\s+allowed))\b(?=[^.;]{0,60}§)"
    r"|(?:ask\w*|about|question|wonder\w*|know|unclear|unsure|discussion|matters?)\s+whether\b"
    r"(?=[^.;]{0,120}§)"
    r"|not\s+(?:yet\s+)?(?:decided|sure|settled)"
    r"|open\s+question"
    r"|in\s+the\s+future|some\s+day)\b",
    re.IGNORECASE,
)
# "git commit -s and git commit -S are easily confused"
_DIFFERENCE = re.compile(
    r"\b(?:confus\w+|differences?\s+between|differs?\s+from|mix(?:ed|ing)?\s+up)\b", re.IGNORECASE
)
# "One of your commits has no sign-off" is about a commit and not about the rule.
_HAS_NONE = re.compile(
    rf"\b(?:{_CHANGES}|you|authors?|branch)\s+(?:\w+\s+)?(?:has|have|had|with|contains?|shows?)\s+"
    r"(?:still\s+)?no\b",
    re.IGNORECASE,
)
# "Others dropped theirs. We have not.", "Many projects ask for one. Ours does not."
_THEY_DROPPED = re.compile(
    r"\b(?:dropp\w+|drops?|remov\w+|retir\w+|abandon\w*|discontinu\w+|scrap\w*|ditch\w*"
    r"|abolish\w*|eliminat\w+|stopp\w+|replac\w+|(?:moved|switched|gone)\s+(?:away\s+)?from"
    r"|(?:got(?:ten)?|get)\s+rid\s+of|g[ai]ven?\s+up|done\s+away"
    # "Most crates get by without one. This one does not."
    r"|(?:gets?|got|lives?|manages?|do|does|goes?|works?)\s+(?:\w+\s+){0,2}?without)\b",
    re.IGNORECASE,
)
_WE_DIFFER = re.compile(
    rf"^\W*{_AND}(?:we|ours?|this\s+(?:project|repo\w*|one)|the\s+project|our\s+\w+)\s+"
    r"(?:(?:still|certainly|of\s+course)\s+)?(?:do|does|did|have|has|are|is)"
    r"(?P<no>\s*(?:not|n['’]t))?(?:\s+(?:yet|either|too|as\s+well))?\W*$",
    re.IGNORECASE,
)
# A negation that none of the forms above explains. With one, "sign" or "use" in
# the same clause is no proof that the project asks for anything.
_ANY_NO = re.compile(
    r"(?:\b(?:not|no|never|without|nobody|none|neither|nor|nothing|hardly|rarely)\b|n['’]t\b)"
    r"[^§]*§|\b(?:unnecessary|redundant|pointless)\b",
    re.IGNORECASE,
)
_NO_BEHIND = re.compile(
    r"§(?:(?!\b(?:if|when|unless|until|in\s+case|who|that|which|whose|because|since|so|otherwise)\b)"
    r"[^§])*?\b(?:is|are|was|were|do|does|did|has|have|will|would|need)\s*(?:not|n['’]t|never"
    r"|no\s+longer)\b",
    re.IGNORECASE,
)
# "If you haven't already, complete the CLA."
_CONDITION_FIRST = re.compile(
    r"^\W*(?:if|when|unless|since|because|as|in\s+case|although|though|while)\b[^,§]{0,160},",
    re.IGNORECASE,
)
# "If you have not signed the CLA yet, the bot will tell you": somebody looks for it.
_MISSED = re.compile(
    r"\b(?:if|when|in\s+case|who|that|whose)\b[^.;,]{0,60}?(?:\bnot|n['’]t|\bno|\bnever|\bwithout"
    r"|\black\w*|\bmissing|\bforg[eo]t\w*)\b[^.;,]{0,40}§",
    re.IGNORECASE,
)
# "It is fine if your commits have no sign-off": the condition is not a limit.
_ONLY_THIS = re.compile(r"\s*[,;:–—-]\s*(?:only|just|merely)\b.*$", re.IGNORECASE)
_PLAIN_CONDITION = re.compile(
    rf"\b(?:if|when)\s+(?:(?:you|your|the|an?)\s+)?(?:\w+\s+)?(?:{_CHANGES}\s+)?"
    r"(?:do|does|did|has|have|had|is|are|contains?)\s*(?:not|n['’]t|no)\b",
    re.IGNORECASE,
)
_STILL_NEEDED = re.compile(
    r"^\s*(?:(?:is|are|was|were|be)\s+)?(?:required|needed|necessary)\b", re.IGNORECASE
)
# "The DCO is a short statement ...": what it is, and not that it is asked for.
_DEFINES = re.compile(
    r"^\W*(?:(?:the|an?|our)\s+)?§(?:\s*\([^()]{0,40}\))?\s*(?:line\s+|trailer\s+)?"
    r"(?:is|means|stands\s+for|was|certifies)\s+(?:(?:simply|just|only|basically)\s+)?"
    r"(?:an?|the|your|our|short|how|what|where|not|described|explained|documented)\b",
    re.IGNORECASE,
)
# "Squashing is optional. The sign-off is not."
_ELLIPTIC = re.compile(r"\b(?:is|are)\s*(?:not|n['’]t)\W*$", re.IGNORECASE)
# After "typo fixes don't need one": "but anything larger does", "but you do for new features".
_BUT_IT_DOES = re.compile(
    rf"^\W*{_AND}(?:while\s+|whereas\s+|though\s+|although\s+)?"
    r"(?:than\s+that\s+|(?!(?:what|whatever|how|why|who|which|that|if|when|not|no|nobody|nothing|neither)\b)"
    r"[\w'’-]+\s+){1,7}?"
    r"(?:do|does|will|must)\W*$"
    rf"|^\W*{_AND}(?:you\s+do|(?:it\s+)?is)\s+(?:for|with)\s+(?!.*\bto\s+\w)",
    re.IGNORECASE,
)
# After "typo fixes don't need one", "but bigger ones do" is about changes and not projects.
_BIGGER_ONES = re.compile(
    rf"^\W*{_AND}(?:all\s+|any\s+|the\s+)?(?:\w+(?:er|or)|other|new|more\s+\w+)\s+ones\s+(?:do|does|will|must)\W*$",
    re.IGNORECASE,
)
_NEEDS_NONE = re.compile(r"\b(?:not|no|never|cannot)\b|n['’]t\b", re.IGNORECASE)
_ANY_POINTER = re.compile(_THIS, re.IGNORECASE)
_IN_CONDITION = re.compile(r"\b(?:if|whether)\b[^,]{0,200}$", re.IGNORECASE)
# "If your employer requires a CLA, tell us." A condition asks for nothing.
_IF = re.compile(rf"^\W*{_AND}(?:if|whether|in\s+case)\b", re.IGNORECASE)
_NOT_ENOUGH = re.compile(r"\bnot\s+(?:enough|sufficient)\b", re.IGNORECASE)
_THINK_THAT = re.compile(r"\b(think|believe|feel)\s+that\b", re.IGNORECASE)
# "No need to sign a CLA before you start" is about every CLA, "the CLA" is about one.
_ANY_ONE = re.compile(rf"\b(?:an?|any)\s+{_ANY_TERM}|\bsign\s+(?:an?|any)\b", re.IGNORECASE)
# "Although not required, a sign-off helps us": the denial comes before the name.
_COMES_FIRST = re.compile(r"^\W*(?:although|though|while|whilst|even\s+(?:if|though))\b", re.I)


@dataclass(frozen=True)
class Term:
    """The patterns for one of the two agreements."""

    name: re.Pattern[str]
    denied: re.Pattern[str]
    # A contribution that lacks it, one that comes before it, and "only with".
    lacking: re.Pattern[str]
    failing: re.Pattern[str]
    until: re.Pattern[str]
    only_with: re.Pattern[str]
    adopted: re.Pattern[str]
    not_optional: re.Pattern[str]
    # A name that is beyond doubt. Without it, "sign off" can mean approval.
    sure: re.Pattern[str] | None = None

    def named_in(self, text: str) -> bool:
        if self.name.search(text) is None:
            return False
        if self.sure is None or self.sure.search(text):
            return True
        if _SIGNED_OFF.search(text) and not _WORK.search(text):
            return False
        return _APPROVAL.search(text) is None


def _term(name: str, sure: str | None = None) -> Term:
    return Term(
        re.compile(name, re.IGNORECASE),
        _denials(name),
        _lacking(name),
        _failing(name),
        _until(name),
        _only_with(name),
        _adopted(name),
        _not_optional(name),
        re.compile(sure, re.IGNORECASE) if sure else None,
    )


def _sure_sign_off(name: str) -> str:
    return (
        rf"{name}|{_SIGN_OFF}\s+(?:on\s+)?{_COMMITS}"
        rf"|\bcommits?\b[^.;]{{0,40}}?{_SIGN_OFF}(?!\s+by\s+(?!{_AUTHOR}))"
    )


CLA = _term(_CLA_TERM)
DCO = _term(_DCO_TERM, _sure_sign_off(_DCO_NAME))


@cache
def _without_abbreviation(term: Term) -> Term:
    """The same agreement for a document in which its abbreviation means something else."""
    if term is CLA:
        return _term(rf"(?:{_CLA_FULL_NAME})")
    name = rf"(?:{_DCO_FULL_NAME})"
    return _term(rf"(?:{name}|{_SIGN_OFF})", _sure_sign_off(name))


# "CLA (control law accelerator)", "command line application (CLA)", "`dco` is short for".
# A word and what stands between two words share no character, so that a long row of
# dashes is read only once.
_SPELLED = r"[A-Za-z]\w*(?:[\s-]\w+){1,5}"
_GLOSSES = re.compile(
    rf"\b(?P<short>CLA|DCO)s?\b[`\"'”’]*\s*\((?P<behind>{_SPELLED})\)"
    rf"|\b(?P<front>{_SPELLED})\s*\([`\"'“‘]*(?P<short2>CLA|DCO)s?[`\"'”’]*\)"
    r"|\b(?P<short3>CLA|DCO)\b[`\"'”’]*\s+(?:is|stands|means|=)\s+(?:\w+\s+){0,3}?(?:for\s+)?"
    r"(?P<meaning>[^.\n]{3,60})"
)


def _means_something_else(text: str, short: str) -> bool:
    """True when the document writes out the abbreviation and it is no agreement."""
    for found in _GLOSSES.finditer(text):
        if (found["short"] or found["short2"] or found["short3"]) != short:
            continue
        if found["meaning"] is not None:
            # "The CLA is a legal document" explains it, "CLA stands for ..." spells it out.
            spelled = re.search(r"\b(?:stands|short(?:hand)?)\s+for\b", found[0]) is not None
            words = found["meaning"]
        else:
            words = found["behind"] or found["front"]
            initials = "".join(w[0] for w in re.split(r"[\s-]+", words) if len(w) > 2).upper()
            spelled = initials.endswith(short)
        if spelled and not re.search(r"licen[cs]|agreement|origin|certificate", words, re.I):
            return True
    return False


_GIT_COMMIT = re.compile(r"\bgit\s+commit\b", re.IGNORECASE)
_DASH_S = re.compile(r"(?<![\w-])-s(?![\w-])")


# "Copyright must be assigned to the foundation" says the same as "you must assign copyright to
# the foundation", and the patterns read the second form. "The copyright of a file is assigned to
# its author" is about an owner.
_COPYRIGHT_FIRST = re.compile(
    r"\b(?:(?:the|your|its|their|all|any|full|each)\s+){0,2}copyrights?"
    r"(?:\s+(?:ownership|interests?|title))?"
    rf"(?P<of>\s+(?:of|in|on|to|for)(?:\s+(?!{_AUXILIARY}|(?:be|to|not|never|no)\b)[\w'’/-]+){{1,7}}?)?"
    r"\s+(?P<said>(?:(?:must|should|shall|will|would|may|might|can|cannot|could|ought|needs?|has|have|do|does|is|are"
    r"|(?:must|should|need|has|have|do|does|is|are|wo|ca)n['’]t|not|never|no\s+longer|only|first|also|always|still"
    r"|then|to|required|expected|supposed|be|been|\w+ly)\s+){1,6})"
    r"(?P<verb>assign|transfer)(?:r?ed)\b"
    r"(?!\s+an?\b|\s+to\s+(?:(?:the|its|their|each|his|her|your)\s+)?"
    r"(?:(?:respective|original|individual|actual|rightful)\s+)?"
    r"(?:authors?|contributors?|owners?|creators?|holders?|writers?|developers?|employers?)\b)",
    re.IGNORECASE,
)
_FOR_YOU = {"has": "have", "needs": "need", "does": "do", "doesn't": "don't", "hasn't": "haven't"}


def _verb_first(match: re.Match[str]) -> str:
    said = [_FOR_YOU.get(w, w) for w in match["said"].lower().replace("’", "'").split()]
    if "be" not in said and match["of"] and not _WORK.search(match["of"]):
        # "The copyright of this guide is assigned to the foundation": who owns it.
        return match[0]
    verb = match["verb"].lower()
    if "been" in said:
        said.remove("been")
        verb += "red" if verb == "transfer" else "ed"
    elif "be" in said:
        # "must be", "do not have to be", "are required to be"
        said.remove("be")
        said = ["are" if word == "is" else word for word in said]
    else:
        # "is assigned", "is not assigned", "isn't assigned"
        denied = {"not", "isn't", "aren't"} & set(said)
        said = [w for w in said if w not in ("is", "are", "not", "isn't", "aren't")]
        said = ["do not", *said] if denied else said
    return " ".join(["you", *said, verb, f"copyright{match['of'] or ''}"])


def plain(text: str) -> str:
    """The sentence without addresses, whose words say nothing about the project."""
    text = _OWNERS.sub(" ", _LICENSE_HEADER.sub(" ", _URL.sub(" ", text)))
    text = _COPYRIGHT_FIRST.sub(_verb_first, text)
    # "A plain git commit will do, you can leave out the -s."
    return _DASH_S.sub("--signoff", text) if _GIT_COMMIT.search(text) else text


def _about_others(clause: str, names: frozenset[str]) -> bool:
    """True for a clause about what another project does."""
    blanked = _ANY_NAME.sub("§", clause)
    if _ANOTHER.search(blanked):
        return True
    if _WE.search(clause):
        return False
    if _OTHERS_DO.search(clause) or _ELSEWHERE.search(clause):
        return True
    if _READER.search(clause):
        return False
    if _OTHERS.search(clause):
        return True
    for pattern in _NAMED_PROJECT:
        subject = pattern.match(blanked)
        if subject is not None:
            name = subject["name"].lower()
            ours = any(name in own or own in name for own in names)
            return not (ours or _NOT_A_NAME.fullmatch(name) or _COMPANY.search(subject[0]))
    return False


def _pointing_back(clause: str, whole: str) -> str:
    """What a clause says that does not name the agreement: "but we dropped it"."""
    fate = _without(clause, _IT_LACKING, _IT_UNTIL, _ONLY_WITH_IT)
    if fate == REQUIRED:
        return REQUIRED
    if fate == DENIED or _IT_IS_DENIED.search(clause) or _SAID_NO.search(clause):
        if _UNLESS.search(whole):
            return REQUIRED
        limited = _SCOPED.search(whole) or _limits_who(clause, _ANY_NAME)
        return _EXEMPT if limited else DENIED
    said = _NEGATED_VERB.sub(" ", clause)
    asked = _IT_IS_REQUIRED.search(said)
    if (asked and not _NEGATOR.search(said, 0, asked.start())) or _ALL_ELSE.search(clause):
        # "Nobody ever signed it" asks for nothing.
        return REQUIRED
    if _EVERYTHING_ELSE.search(whole) and _MODAL.search(said):
        return REQUIRED
    # "Small fixes do not": the fixes are exempt and the project is not the subject.
    return ""


def _clause_reading(clause: str, lead: str, term: Term, fate: str) -> str:
    """What one clause says, or ``""`` when it says nothing about the agreement.

    ``fate`` is what happens to a contribution without it, as far as the statement
    that the clause belongs to says so.
    """
    whole = f"{lead}, {clause}" if lead else clause
    name = term.name.search(clause)
    if name is None:
        return _pointing_back(clause, whole)
    if _UNSETTLED.search(term.name.sub("§", whole)) or _DIFFERENCE.search(whole):
        return ""
    if fate == REQUIRED or term.adopted.search(clause):
        return REQUIRED
    if _LACKING.search(term.name.sub("§", clause)):
        return IN_USE
    denied = term.denied.search(clause)
    if denied and (
        _IN_CONDITION.search(clause, 0, denied.start()) or _HAS_NONE.search(clause, 0, name.end())
    ):
        # "If there is no CLA on file, the bot asks for one": a condition denies nothing.
        denied = None
    if denied or fate == DENIED or _CHOICE.search(whole):
        if _UNLESS.search(whole):
            return REQUIRED
        later = _LATER.search(whole) and not _ANY_ONE.search(clause)
        scope = _ONLY_THIS.sub("", _PLAIN_CONDITION.sub(" ", whole))
        limited = _SCOPED.search(scope) or _limits_who(clause, term.name)
        if not later and (_LARGE.search(whole) or not limited):
            return DENIED
        if denied:
            # "Mandatory for code and optional for documentation"
            behind = _STILL_NEEDED.sub(" ", clause[denied.end() :])
            clause = clause[: denied.start()] + behind
        return REQUIRED if _MODAL.search(clause) else _EXEMPT
    if _PAST.search(whole) or _IT_IS_DENIED.search(clause, name.end()):
        # "Until 2022 we had a CLA", "CLAs are a burden, which is why we do not use one"
        return DENIED
    blanked = _CERTIFIES.sub(r"\1", term.name.sub("§", clause))
    rest = _NEGATED_NEED.sub(" ", _NEGATED_VERB.sub(" ", blanked))
    if _PAST_TENSE.search(rest) or _ABOUT.search(rest):
        return ""
    if _NOT_ENOUGH.search(rest):
        return ""
    if _WRITTEN_OUT.search(clause) or _HOW_TO.search(clause) or _HOW_TO.search(blanked):
        return IN_USE
    if _YOU_CAN.search(rest) or _ONCE_SIGNED.search(rest):
        return IN_USE
    if _MISSED.search(blanked):
        return IN_USE
    if _ANY_NO.search(_CONDITION_FIRST.sub("", rest)) or _NO_BEHIND.search(blanked):
        return ""
    if _INSTRUCTION.search(clause):
        return REQUIRED
    if _MODAL.search(rest):
        return "" if _IF.search(clause) and not _ASKS.search(rest) else REQUIRED
    if _DEFINES.search(rest) or _POINTER.search(rest):
        return ""
    if _RECOMMENDS.search(rest):
        return ""
    if _ASKS.search(rest):
        return REQUIRED
    return IN_USE if _USES.search(rest) else ""


def read(
    text: str,
    term: Term,
    names: frozenset[str] = frozenset(),
    *,
    checkbox: bool = False,
    before: str = "",
) -> str:
    """How one sentence reads that names the agreement, or that points back to it.

    ``names`` are the names of the repository and its owner, so that "Foo requires
    a CLA" counts when Foo is this project. ``before`` is the sentence in front of
    it: "Fixing a typo? No CLA needed." and "Others dropped theirs. We have not."
    """
    text = _THINK_THAT.sub(r"\1", _GLOSS.sub(r"\1", text))
    text = _NO_MATTER.sub(" ", _NO_CHOICE.sub(" mandatory", _DO_NOT_SKIP.sub("remember", text)))
    text = text.strip()
    named = term.name.search(text) is not None
    if term.not_optional.search(text):
        return REQUIRED
    # True when a clause can point back: after the name, or at the start of a
    # sentence that does not name the agreement. In "a test is welcome, but it is
    # not required", "it" is the test.
    known = not named
    result, exempt = NAMED, False
    # True after "typo fixes don't need one", and not after "typo fixes are exempt".
    exempt_by_no = False
    # What others do: None when nothing was said, True when they dropped it.
    others: bool | None = None
    if before and _about_others(before, names):
        others = _THEY_DROPPED.search(before) is not None
    situation = before if before.endswith("?") else ""
    for group in _clauses(text):
        together = ", ".join(group)
        fate = _without(together, term.lacking, term.until, term.only_with)
        named_here = term.name.search(together)
        if named_here and not fate:
            # "... looks for a sign-off and refuses a patch in which it is missing"
            behind = together[named_here.end() :]
            if REQUIRED in (
                _without(behind, _IT_LACKING, _IT_UNTIL, _ONLY_WITH_IT),
                _without(together, term.failing, term.until, term.only_with),
            ):
                fate = REQUIRED
        for index, clause in enumerate(group):
            known = known or term.name.search(clause) is not None
            if not known and not _COMES_FIRST.search(clause):
                continue
            lead = group[index - 1] if index and _LEADS_IN.match(group[index - 1]) else situation
            differs = _WE_DIFFER.match(clause) if others is not None else None
            if differs:
                # "Others ask for one. We do not.", "Others dropped theirs. We have not."
                reading = REQUIRED if others == bool(differs["no"]) else DENIED
            elif not (exempt_by_no and _BIGGER_ONES.match(clause)) and (
                _about_others(clause, names) or (lead and _OTHERS_DO.search(lead))
            ):
                others = _THEY_DROPPED.search(clause) is not None
                continue
            else:
                reading = _clause_reading(clause, lead, term, fate)
                if exempt and not exempt_by_no and reading == "" and _ELLIPTIC.search(clause):
                    # "Commits by the bot are exempt; commits by people are not."
                    reading = REQUIRED
                elif exempt_by_no and reading == "" and _BUT_IT_DOES.search(clause):
                    reading = REQUIRED
            if (
                checkbox
                and reading == DENIED
                and not _GENERAL.search(text)
                and not term.name.search(text.split(clause, 1)[0])
                and text.split(clause, 1)[0].strip()
            ):
                # "- [ ] Documentation only (no CLA needed)", and not "Signed off (optional)"
                reading = _EXEMPT
            exempt = exempt or reading == _EXEMPT
            exempt_by_no = exempt_by_no or (
                reading == _EXEMPT and _NEEDS_NONE.search(clause) is not None
            )
            if reading in (DENIED, REQUIRED) or (reading == IN_USE and result == NAMED):
                result = reading
        if not named and others is None and not _ANY_POINTER.search(together):
            # What follows "you can add a test" in the same sentence is about the test.
            break
    if checkbox and named and (result == IN_USE or (result == NAMED and not exempt)):
        # "- [ ] CLA signed" is a box that the contributor has to tick.
        return REQUIRED
    return result


# ---------------------------------------------------------------- documents

_LABEL = r"^\W*(?:a(?:nswer)?\s*[:.)–—-]\s*)?"
_YES = re.compile(
    rf"{_LABEL}(?:yes|yep|yeah|sure|always|of\s+course|correct|absolutely|definitely|indeed"
    r"|(?:i['’]m\s+)?afraid\s+so|unfortunately,?\s+yes)\b",
    re.IGNORECASE,
)
_NO_ANSWER = re.compile(
    rf"{_LABEL}(?:no|nope|never|none|nobody|not(?:\s+(?:at\s+all|here|any\s*more|really|for|in"
    r"|with))?)\b",
    re.IGNORECASE,
)
# "Can I contribute without a CLA?", "Is the CLA optional?": here "yes" denies it.
_ASKS_IF_FREE = re.compile(r"\b(?:without|optional|voluntary|skip|avoid)\b", re.IGNORECASE)
# "Why do we need a CLA?", "How do I sign off?": the question takes it for granted.
_TAKES_FOR_GRANTED = re.compile(
    r"^\W*(?:why|how\s+(?:do|can|should)\s+\w+\s+sign)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Line:
    """A sentence about the agreement, where it is and how it reads."""

    reading: str
    line: int
    end_line: int
    quote: str


# "Did you sign the CLA? If not, please do." Somebody has to.
_IF_NOT = re.compile(r"^\W*if\s+(?:not|no)\b", re.IGNORECASE)


# "Only for code changes", "No, only if your employer owns the code"
_ONLY_FOR = re.compile(
    rf"{_LABEL}(?:(?:yes|no)\b\W*)?(?:but\s+)?(?:only|just)\s+(?:for|if|when|on|in|once|with)\b",
    re.IGNORECASE,
)
# "For every pull request? No, once is enough." "For merge commits? No, only your own."
_THE_REST = re.compile(
    r"\bonce\b|\bonly\b|\bone\s+(?:\w+\s+)?is\s+enough\b|\bthe\s+first\b", re.IGNORECASE
)
# "Do Dependabot commits need a sign-off?"
_WHO_IS_ASKED = re.compile(
    r"^\W*(?:q\W+)?(?P<verb>do|does|must|should|are|is)\s+"
    r"(?P<subject>(?:[\w'’-]+\s+){1,5}?)(?:need|have|require|carry|be|sign(?!-)|required|exempt)\b",
    re.IGNORECASE,
)


def _asks_about_a_part(question: str) -> bool:
    """True for "for every pull request?", "for a typo fix?" and "do bots need one?"."""
    if any(limit.search(question) for limit in (_UNLESS, _SCOPED, _LATER)):
        return True
    who = _WHO_IS_ASKED.match(question)
    if who is None or _ANY_NAME.search(who["subject"]):
        # In "Is a sign-off required?" nobody is left out.
        return False
    return _is_a_part(who["subject"], f"{who['verb']} ")


def _answer(question: str, answer: str, term: Term, names: frozenset[str]) -> str:
    free = _ASKS_IF_FREE.search(question) is not None
    if _IF_NOT.match(answer):
        denied = _SAID_NO.search(_IF_NOT.sub("", answer).lstrip(" ,")) or _CHOICE.search(answer)
        return DENIED if denied else REQUIRED
    if _ONLY_FOR.match(answer):
        return DENIED if _CHOICE.search(answer) else REQUIRED
    if _YES.match(answer):
        return DENIED if free else REQUIRED
    if _NO_ANSWER.match(answer):
        if free or _UNLESS.search(answer):
            return REQUIRED
        if term.named_in(answer) and read(answer, term, names) == DENIED:
            # "No, we have no CLA."
            return DENIED
        if _asks_about_a_part(question):
            return REQUIRED if _THE_REST.search(answer) else NAMED
        # "Not for small fixes."
        return NAMED if _SCOPED.search(answer) else DENIED
    return read(answer, term, names)


def _question(said: str, term: Term, kind: str, names: frozenset[str]) -> str:
    """A question asks. Only in a template is it one for the contributor."""
    if kind != KIND_PR_TEMPLATE:
        return read(said.rstrip(" ?"), term, names) if _TAKES_FOR_GRANTED.match(said) else NAMED
    reading = read(said.rstrip(" ?"), term, names)
    return REQUIRED if reading == NAMED else reading


# The lead "Things that others want and we don't:" in front of "a DCO sign-off"
_OPEN_END = re.compile(r"(\b(?:do|does)\s+not|\b(?:do|does)n['’]t)\W*$", re.IGNORECASE)
_CELL_NO = re.compile(
    r"^\W*(?:(?:no|none|never|n/a|not\b.*|optional|exempt|unnecessary)\b.*|[-–—✗✘❌×]?)\W*$",
    re.IGNORECASE,
)
_CELL_YES = re.compile(
    r"^\W*(?:(?:yes|required|needed|mandatory|must|always|necessary|signed)\b.*|[✓✔✅x])\W*$",
    re.IGNORECASE,
)


def _columns(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def _cell_reading(header: str, row: str, term: Term) -> str:
    """The reading of a table row whose column is headed by the agreement."""
    titles, cells = _columns(header), _columns(row)
    for title, cell in zip(titles[1:], cells[1:], strict=False):
        if term.named_in(title):
            if _CELL_YES.match(cell):
                return REQUIRED
            # "| documentation | not needed |" is an exemption.
            return _EXEMPT if _CELL_NO.match(cell) else ""
    return ""


_SIGN_YOUR_WORK = re.compile(
    r"^\W*(?:[\d.]+\s+)?(?:please\s+)?sign(?:ing)?(?:[- ]off)?\s+(?:(?:on|off)\s+)?"
    r"(?:(?:your|the|all|every)\s+)?(?:work|commits?|patch(?:es)?|contributions?)\b",
    re.IGNORECASE,
)
# "[cla]: https://example.com/cla" is the target of a link and no sentence.
_LINK_TARGET = re.compile(r"^\W{0,3}\[[^\]\n]{1,80}\]:\s")


def lines_about(text: str, term: Term, kind: str, names: tuple[str, ...] = ()) -> list[Line]:
    """Every sentence of a document that names the agreement or rules on it.

    "We have a CLA. You need to sign it once." and a section headed "CLA" are read
    together with what they point back to. A sentence that does not name the
    agreement itself is listed only when it states or denies the requirement.
    """
    if _means_something_else(text, "CLA" if term is CLA else "DCO"):
        term = _without_abbreviation(term)
    own = frozenset(name.lower() for name in names if len(name) > 2)
    found: list[Line] = []
    # The paragraph that named the agreement last, and where its lines start.
    block, start = -1, 0
    section, first_block = "", 0
    previous: Sentence | None = None
    asked: Sentence | None = None
    # The first row of the table that is being read, when it names the agreement.
    table = ""
    for sentence in split_sentences(text):
        if _LINK_TARGET.match(sentence.text):
            continue
        said = plain(sentence.says or sentence.text)
        named = term.named_in(said)
        lead = "" if sentence.checkbox or sentence.lead.endswith("?") else plain(sentence.lead)
        heading = plain(sentence.heading.rsplit(" > ", 1)[-1])
        if sentence.heading != section:
            section, first_block = sentence.heading, sentence.block
        # Under the heading "CLA", "it" is the CLA in the first paragraph and at the
        # start of the others.
        opens = previous is None or sentence.block != previous.block
        before = "" if opens or previous is None else plain(previous.text)
        points_back = not sentence.is_heading and (
            sentence.block == block
            or term.named_in(lead)
            or (term.named_in(heading) and (opens or sentence.block == first_block))
        )
        is_row = sentence.text.startswith("|")
        if not is_row:
            table = ""
        elif not sentence.says:
            table = sentence.text if named else ""
        if not opens and (
            (named and _ELLIPTIC.search(said))
            # "Small fixes need no CLA. Everything else does."
            or (term.named_in(before) and (_BUT_IT_DOES.search(said) or _ELLIPTIC.search(said)))
        ):
            said = f"{before.rstrip(' .')}; {said}"
        previous = sentence
        question = said.rstrip(" \"'”’)").endswith("?")
        quote, line = sentence.written, sentence.line
        if table and sentence.says and (cell := _cell_reading(table, sentence.text, term)):
            reading, named = (NAMED if cell == _EXEMPT else cell), True
        elif asked is not None and not question and not sentence.is_heading:
            reading = _answer(plain(asked.text), said, term, own)
            if reading != NAMED:
                # The question is listed together with its answer.
                if found and found[-1].line == asked.line:
                    found.pop()
                quote, line, named = f"{asked.written} {sentence.written}", asked.line, True
        elif not (named or points_back):
            asked = None
            continue
        elif question:
            reading = _question(said, term, kind, own) if named else NAMED
        elif named and lead:
            # "We do not ask for:" and the item "a CLA".
            joined = _OPEN_END.sub(r"\1 want", lead.rstrip(" :"))
            reading = read(f"{joined} {said}", term, own)
            if reading == NAMED and not (_NEGATOR.search(lead) or _about_others(lead, own)):
                # "Before you open a pull request:" and "If you haven't already, sign the CLA".
                reading = read(said, term, own)
        else:
            reading = read(said, term, own, checkbox=sentence.checkbox, before=before)
            under_heading = f"{heading} {said}"
            if (
                named
                and reading == NAMED
                and not sentence.checkbox
                and read(under_heading, term, own) == DENIED
            ):
                # The item "a CLA" under the heading "Not required".
                reading = DENIED
            elif (
                named
                and reading == NAMED
                and _SIGN_YOUR_WORK.match(heading)
                and _DEFINES.search(term.name.sub("§", said))
            ):
                # "Sign your work" and "The sign-off is a line at the end of the message".
                reading = IN_USE
        asked = sentence if question and named else None
        if sentence.is_heading and reading == REQUIRED:
            # "Signing the CLA" over a section that says there is none.
            reading = IN_USE
        if sentence.block != block and (named or (opens and points_back)):
            # "This is no longer needed" at the start of a paragraph is about the
            # paragraphs before it.
            start = len(found) if named else min(start, len(found))
            block = sentence.block
        if reading == DENIED and sentence.block == block:
            # "Contributors must sign a CLA. Update: this is no longer needed."
            found[start:] = [
                replace(old, reading=NAMED) if old.reading in (REQUIRED, IN_USE) else old
                for old in found[start:]
            ]
        # A table row is read cell by cell, and listed again only for a new reading.
        repeated = found and (found[-1].line, found[-1].quote) == (line, quote)
        if repeated and reading in (NAMED, found[-1].reading):
            continue
        if named or reading != NAMED:
            found.append(Line(reading, line, sentence.end_line, quote))
    return found
