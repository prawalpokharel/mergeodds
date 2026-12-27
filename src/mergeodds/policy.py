"""AI contribution policy: explicit keyword rules over a repository's own files.

The classifier never infers. Every outcome comes from a sentence that matched a
named rule, and that sentence is returned with its file and line. When rules
disagree, or when AI use is discussed and no rule matches, the outcome is
``unclear`` and the lines are shown so a person can read them.
"""

from __future__ import annotations

import bisect
import html
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property

BAN = "ban"
DISCLOSURE = "disclosure_required"
REVIEW = "allowed_with_human_review"
ALLOWED = "allowed"
UNCLEAR = "unclear"
NONE_FOUND = "none_found"

LABELS = {
    BAN: "ban",
    DISCLOSURE: "disclosure required",
    REVIEW: "allowed with human review",
    ALLOWED: "allowed, no condition matched",
    UNCLEAR: "unclear, read the quoted lines",
    NONE_FOUND: "none found",
}

# Match categories beyond the verdicts. "conditional" is a ban sentence with a
# human-involvement qualifier ("fully automated", "without review", "one-shot",
# "vibe-coded"). It counts as a human-review rule. A ban whose condition is
# disclosure ("not accepted unless disclosed") is a disclosure rule.
CONDITIONAL = "conditional_ban"
# A ban in one part of the code: "AI-generated code is not accepted in the core module".
# It says nothing about the rest, so without a general ban it makes the verdict unclear.
PARTIAL = "partial_ban"
OPTIONAL = "disclosure_optional"
# A restriction on one narrow thing: AI co-author trailers, AI-made images,
# AI-written issue text or comments, or what a coding agent may do on its own.
# It never decides the verdict. It is listed beside one, and alone it gives
# "unclear".
NARROW = "narrow_restriction"
# A "no AI was used" tick box in a pull request template that offers no "AI was
# used" option. It is a ban only when no sentence in the files read states a
# disclosure, review or permission rule.
ATTEST = "no_ai_attestation"
MENTION = "mention"

# File kinds, set by the caller.
KIND_CONTRIBUTING = "contributing"
KIND_AI_POLICY = "ai_policy"
KIND_AGENTS = "agent_instructions"
KIND_PR_TEMPLATE = "pr_template"

# --------------------------------------------------------------------- terms

# What can stand behind the name of the model with a capital letter: "Claude Code", "Claude Policy".
_CLAUDE_PRODUCT = (
    r"(?:Code|Opus|Sonnet|Haiku|Fable|AI|Desktop|Agents?|Instant|API|Max|Pro|Skills?|Plugins?"
    r"|Polic(?:y|ies)|Usage|Use|Rules?|Guid(?:e|elines|ance))\b"
)
_AI = (
    r"(?:\bA\.?I\b\.?|\bLLMs?\b|\bGen[- ]?AI\b|\b(?:large )?language models?\b"
    r"|\bgenerative (?:AI|artificial intelligence|tools?|models?|tooling)\b"
    r"|\bartificial intelligence\b|\bChat[- ]?GPT\b|\bCo-?pilot\b|\bGemini\b|\bCodex\b"
    r"|\bGPT-?\d[\w.]*\b|\bTabnine\b|\bCodeWhisperer\b|\bCodeium\b|\bDeepSeek\b"
    r"|\bneural net(?:work)?s?\b|\bmachine[- ]learning (?:tools?|models?|systems?)\b"
    # Claude, but not a person such as "Claude Bernard".
    rf"|\bClaude\b(?!\s+(?!{_CLAUDE_PRODUCT})(?-i:[A-Z][a-z]))"
    r"|\b(?:machine|bot|computer|ML)[- ](?:generated|written|authored|produced|made|assisted)\b"
    r"|\bcoding (?:agents?|assistants?)\b|\b(?:autonomous|software|LLM) agents?\b|\bagentic\b"
    r"|\bchat ?bots?\b"
    # "an assistant", but not "Home Assistant", "cla-assistant" or a teaching assistant.
    r"|(?<![-/.])(?<!home )(?<!teaching )(?<!research )(?<!personal )(?<!executive )\bassistants?\b"
    r"|\bvibe[- ]?cod(?:e|ed|es|ing)\b|\bprompt[- ]and[- ](?:submit|send|paste|forget)\b"
    # "agent-written", "use agents to contribute", "if a model wrote it".
    r"|\bagent[- ](?:generated|written|authored|produced|assisted)\b"
    r"|\bagents?(?=\s+to\s+(?:contribut|writ|generat|creat|cod|develop|author|submit|open|produc"
    r"|draft|implement))"
    r"|(?:(?<=\ba )|(?<=\ban )|(?<=\bthe )|(?<=\bsome )|(?<=\byour ))(?:language\s+)?models?"
    r"(?=\s+(?:wrote|writes|written|typed|types|generated|generates|produced|produces|created"
    r"|creates|authored|suggested|suggests)\b)"
    r"|(?<=\bwritten by a )model\b)"
)
_AI_RE = re.compile(_AI, re.IGNORECASE)

_MADE = (
    r"(?:generated|written|produced|created|authored|made|assisted|sourced|derived|composed"
    r"|drafted|reviewed|analy[sz]ed|implemented|developed|coded)"
)
# Names of AI tools that are also ordinary words or people. They count only where a tool
# stands: "written by Devin", "if you use Cursor", "code from Grok", "Cursor-generated".
_NAME = (
    r"(?-i:Cursor|Windsurf|Devin|Aider|Cline|Grok|Bard|Kiro|Replit|(?<![Cc]hat[- ])GPT|AIs|Jules"
    r"|Cody|Junie|Perplexity"
    r"|Sonnet|OpenCode|Antigravity|Amazon\s+Q)(?:\s+(?:AI|Agent|IDE|Developer))?\b"
)
_TOOL_BY_NAME = re.compile(
    rf"(?P<front>\b(?:{_MADE}|wrote|completed|suggested|done)\s+(?:\w+\s+){{0,2}}?"
    r"(?:by|with|using|via|in|from)\s+"
    r"|\b(?:use[sd]?|using|ask(?:ed|ing)?|let(?:ting)?|prompt(?:ed|ing)?|via|try|tried|trying)\s+"
    r"|\b(?:code|patch(?:es)?|PRs?|pull\s+requests?|commits?|contributions?|output|suggestions?"
    r"|snippets?|completions?|answers?)\s+(?:\w+\s+)?(?:from|by|of|with)\s+"
    r"|\b(?:tools?|editors?|assistants?|IDEs?|agents?)\s+(?:such\s+as|like|including)\s+"
    rf"|{_AI}(?:\s*[,/]\s*|,?\s+(?:and|or)\s+)){_NAME}"
    # "Devin Nakamura" is a person, a GPT partition is on a disk, and a Cursor has rows.
    r"(?!\s+(?-i:[A-Z][a-z])|\s+(?:partition|disk|header|table|label|volume|drive|object|class"
    r"|instance|type|position|row|pagination|is\s+a\b))"
    # "Cursor and Windsurf are not allowed.", not "a cursor is not allowed to be null"
    rf"|\b{_NAME}(?=(?:\s*(?:,|/|&|and\b|or\b)\s*(?:(?:and|or)\s+)?(?-i:[A-Z])[\w-]*){{0,4}}\s+"
    r"(?:is|are)\s+(?:(?:not|also|both|all|never|no\s+longer)\s+){0,2}(?:allowed|permitted|welcome"
    r"|accepted|fine|ok(?:ay)?|banned|forbidden|prohibited)\s*(?:(?:here|now|too|as\s+well"
    r"|(?:for|in)\s+(?:this|our)\b[^.;]{0,40})\s*)?(?:$|[.,;!)]))"
    # "every line that Cursor wrote", but Devin, Jules and Cody can be people
    rf"|\b(?!Devin|Jules|Cody|Junie){_NAME}(?=\s+(?:wrote|writes|generated|generates|produced|suggested"
    r"|suggests|created|came\s+up\s+with)\b)"
    rf"|\b{_NAME}(?=[- ](?:generated|written|assisted|authored|produced|made)\b"
    r"|\s+(?:PRs?|pull\s+requests?|patch(?:es)?|submissions?|contributions?|output)\b)",
    re.IGNORECASE,
)

# A sentence is about AI as an authoring tool when one of these appears. This
# keeps product talk ("the LLM gateway", "AI models") out of the rules.
_AUTHORING = re.compile(
    r"\b(?:AI|A\.I\.|LLM|ML|machine|computer|bot)[- /](?:generated|assisted|written|authored"
    r"|produced"
    r"|created|aided|powered|based|driven|agents?|made|built|drawn|composed|crafted)\b"
    r"|\b(?:agent|assistant|chatbot|Copilot|ChatGPT|Claude|Gemini|GPT|Codex)[- ]"
    r"(?:generated|assisted|written|authored|produced|created|aided)\b"
    # "a change that came from an assistant", "whatever tool wrote it".
    rf"|\b(?:came|comes|coming|originat\w+)\s+(?:[^.;]{{1,50}}?\s)?(?:from|out\s+of)\s+"
    r"(?:an?\s+|the\s+)?"
    rf"(?:\w+\s+){{0,2}}?{_AI}"
    r"|\b(?:what(?:ever)?|which(?:ever)?|any)\s+tools?\s+(?:\w+\s+)?(?:wrote|writes|generated"
    r"|produced|created|helped)\b"
    rf"|\b{_MADE}\b[^.;]{{0,60}}?\b(?:by|with|using|via|from)\s+(?:\w+\s+){{0,4}}?{_AI}"
    r"|\b(?:use[sd]?|using|usage|help|assistance|aid)\s+(?:of\s+|from\s+)?(?:\w+\s+){0,2}?"
    rf"(?!neural|machine[- ]learning){_AI}"
    rf"|{_AI}\s+(?:tools?|tooling|assistants?|assistance|usage|use|coding|agents?|dumps?|junk|spam"
    r"|contributions?|polic(?:y|ies)|disclosure|output|slop|involvement|content|help|aid|support"
    r"|suggestions?|completions?|autocomplete|answers?|responses?|replies|text|messages)\b"
    # "AI systems are not authorized to generate contributions", "AI contributors"
    rf"|{_AI}\s+(?:(?:systems?|bots?|programs?|services?)\b[^.;]{{0,60}}?"
    r"\b(?:contribut\w*|PRs?|pull\s+requests?|patch(?:es)?|commits?|code)"
    r"|contributors?|authors?|guidelines?|restrictions?|stance)\b"
    # "pull requests opened by autonomous agents"
    r"|\b(?:PRs?|pull\s+requests?|patch(?:es)?|commits?|issues?|contributions?)\s+(?:\w+\s+)?"
    rf"(?:opened|submitted|sent|filed)\s+(?:\w+\s+)?by\s+(?:\w+\s+){{0,2}}?{_AI}"
    # "tools that help you, including Copilot and ChatGPT".
    r"|\b(?:tools?|editors?|assistants?|IDEs?|systems?|services?|programs?)\b[^.;]{0,40}?"
    rf"\b(?:including|such as|like|e\.g\.)\s+(?:\w+\s+){{0,2}}?{_AI}"
    rf"|\b(?:tools?|editors?|assistants?|IDEs?)\b[^.;]{{0,40}}?,\s*(?:\w+\s+){{0,2}}?{_AI}\s+included\b"
    # Generic terms only: "Claude Code" and "Copilot PR summaries" are product names.
    r"|\b(?:AI|LLM|Gen[- ]?AI|generative AI)\s+(?:pull requests?|PRs?|code|patch(?:es)?"
    r"|submissions?)\b"
    rf"|{_AI}.{{0,60}}?\b(?:be\s+)?used\b|{_AI}\s+(?:is|was|were|are|has\s+been)\s+involved\b"
    rf"|{_AI}.{{0,40}}?\bto\s+(?:generate|write|create|produce|draft)\b"
    # "chatbots for writing code".
    rf"|{_AI}\s+(?:\w+\s+){{0,2}}?for\s+(?:writing|generating|creating|producing|drafting|coding"
    r"|developing|implementing|authoring)\b"
    # "an LLM helped", "Claude wrote it". Not "the AI module is written in Rust".
    rf"|{_AI}\s+(?:(?!(?:is|are|was|were|be|been|being)\b)\w+\s+){{0,2}}?"
    r"(?:generat\w+|writes?|wrote|written|produc\w+|creat\w+|author\w+|helped|assisted"
    r"|contributed|typed|types)\b"
    # "Working with a chatbot is fine", "what the AI gave you", "whether you or an AI wrote it"
    rf"|\bwork(?:s|ed|ing)?\s+with\s+(?:(?:an?|any|your|some|the\s+help\s+of)\s+)?(?:\w+\s+)?{_AI}"
    r"(?!\s+(?:\w+\s+)?(?:models?|providers?|APIs?|clients?|SDKs?|teams?|vendors?|compan\w+|experts?|researchers?))"
    rf"|\bwhat(?:ever)?\s+(?:the\s+|an?\s+|your\s+|these\s+)?{_AI}\s+(?:\w+\s+)?(?:(?:gives?|gave|tells?|told|hands?|handed"
    r"|offers?|offered|shows?|showed)\s+(?:to\s+)?(?:you|them|us|people)|suggest\w*|propos\w*|produc\w*)\b"
    rf"|\b(?:you|yourself|human|person|someone)\b[^.;]{{0,60}}?\bor\s+(?:an?\s+|the\s+)?{_AI}\s+(?:did|does|has|had|made)\b"
    # "ask Claude for help", "agents may open PRs", "assistants that you drive".
    rf"|\b(?:ask\w*|consult\w*|prompt\w*|query\w*)\s+(?:an?\s+|the\s+|your\s+)?{_AI}"
    rf"|{_AI}[^.;]{{0,40}}?\b(?:open|submit|send|file|create|make|author|push)\w*\s+(?:\w+\s+)?"
    r"(?:PRs?|pull requests?|patch(?:es)?|commits?|contributions?|merge requests?|MRs?)\b"
    rf"|{_AI}\s+(?:that\s+|which\s+)?(?:you|contributors?|people|authors?)\s+(?:use|drive|run"
    r"|control|operate|prompt|rely on|employ|steer|direct)\b"
    # "write code with AI", "develop it using an assistant".
    r"|\b(?:write|writes|wrote|writing|generate|generating|create|creating|produce|producing|draft"
    r"|drafting|code|coding|develop|developing|implement|implementing)\b[^.;]{0,40}?"
    r"\b(?:with|using|via)\s+"
    rf"(?:the\s+help\s+of\s+)?(?:an?\s+|the\s+)?{_AI}"
    # "code from Copilot", "suggestions from an LLM", "code that you got from a chatbot".
    r"|\b(?:code|patch(?:es)?|changes?|output|suggestions?|snippets?|completions?|content|work|text"
    r"|anything|everything|something|nothing|whatever|stuff)\s+"
    rf"(?:\w+\s+|(?:that\s+|which\s+)?(?:you|they|he|she|someone)\s+(?:\w+\s+){{1,3}}?)?from\s+"
    rf"(?:an?\s+|the\s+)?{_AI}"
    # "Don't just copy what ChatGPT says."
    rf"|\b(?:copy|copying|copied|paste|pasting|pasted)\b[^.;]{{0,40}}?{_AI}"
    # "a pull request that AI touched", "something that Copilot came up with"
    r"|\b(?:PRs?|pull\s+requests?|patch(?:es)?|commits?|code|contributions?|changes?|lines?|something"
    r"|anything|everything|whatever|work|text)\s+(?:that\s+|which\s+)?(?:an?\s+)?"
    rf"{_AI}\s+(?:\w+\s+)?(?:touched|came\s+up\s+with|had\s+a\s+(?:hand|part)\s+in|worked\s+on|suggested"
    r"|proposed|gave|handed|made|changed|edited|did)\b"
    # "Nobody can say who owns the output of a language model."
    r"|\b(?:owns?|owned|owner(?:ship)?|copyright\w*|licen[cs]\w+|legal\w*|rights?)\b[^.;]{0,60}?"
    rf"\boutput\s+of\s+(?:an?\s+)?{_AI}"
    # "Copilot code", but not the product "Claude Code".
    r"|\b(?:Copilot|ChatGPT|Gemini|Codex|GPT)\s+(?:code|patch(?:es)?|submissions?|contributions?)\b"
    r"|\bgenerative (?:AI|tools?|tooling)\b|\bcoding (?:agents?|assistants?)\b"
    r"|\bvibe[- ]?cod\w+|(?<!\bsupported )(?<!\bavailable )(?<!\blocal )\bLLMs\b",
    re.IGNORECASE,
)
# "AI" as a noun of its own: "AI can help you", "be open about AI", "AI has no place in
# this codebase". In "AI players", "the AI" and "LLM provider" it is a part of a program.
_AI_ITSELF = re.compile(
    r"(?<![\w.@/\[-])(?<!\bthe )(?<!\ban )(?<!\bour )(?<!\bthis )(?<!\bits )(?<!\benemy )"
    r"(?<!\bgame )(?<!\bcomputer )(?<!\bopponent )(?-i:AI|ChatGPT)"
    r"(?!\s*(?:and|&|/|,)\s*(?:ML|machine|data|deep|robotics|analytics|HPC)\b)"
    r"(?=\s*(?:$|[.,;:!?)])|\s+(?:is|are|was|were|has|have|had|can|could|may|might|must|should|will"
    r"|would|does|do|did|to|for|in|on|at|or|and|with|when|if|because|as|makes?|made|helps?"
    r"|contributes?|tends?|often|sometimes|only|here|itself|alone|too|not|out|yet|anyway|unless"
    r"|before|after|without|by|from)\b)",
    re.IGNORECASE,
)
_WHO_OR_WHAT = re.compile(
    r"\b(?:you\w*|we|us|our|contribut\w+|PRs?|MRs?|pull\s+requests?|patch(?:es)?|submi\w+"
    r"|commit\w*|code|codebase|maintainers?|reviewers?|authors?|developers?|people|project"
    r"|repo\w*|please|tools?)\b",
    re.IGNORECASE,
)
# Words about contributing. Beside an AI tool ("we close the output of a language model",
# "keep ChatGPT away from this codebase") they make a sentence one about AI use.
_CONTRIBUTING_TALK = re.compile(
    r"\b(?:contribut\w+|pull\s+requests?|PRs?|MRs?|merge\s+requests?|patch(?:es)?|submi(?:t|ts|tted"
    r"|tting|ssions?)|commit(?:s|ted|ting)?|co-?author\w*|merg(?:e|ed|ing)|this\s+(?:project|repo\w*"
    r"|code\s?base)|send\s+(?:it|us|them|in|your)|your\s+(?:\w+\s+)?(?:code|work|changes?|text)"
    r"|our\s+(?:inbox|queue|tracker|time|reviewers?|maintainers?)|reviewers?|maintainers?"
    r"|(?:we|I)\s+(?:\w+\s+)?(?:close|accept|reject|review|look\s+at|take|want|welcome|ask|expect))\b",
    re.IGNORECASE,
)
# The AI term names a part of a program or the thing that is worked on: "the LLM server",
# "a new language model", "support for Gemini", "the Claude client".
_PART_AFTER = re.compile(
    r"[- ](?:\w+\s+)?(?:providers?|models?|APIs?|clients?|SDKs?|integrations?|backends?|modules?"
    r"|support|endpoints?|responses?|calls?|prompts?|adapters?|gateways?|plug-?ins?|extensions?"
    r"|features?|services?|servers?|keys?|tokens?|engines?|players?|opponents?|enem(?:y|ies)|units?"
    r"|behaviou?rs?|nodes?|layers?|weights?|inference|training|apps?|applications?|products?"
    r"|platforms?|frameworks?|librar(?:y|ies)|settings?|config\w*|panels?|sidebar|buttons?|windows?"
    r"|traffic|sessions?|memory|pipelines?|eval\w*|benchmarks?|datasets?|runtime|cache|zoo|themes?"
    r"|studio|workspace|docs|documentation|tests?|tokeni[sz]ers?|loaders?|lists?|names?|versions?)\b",
    re.IGNORECASE,
)
_PART_BEFORE = re.compile(
    r"\b(?:the|our|this|its|each|every|which|new|more|another|additional|custom|local|supported"
    r"|different|underlying|own|enemy|computer|game|opponent|same|current|default|that|for"
    r"|(?:add|implement|support|integrat|train|load|host|serv|run|deploy|evaluat|benchmark|port"
    r"|configur|regist|contribut|detect|download|crash)\w*(?:\s+(?:an?|any|some|more))?)\s+$"
    r"|\b(?:list|names?|versions?|weights|zoo|set|number|kind|type|copy|log|bugs?)\s+(?:of|in)\s+(?:an?\s+)?$",
    re.IGNORECASE,
)


def _contribution_place(plain: str) -> bool:
    """True when the tag goes on a pull request, a commit or a patch, not on an issue about AI."""
    return bool(
        re.search(
            r"\b(?:pull\s+requests?|PRs?|merge\s+requests?|MRs?|commits?|patch(?:es)?|contributions?|changes?"
            r"|submissions?)\b|\b(?:your|the)\s+(?:title|subject\s+line)\b",
            plain,
            re.IGNORECASE,
        )
    ) and not re.search(
        r"\b(?:issues?|bugs?|tickets?|reports?)\s+(?:about|on|in|for|with)\b", plain, re.IGNORECASE
    )


def _contribution_talk(plain: str) -> bool:
    """True when a sentence names an AI tool as a tool and speaks of contributing."""
    if not _CONTRIBUTING_TALK.search(plain):
        return False
    # "AI" alone is left to _AI_ITSELF: "AI personalities" and "AI levels" are in a game.
    return any(
        term[0].upper() != "AI"
        and not _PART_AFTER.match(plain, term.end())
        and not _PART_BEFORE.search(plain, max(0, term.start() - 40), term.start())
        for term in _AI_RE.finditer(plain)
    )


# Talk about the project's stance on an AI tool: "we have mixed views about
# Copilot", "the maintainers disagree on whether ChatGPT code can be merged".
_POLICY_TALK = re.compile(
    r"\b(?:views?|opinions?|stance|position|decision|debate|consensus|rules?|polic(?:y|ies)"
    r"|guidelines?|guidance|statements?)\s+(?:\w+\s+){0,2}?"
    r"(?:about|on|regarding|towards?|concerning|around|against|for)\s+(?:the\s+use\s+of\s+|using\s+)?"
    rf"{_AI}(?!\s+(?:\w+\s+)?(?:models?|providers?|integrations?|backends?|features?|modules?|apps?))"
    # "AI: see the website", "ChatGPT and Copilot - please ask first"
    rf"|^\W*(?!(?:Codex|Gemini|Claude)\s*:){_AI}(?:(?:\s*[,/&]\s*|\s+(?:and|or)\s+){_AI}){{0,3}}"
    r"\s*(?::|\?|\s[-–—]\s)"
    r"|\b(?:disagree\w*|debat\w+|undecided|unsure|divided|split)\s+(?:\w+\s+){0,2}?"
    rf"(?:about|on|over|whether)\b[^.;]{{0,60}}?{_AI}"
    rf"|\bno-(?:\w+-){{0,2}}?{_AI}\s+(?:policy|rule|stance|zone|project|repository|repo|codebase)\b"
    rf"|{_AI}[- ]free\s+(?:repository|repo|project|zone|codebase)\b"
    # "AI co-author trailers", "do not list Claude as a co-author", "AI attribution"
    rf"|{_AI}[^.;]{{0,30}}?\b(?:co-?author(?:s|ship|ed-by)?|attributions?|trailers?|footers?)\b"
    rf"|\b(?:co-?author(?:s|ship|ed-by)?|attributions?|credit\w*)\b[^.;]{{0,30}}?{_AI}",
    re.IGNORECASE,
)

# What a person does with AI output before sending it, in the words that projects use.
_WENT_OVER = (
    r"(?:(?:go|goes|going|gone|went)\s+(?:through|over)"
    r"|(?:walk|step|talk|guide)(?:e?d|ped|ing|ping|s)?\s+(?:(?:us|me|you|someone|somebody|reviewers?|the\s+\w+)\s+)?through"
    r"|answer(?:s|ed|ing)?\s+(?:(?:any|all|our|your|the|every|follow-?up|reviewers?['’]?)\s+){0,2}questions?"
    r"|look(?:ed|ing|s)?\s+(?:at|over|through|into)|inspect(?:ed|ing|s)?|examin(?:e|ed|es|ing)"
    r"|vet(?:ted|ting|s)?|stud(?:y|ied|ies)|double-?check\w*|proof-?read"
    r"|know(?:s|n|ing)?\s+(?:how|what|why|exactly|every|each)|defend(?:s|ed|ing)?"
    r"|justif(?:y|ies|ied|ying)|answer(?:s|ing|able)?\s+for|stand(?:s|ing)?\s+behind|stood\s+behind"
    r"|could\s+(?:\w+\s+)?have\s+(?:written|done|made)|able\s+to\s+(?:write|have\s+written))"
)
_LOOKS_THROUGH = (
    r"(?:(?:go|goes|going|gone|went)\s+(?:through|over)|look(?:ed|ing|s)?\s+(?:at|over|through|into)|inspect(?:ed|ing|s)?"
    r"|examin(?:e|ed|es|ing)|vet(?:ted|ting|s)?|stud(?:y|ied|ies)|double-?check\w*|proof-?read)"
)
# AI output that nobody has checked: "unread", "without reading it", "code you have never
# looked at", "nobody has read".
_CHECKED = (
    r"(?:review(?:ed|ing)?|read(?:ing)?|understood|understand(?:ing)?|test(?:ed|ing)?|check(?:ed|ing)?"
    rf"|verif(?:y|ied|ying)|validat(?:ed|ing)|explain(?:ed)?|run|tried|open(?:ed)?|{_WENT_OVER})"
)
_UNCHECKED = (
    r"(?:\b(?:unread|unreviewed|unverified|untested|unchecked|unvetted|blindly|unedited)\b"
    rf"|\bwithout\s+(?:(?:even|ever|first|actually|having|really|properly)\s+){{0,3}}{_CHECKED}\b"
    r"|\b(?:you|they|he|she|people|contributors?|authors?|submitters?|senders?|owners?)\s+(?:(?:have|has|had|did|do|does)\s+)?(?:not|never"
    r"|cannot)\s+(?:(?:even|ever|yet|really|fully|actually|bothered\s+to|able\s+to)\s+){0,2}"
    rf"{_CHECKED}\b"
    r"|\b(?:you|they|he|she|people|contributors?|authors?|submitters?|senders?|owners?)\s+(?:haven|hasn|hadn|didn|don|doesn|can)['’]?t\s+"
    rf"(?:(?:even|ever|yet|really|fully|actually|bothered\s+to|able\s+to)\s+){{0,2}}{_CHECKED}\b"
    r"|\b(?:nobody|no\s+one|no\s+human|no\s+person|none\s+of\s+(?:us|you))\s+(?:(?:has|have|had|ever|even"
    rf"|bothered\s+to)\s+){{0,3}}{_CHECKED}\b)"
)

# What a condition is about. "You state which tool you used" is disclosure and "you state
# your reasons" is not. "You tested it" is review and "the tests pass" is not.
_AI_USED = (
    rf"(?:(?:(?:the|your|any|all|every|each|which|what|such|that|its)\s+)?(?:[\w-]+\s+){{0,2}}?(?:{_AI}"
    r"|(?:tools?|models?|assistants?|agents?|usage|involvement|assistance|prompts?|use)\b(?!\s+cases?\b))"
    r"|(?:it|this|them|these|so|as\s+such|accordingly|where|whether|what\s+(?:was|is|you|it)|which\s+(?:parts?|lines?|one)"
    r"|how\s+(?:much|you)|the\s+(?:source|origin))\b"
    r"|that\b(?=\s*(?:$|[.,;)]|in\b|when\b|clearly\b)|[^.;,]{0,60}?(?:generated|used|assist|tool|model)))"
)
_STATED = (
    r"(?:stated|mentioned|noted|indicated|specified|named|marked|label+ed|tagged|flagged|credited|acknowledged"
    r"|documented|identified|announced|listed|declared|disclosed|attributed|reported)"
    r"(?!\s+(?:as\s+(?:ready|draft|done|complete|wip|approved|good|a?\s*bug|breaking)|for\s+review|ready|approved))"
)
_DISCLOSED = (
    r"(?:\b(?:(?:un)?disclos\w+|undeclared|unlabel+ed|unmarked|unattributed|label+ing"
    r"|declar(?:e|es|ed|ing|ation|ations)\b(?!\s+(?:dependenc|variab|type))|transparen\w+"
    r"|attribut(?:e|es|ed|ing|ion)\b|(?:open|honest|clear|candid|upfront)\s+about\b(?!\s+(?:the\s+)?(?:licen|motiv|reason"
    r"|limit|risk|goal|scope))|own(?:s|ed|ing)?\s+up|admit\w*|sa(?:y|ys|ying|id)\s+(?:so|which|where|whether|that|how"
    r"\s+much)|let(?:s|ting)?\s+(?:us|me|the\s+maintainers|reviewers)\s+know"
    r"|(?:tell|tells|told|telling)\s+(?:us|me|the\s+(?:maintainers?|reviewers?)|reviewers?|everyone)\b"
    r"(?!\s+(?:how\s+(?:it|they|this|that|the)|why|what\s+(?:it|they|this|the|your)\b"
    r"|about\s+(?:the|your)\s+(?:issue|problem|bug|plan|idea|change)))"
    r"|(?:we|I|maintainers|reviewers)\s+(?:are|am|were|get)\s+(?:told|informed|notified|made\s+aware)"
    r"|(?:label|mark|tag|flag)(?:s|l?ed|g?ed|l?ing|g?ing)?\s+(?:the|your|any|each|every|such)\s+(?:\w+\s+)?(?:PRs?"
    r"|pull\s+requests?|commits?|code|changes?|patch(?:es)?|contributions?|submissions?|parts?|lines?|sections?)"
    rf"\s+(?:accordingly|appropriately|clearly|as\s+(?:such|generated|assisted|{_AI})|with)"
    r"|(?:hid(?:e|es|ing|den)|conceal\w*)|keep(?:s|ing)?\s+(?:(?:it|that|this)\s+)?(?:quiet|silent|secret"
    r"|to\s+yourself))\b"
    r"|\b(?:stat(?:e|es|ing)|mention(?:s|ing)?|not(?:e|es|ing)|indicat(?:e|es|ing)|specify(?:ing)?|specifies"
    r"|nam(?:e|es|ing)|mark(?:s|ing)?|label(?:s|l?ing)?|tag(?:s|ging)?|flag(?:s|ging)?|credit(?:s|ing)?"
    r"|acknowledg(?:e|es|ing)|document(?:s|ing)?|identif(?:y|ies|ying)|announc(?:e|es|ing)|list(?:s|ing)?"
    rf"|report(?:s|ing)?|point(?:s|ing)?\s+out|highlight(?:s|ing)?|cit(?:e|es|ing))\s+(?:\w+ly\s+)?{_AI_USED}"
    # "it is marked", "the AI-generated parts are labelled", "if clearly marked"
    r"|\b(?:it|this|they|these|which|that|use|usage|tools?|models?|code|parts?|changes?|PRs?|pull\s+requests?"
    r"|contributions?|patch(?:es)?|commits?|submissions?|work|content|involvement|assistance|text|lines?|sections?"
    rf"|{_AI})\s+(?:(?:is|are|was|were|has|have|had|been|gets?|must|should|be|not|properly|also|always|\w+ly)\s+){{1,4}}{_STATED}"
    rf"|(?:^|\b(?:if|when|once|unless|where|until|not|never|being|without|only|clearly|properly|appropriately)\s)\s*"
    rf"(?:(?:not|\w+ly)\s+){{0,2}}{_STATED}"
    # "you add an Assisted-by line", "with a label", "without a note"
    r"|\b(?:add(?:s|ed|ing)?|includ(?:e|es|ed|ing)|put(?:s|ting)?|leav(?:e|es|ing)|left|us(?:e|es|ed|ing)|attach\w*"
    r"|appl(?:y|ies|ied|ying)|set(?:s|ting)?|carr(?:y|ies|ied|ying)|contain\w*|has|have|having|with|without|there\s+is)"
    r"\s+(?:(?:an?|the|any|its|your|our|proper|clear|such)\s+){0,2}(?:[\w`'\"-]+\s+){0,2}?"
    r"(?:label|tag|trailer|note|notice|disclaimer|credit|acknowledge?ment|attribution|mention|footer|marker"
    r"|(?<=by )line|AI[- ]statement)s?\b(?!\s+(?:on|about|for|explaining|describing)\s+(?:the\s+"
    r"|your\s+)?(?:licen|motiv"
    r"|reason|change|bug|design|why)))"
)
_THE_WORK = (
    r"(?:(?:this|these|those)\b(?=\s*(?:$|[.,;:!?)]|(?:before|first|yourself|yourselves|and|or|by|line|in|with|on|again|twice"
    r"|when|if|until|as|so|through|for|to|well|properly|\w+ly)\b))"
    r"|(?:it|them|all\s+of\s+it|everything|anything|every\s+\w+|each\s+(?:line|change|part"
    r"|commit|word|suggestion)|what(?:ever)?\s+(?:you|it|they|the|has|is|was|comes?|every|each|your|their|this|that|these|those|all|any|an?|AI)"
    r"|(?:how|why)\s+(?:it|they|the|your|every|each|their|this)|(?:the\s+|its\s+)?(?:correctness|accuracy)"
    r"|(?:your|the|all)\s+(?:[\w-]+\s+){0,2}?(?:choices|decisions|reasoning))\b|that\s+(?:it|they|everything|every\s+\w+|(?:your|the)\s+(?:\w+\s+)?(?:code|output|results?"
    r"|changes?|patch(?:es)?|contributions?|work|solution|submissions?|PRs?|(?:pull\s+)?requests?|commits?|tests?|fix))\b"
    r"|that\b(?=\s*(?:$|[.,;)]))"
    r"|(?:the|your|all|any|its|their|such|this|that|every)\s+(?:(?!(?:maintainers?|project|licen\w+)\b)[\w'’-]+\s+){0,3}?"
    r"(?:code|output|results?|changes?|patch(?:es)?|diff|contributions?|submissions?|PRs?|pull\s+requests?|commits?"
    r"|work|content|text|suggestions?|parts?|lines?|solution|implementation|logic)\b(?!\s+(?:of\s+conduct|style"
    r"|guid\w+|rules|polic\w+|standards?|owners?|template|checklist|process))"
    r"|(?:code|output|changes?|patch(?:es)?|contributions?|submissions?|pull\s+requests?|PRs?|work|text|content)\s+"
    rf"(?:(?:that|which|you)\s+)?(?:[\w'’-]+\s+){{0,4}}?{_AI}"
    rf"|(?:(?:the|your|any|all)\s+)?{_AI}(?![- ]?(?:polic|guid|rules|section|statement|page"
    r"|document|template"
    r"|checklist|FAQ)))"
)
_BY_AUTHOR = (
    r"(?!\s+by\s+(?:the\s+|an?\s+|our\s+|one\s+of\s+the\s+)?(?:\w+\s+)?(?:maintainers?|core|team"
    r"|committers?|mentors?|reviewers?|CI\b))"
)
# "Go through the checklist" and "look at the open issues" are no review of the work.
_WENT_OVER_WORK = (
    rf"(?:{_LOOKS_THROUGH}\b(?=\s+(?:\w+ly\s+)?{_THE_WORK}|\s*(?:$|[.,;)]))"
    rf"|(?!{_LOOKS_THROUGH}\b){_WENT_OVER})"
)
_REVIEWED = (
    r"(?:\b(?:re-?)?(?:review|understand|understood|test|verif|validat|check|read|inspect|explain|edit|proofread|examin"
    r"|vet|audit|defend|justif|debug|stud)(?:y|i?es|s|e|ed|i?ed|ted|ting|ing|ying)?\s+"
    rf"(?:(?:\w+ly|and|through|over|or|about)\s+(?:\w+(?:ed|ing|e|d)?\s+)?){{0,2}}{_THE_WORK}"
    r"|\bpersonally\s+(?:review|verif|check|test|read|validat|confirm)\w*"
    r"|\byou\s+(?:have\s+)?(?:\w+ly\s+)?(?:verified|tested|checked)\s+(?:solves?|works?|fix(?:es)?|does|do)\b"
    rf"|\b(?:{_WENT_OVER_WORK}|responsib\w+|accountab\w+|ownership|own\s+(?:it|the|them|your|every|all)"
    r"|vouch\w*|stand(?:s|ing)?\s+behind|by\s+hand|manually|in\s+the\s+loop"
    r"|answer(?:s|ing)?\s+(?:for|(?:any\s+|all\s+|our\s+)?questions?)|able\s+to\s+(?:explain|defend|justify|answer|discuss)"
    r"|know(?:s|ing)?\s+(?:what|how|why)\s+(?:it|they|every|the\s+code|each|you)|run\s+(?:it|them|the\s+code)"
    r"|ran\s+(?:it|them)|would\s+have\s+written)\b"
    # "if reviewed", "once it has been tested", "unless understood"
    r"|\b(?:reviewed|tested|verified|validated|checked|read|understood|edited|proofread|vetted|inspected|audited"
    rf"|examined)\b(?=\s*(?:$|[.,;)]|by\b|and\b|or\b|first\b|before\b|beforehand\b|in\s+(?:full|detail)|\w+ly\b"
    rf"|for\s+(?:correctness|accuracy|quality|errors|bugs|mistakes)\b)){_BY_AUTHOR}"
    # "that you do not understand", "which nobody has read"
    r"|\b(?:you|they|one|author|contributors?|nobody|no\s+one)\s+(?:(?:\w+|\w+n['’]t)\s+){0,4}?(?:understand|understood"
    r"|explain|defend|justify|review(?:ed)?|read|test(?:ed)?|check(?:ed)?|verif(?:y|ied))\b"
    r"(?=\s*(?:$|[.,;)]|and\b|or\b|before\b|yourself\b|fully\b|in\s+(?:full|detail)))"
    # "a human checks it", "human oversight", "careful review", "without understanding"
    r"|\b(?:humans?|persons?|people|someone|somebody|anyone|nobody|author|contributor|submitter)\s+(?:\w+\s+){0,3}?(?:review"
    r"|check|read|test|verif|understand|understood|sign|tak|look|stand|own|vouch|edit|approv|involv|responsib"
    r"|accountab|supervis|oversee|oversaw|validat|vet|in\s+the\s+loop|behind)\w*"
    r"|\bhumans?\b(?!-)|\b(?<!maintainer )(?<!team )(?<!peer )(?<!for )(?<!security )"
    # "Expect a slower review", "it needs a second review"
    r"(?<!slower )(?<!longer )(?<!stricter )(?<!second )"
    r"(?<!extra )(?<!additional )(?<!closer )(?<!tougher )"
    r"(?:self-)?(?:review|oversight|supervision|verification|validation|understanding|testing|scrutiny|proofreading"
    r"|judge?ment|thought|thinking|involvement|inspection|reading|checking|editing|edits)\b"
    r"(?!\s+(?:from|by)\s+(?:the\s+|an?\s+|our\s+)?(?:\w+\s+)?(?:maintainers?|core|team|committers?|mentors?|reviewers?)\b)"
    r"(?!\s+(?:the|an?|our|your|this|these|those|each|every|all|any|other|others['’]?|open|existing)\s+\w)"
    r"(?!\s+(?:process|period|queue|guidelines?|plan|board|team)\b))"
)
# Somebody on the project's side looks at it: that is approval and not the author's review.
_PROJECT_REVIEWS = re.compile(
    r"\b(?:maintainers?|core\s+(?:team|developers?|members?)|committers?|mentors?|reviewers?|we|team|owners?|CI)\s+"
    r"(?:(?:has|have|had|can|will|must|first|already|also|also\s+)\s+){0,3}(?:review|approv|accept|check|test|agree|sign|verif"
    r"|confirm|look|read|understand|decid|want|ask|request)\w*"
    r"|\b(?:reviewed|approved|checked|accepted|tested|verified|confirmed)\s+by\s+(?:the\s+|an?\s+|our\s+|one\s+of\s+the\s+)?"
    r"(?:\w+\s+)?(?:maintainers?|core|team|committers?|mentors?|reviewers?|CI)\b",
    re.IGNORECASE,
)
_IS_DISCLOSED = re.compile(_DISCLOSED, re.IGNORECASE)
_IS_REVIEWED_BY_AUTHOR = re.compile(_REVIEWED, re.IGNORECASE)


# "Not accepted unless disclosed", "never merged without a human review": what is missing.
_MISSING = re.compile(
    r"\b(?:unless|without|until|except\s+(?:when|if|where)|if\s+(?:it\s+is\s+|they\s+are\s+)?not"
    # "with no disclosure", "lacking a label", "that do not say so", "whose author did not tell us"
    r"|with\s+no|lack(?:s|ing)?|missing|omit(?:s|ting)?"
    r"|(?:that|which|who|whose\s+(?:\w+\s+)?(?:authors?|descriptions?|messages?|submitters?|contributors?))\s+"
    r"(?:(?:do|does|did|is|are|was|were|has|have|had)(?:\s+(?:not|no)|n['’]t)|(?:carr(?:y|ies)|contains?|shows?"
    r"|includes?)\s+no|leaves?\s+(?:out|off))"
    r"|not(?=\s+(?:\w+ly\s+)?(?:label+ed|disclosed|declared|marked|tagged|flagged|identified|attributed)\b))\b:?"
    r"(?:(?!,\s+(?:and|so|as|or|but|because|since)\s|(?<!\bsay)(?<!\bsaying)(?<!\bdo)(?<!\bdoing)\sso\s"
    r"|\s(?:because|since)\s)[^.;:]){1,140}",
    re.IGNORECASE,
)


def _missing(text: str, begin: int = 0, end: int | None = None) -> str | None:
    """What "unless ..." or "without ..." asks for: DISCLOSURE, REVIEW or None."""
    asked = {
        _about(m[0]) for m in _MISSING.finditer(text, begin, len(text) if end is None else end)
    }
    return DISCLOSURE if DISCLOSURE in asked else REVIEW if REVIEW in asked else None


def _about(condition: str) -> str | None:
    """DISCLOSURE or REVIEW when a condition asks for that, and None for any other one."""
    if _ISSUE_LABEL.search(condition):
        return None
    if _IS_DISCLOSED.search(condition):
        return DISCLOSURE
    if _PROJECT_REVIEWS.search(condition):
        return None
    return REVIEW if _IS_REVIEWED_BY_AUTHOR.search(condition) else None


# A ban sentence with one of these is a rule about missing human involvement,
# not about AI use as such. Clause qualifiers apply anywhere in the sentence.
_CLAUSE_QUALIFIER = re.compile(
    r"\b(?:blindly|autonomously|automatically"
    r"|(?:do not|don't|cannot|can't|not) (?:\w+ )?(?:understand|explain)"
    r"|(?:haven't|have not|hasn't|has not|not) (?:been )?(?:\w+ )?"
    r"(?:reviewed|understood|verified|tested|read|checked))\b",
    re.IGNORECASE,
)
# Any other condition: "unless a maintainer asked for it", "without a linked issue".
_OTHER_CONDITION = re.compile(
    r"\bunless\b|\bwithout (?!(?:any )?(?:exceptions?|recourse|warning|notice|further|appeal"
    r"|discussion|comment|explanation|question)\b)",
    re.IGNORECASE,
)
# Adjective qualifiers count only next to the first AI term of the sentence, so
# "contributions from generative AI, including autonomous agents" stays a ban.
_NEAR_QUALIFIER = re.compile(
    r"\b(?:fully|purely|solely|wholly|exclusively|entirely|completely"
    r"|automated|autonomous(?:ly)?|unsupervised|unattended|unreviewed|unverified|untested"
    r"|unedited|unvetted|unchecked|unread|unexamined|unmodified|unsolicited|raw|pure|verbatim"
    r"|mass|bulk"
    # "AI spam", not "use AI to spam the tracker"
    r"|drive-by|low[- ]quality|low[- ]effort|one[- ]?shot(?:s|ted)?|slop|(?<!\bto )spam|directly"
    # "AI bots", but not "bots or AI assistants".
    r"|(?:(?<=\bAI )|(?<=\bLLM )|(?<=\bGPT ))bots?|(?:(?<=\bAI[- ])|(?<=\bLLM[- ]))only"
    r"|agent[- ](?:generated|written|authored|produced)"
    r"|agents?(?=\s+to\s+(?:submit|open|create|file|send|post)))\b",
    re.IGNORECASE,
)
# "large amounts of AI-generated content": a limit on how much, not a ban.
# The review is missing: "patches that nobody has looked at".
# "Do not just paste what ChatGPT says" asks for more than that, and is no ban.
_NOT_JUST = re.compile(
    r"\b(?:not|never|cannot)\s+(?:\w+\s+)?(?:just|simply|merely)\s+(?!(?:do|don|not|never)\b)\w"
    r"|n['’]t\s+(?:\w+\s+)?(?:just|simply|merely)\s+(?!(?:do|don|not|never)\b)\w",
    re.IGNORECASE,
)
_REVIEW_MISSING = re.compile(
    r"\b(?:nobody|no one|no human|no person|none of us)\b[^.;]{0,40}?\b(?:has\s+|have\s+)?"
    rf"(?:looked|read|reviewed|checked|tested|verified|understood|understands)\b|{_UNCHECKED}",
    re.IGNORECASE,
)
_QUANTITY = (
    r"(?:substantially|significantly|extensively|heavily|wholesale|primarily|mostly|largely"
    r"|predominantly|mainly|chiefly|principally|overwhelmingly|for\s+the\s+most\s+part)"
)
# How much of the work is by AI, read up to the AI term: "mostly AI-generated", "written largely
# by an LLM", "that rely heavily on AI tools".
_MOSTLY_BY_AI = re.compile(
    rf"\b{_QUANTITY}(?!,\s+(?!or\b|and\b))(?:[\s,/-]+(?:or|and|\w+ly|{_MADE}|an?|the|any|some|other|various|such|generative|modern"
    r"|autonomous|agentic|external|by|with|of|from|on|upon|using|via|through|in|to|rel(?:y|ies|ied|ying)"
    r"|depend(?:s|ed|ent|ing)?|based|built|consist(?:s|ed|ing)?|comprised|defer(?:s|red|ring)?|use[sd]?|driven"
    r"|done|copied|pasted|taken|work|outputs?|products?|results?|help|aid|assistance))*[\s(\[\"'`]*$",
    re.IGNORECASE,
)
_QUANTITY_BEFORE = re.compile(rf"\b{_QUANTITY}\b(?!.*,\s)", re.IGNORECASE)
# "We mostly close AI-generated pull requests" says what usually happens.
_RULE_COMES_NEXT = re.compile(
    r"\s+(?:(?:will|would|shall|do|does|also|\w+ly)\s+){0,2}(?:not|never|don['’]t|won['’]t|cannot|can['’]t|close"
    r"|reject|refuse|decline|ban|forbid|prohibit|disallow|outlaw|block|delete|remove|revert|avoid"
    r"|ignore|discard|dismiss|throw\s+(?:away|out)|turn\s+(?:away|down|back)|send\s+back|say\s+no)\b",
    re.IGNORECASE,
)
_SIZE_BEFORE = re.compile(
    r"\b(?:large|huge|massive|excessive|big|substantial|significant|extensive|heavy)\b",
    re.IGNORECASE,
)
_QUALIFIER_BEFORE = 45
# Vibe coding means taking AI output without reading it. As the first AI term of a
# ban sentence it is the qualifier itself.
_VIBE = re.compile(r"vibe[- ]?cod|prompt[- ]and[- ]", re.IGNORECASE)
_QUALIFIER_AFTER = 30
# What follows one of these is an example, not a qualifier of the rule.
_ENUMERATION = re.compile(r"\b(?:including|includes?|such as|like|e\.g|i\.e)\b|\(", re.IGNORECASE)
# "from a chatbot, from an editor plug-in or from an autonomous agent" lists tools.
_NEXT_IN_LIST = re.compile(
    r"(?:,|\b(?:or|and)\b)\s+(?:(?:from|by|with|of|through)\s+)?(?:an?|any|some|your|other)\s+",
    re.IGNORECASE,
)

_LISTED = re.compile(rf"{_NEXT_IN_LIST.pattern}$", re.IGNORECASE)

# What a ban sentence is about. A ban that names only written communication is
# a rule about the contributor's own words, not about code.
_OWN_WORDS = re.compile(r"\b(?:your|their|his|her|my)\s+own\s+(?:words|voice)\b", re.IGNORECASE)
_CODE_OBJECT = re.compile(
    r"\b(?:code|contributions?|pull requests?|PRs?|patch(?:es)?|commits?|changes?|submissions?"
    r"|implementations?)\b",
    re.IGNORECASE,
)
_TEXT_OBJECT = re.compile(
    r"\b(?:comments?|repl(?:y|ies)|messages?|descriptions?|discussions?|issues?"
    # "a review", not "review AI output" or "review your code"
    rf"|reviews?(?!\s+(?:{_AI}|(?:the|your|all|every|each|any|it|them|this|that|what|everything|code)\b))"
    r"|prose|communications?|conversations?|titles?|responses?|answers?|text"
    r"|templates?|reports?|proposals?|summar(?:y|ies)|chats?|chat logs?|transcripts?"
    r"|quote blocks?|commentary|(?:your|their|our|these|those|such|all) posts"
    r"|feature requests?|tickets?|(?:issue |bug )?tracker|chat ?rooms?"
    r"|post(?:s|ed|ing)?\s+(?:anything|something|content)|anything\s+(?:you|they)\s+post)\b",
    re.IGNORECASE,
)
# Speaking for the contributor is about their own words, whatever else is named.
_SPEECH = re.compile(
    r"\b(?:speak(?:ing|s)?\s+(?:for|on behalf of)"
    r"|(?:talk(?:ing|s)?|respond(?:ing|s)?|repl(?:y|ying|ies)|communicat\w+|interact\w*"
    r"|convers\w+)\s+(?:to|with))\b",
    re.IGNORECASE,
)
_PLACE = r"(?:issues?|pull[- ]requests?|PRs?|MRs?|merge requests?|discussions?|threads?|commits?)"
_PLACES = rf"{_PLACE}(?:\s*(?:,|/|or|and)\s*{_PLACE})*"
_TEXT_NOUN = (
    r"(?:comments?|repl(?:y|ies)|messages?|descriptions?|titles?|text|responses?"
    r"|summar(?:y|ies)|bod(?:y|ies)|templates?)"
)
# "comments on issues or PRs" and "PR descriptions" name written text. The place
# is taken out before the sentence is checked for a code object.
_TEXT_AT_PLACE = re.compile(
    rf"\b({_TEXT_NOUN})\s+(?:on|in|to|of|for)\s+(?:(?:the|your|our|any|an?|their|its|other"
    r"|someone's|others'|other\s+(?:people|contributors|users)['’]s?)\s+)?"
    rf"{_PLACES}"
    rf"|\b{_PLACES}\s+({_TEXT_NOUN})\b",
    re.IGNORECASE,
)
# "AI-generated text" and "LLM-written comments" name the restricted thing itself.
_AI_TEXT = re.compile(
    rf"{_AI}[- ]?(?:generated|written|authored|produced|created)\s+"
    r"(?:text|comments?|descriptions?|responses?|repl(?:y|ies)|messages?|prose|issues?"
    r"|reviews?|answers?|summar(?:y|ies))\b",
    re.IGNORECASE,
)
# A product name that would read as a code object.
_PRODUCT_NAME = re.compile(r"\b(?:Claude|Copilot|Gemini|Cursor|Codex) Code\b", re.IGNORECASE)
_AND_MORE = re.compile(r"\s*(?:,|/|&|or\b|and\b)")
# "You will be banned" is a penalty for some behaviour. It bans AI use only when
# that behaviour is plainly "if you use AI".
_PERSON_PENALTY = re.compile(
    r"\b(?:you|your account|they|accounts?|users?|contributors?|authors?|offenders?"
    r"|submitters?|people|anyone|those)\s+(?:(?:who|that)\s+[^.;]{0,80}?\s+)?"
    r"(?:will|may|can|might|could|would|shall)\s+(?:\w+\s+){0,2}?be\s+(?:\w+\s+)?"
    r"(?:banned|blocked)\b",
    re.IGNORECASE,
)
_PLAIN_USE = re.compile(
    # "Anyone who submits AI-generated pull requests", not "who repeatedly submits"
    r"\b(?:if you|who|that)\s+(?:(?!repeat|often|constant|keep|continu|regular)\w+\s+)?"
    r"(?:uses?|submits?|sends?|opens?|posts?|contributes?|creates?|files?)\s+(?:us\s+)?"
    rf"(?:an?\s+|any\s+)?{_AI}",
    re.IGNORECASE,
)
# "... is prohibited for:" ends where its scope begins, so the scope is not known.
_SCOPE_FOLLOWS = re.compile(r"\b(?:for|when|in|on|if|where|except)\s*:\s*$", re.IGNORECASE)
# Restrictions that are always about one narrow thing.
_ALWAYS_NARROW = re.compile(
    r"\b(?:co-?authors?|co-?authorship|co-authored-by|(?:as|a)\s+co-?author|trailers?"
    r"|commit authors?|footers?|attributions?"
    r"|links? to"
    r"|good first issues?|first[- ]timers?[- ]only|E-easy"
    r"|(?:first[- ]time|new|novice)\s+contributors?|newcomers?|first[- ]timers?"
    r"|(?:issues?|tasks?|tickets?) (?:labell?ed|tagged|marked))\b",
    re.IGNORECASE,
)
# Narrow unless the sentence also names code or contributions in general.
_NARROW_OBJECT = re.compile(
    r"\b(?:media|images?|artwork|art|videos?|audio|diagrams?|logos?|icons?|assets?"
    r"|illustrations?|pictures?|photos?|photographs?|graphics|drawings?|mock-?ups?|sprites?"
    r"|textures?|animations?|music|sounds?|voice-?overs?|thumbnails?|avatars?"
    r"|explanations?|translations?|screenshots?)\b",
    re.IGNORECASE,
)
# Every scan for a closing mark is bounded, so that a long line with many "(",
# "[" or "<" and no closing mark is not read to its end once for each of them.
_PARENTHETICAL = re.compile(r"\([^)]{0,500}\)")
# What starts a phrase that can limit a rule.
_ADDS = (
    r"(?:(?:but|and|also|or|mainly|mostly|largely|partly|partially|chiefly|primarily|even|just|not|at\s+least"
    r"|currently|so\s+far)\s+){0,2}"
    r"(?:in|inside|within|on|for|from|by|at|during|while|to|with|without|under|as|via|through|against|between"
    r"|beyond|upon|pending|following|given|per|alongside|before|after|until|till|unless|if|when(?:ever)?|where"
    r"|once|provided|providing|assuming|subject|only|except|excluding|barring|outside|apart|other\s+than"
    r"|sometimes|occasionally|temporarily|conditionally|provisionally|mainly|mostly|partly|partially|usually"
    r"|typically|above|over|below|more|less|fewer|larger|smaller|up\s+to|exceeding|most\s+of)"
)
_NO_ADDITION = (
    r"(?:for\s+(?:example|instance)|in\s+(?:short|particular|brief|other\s+words|fact)|as\s+in"
    r"|(?:if|when|where)\s+(?:any|applicable|so|relevant|used|needed|necessary)|from\s+\w+\s*\))"
)
_BRACKETED = re.compile(
    rf"\s*\(\s*(?={_ADDS}\b)(?!{_NO_ADDITION}\b)(?P<text>[^()]{{1,200}}?)[.\s]*\)(?P<end>\s*(?:[.,;:!?]|$))?",
    re.IGNORECASE,
)
_DASHED = re.compile(rf"\s+[-\u2013\u2014]+\s+(?={_ADDS}\b)|\u2014(?={_ADDS}\b)", re.IGNORECASE)
# ", as stated in our policy" says where a rule stands and is no part of it.
_CITATION = re.compile(
    r",?\s*\bas\s+(?:our|the|this)\s+(?:[\w-]+\s+){0,3}?(?:says|states|explains|describes|notes)\b"
    r"|,?\s*\bas\s+(?:is\s+|was\s+|already\s+)?(?:stated|described|explained|noted|mentioned|outlined|defined"
    r"|documented|specified|detailed|indicated|discussed|listed|set\s+out|laid\s+out|announced|agreed"
    r"|decided)(?:\s+(?:in|by|on|under|at)\s+[^.;,()]{1,60}?|\s+(?:above|below|here|earlier|before"
    r"|previously|elsewhere))?(?=\s*(?:[.;,()]|$|(?:is|are|will|would|may|must|can|cannot|should|shall|has|have)\b))",
    re.IGNORECASE,
)
# Not a rule: discretion, history, a quoted excuse, or a hypothetical.
_NOT_A_RULE = re.compile(
    r"\breserves? the right\b|\bif no\b"
    # "We don't use AI ourselves": the maintainers' own habit.
    r"|\b(?:we|I)\s+(?:\w+\s+)?(?:do not|don't|never|rarely)\s+use\b[^.;,]{0,40}?"
    r"\b(?:ourselves|myself|our\s+own|my\s+own|internally)\b"
    # "If no AI was used", not "you certify that no AI was used"
    r"|(?<!certify that )(?<!confirm that )(?<!agree that )(?<!promise that )(?<!declare that )"
    r"(?<!affirm that )(?<!assert that )(?<!guarantee that )(?<!attest that )(?<!warrant that )"
    r"\bno (?:AI|LLMs?)(?: tools?| assistance)? (?:was|were|used|has|have|is|are)\b",
    re.IGNORECASE,
)
# ------------------------------------------------------------ whose rule it is
# "Gentoo does not accept AI-generated code", "we used to ban it", "we may ban it later"
# and "people ask us whether it is allowed" state no rule of this project today.
_SOME = (
    r"(?:some|many|most|several|certain|various|other|a\s+few|few|lots\s+of|a\s+lot\s+of|plenty\s+of"
    r"|more\s+and\s+more|an?\s+(?:growing|increasing)\s+number\s+of)"
)
_OTHERS_RULE = re.compile(
    r"^\W*(?:(?:but|and|while|although|though|note\s+that|currently|today|sadly|unfortunately)"
    r"(?:\s*,)?\s+)*(?:(?:in|at|with)\s+)?"
    rf"(?:{_SOME}\s+(?:of\s+the\s+)?(?:(?!other\b)[\w'’-]+\s+){{0,3}}?"
    r"(?:projects?|repositor(?:y|ies)|repos|communit(?:y|ies)|organi[sz]ations?|foundations?"
    r"|compan(?:y|ies)|distributions?|distros?|vendors?|ones|licen[cs]es?|employers?"
    r"|universit(?:y|ies)|schools?|journals?|conferences?|people|maintainers?|developers?"
    r"|lawyers?|countries|jurisdictions?|courts?|platforms?)"
    r"|(?:your|an|any)\s+(?:\w+\s+)?(?:employer|company|university|school|institution|client"
    r"|customer|lawyer)|upstream)\b",
    re.IGNORECASE,
)
# "The Linux kernel asks contributors to ...", "Gentoo does not accept ..."
_NAMED_RULE = re.compile(
    r"^\W*(?:(?:but|and|while|whereas|though|although|[Aa]s\s+far\s+as\s+we\s+know,?)\s+)?"
    r"(?:[Tt]he\s+)?(?P<name>(?!The\b)[A-Z][\w.+-]*)(?:\s+(?:(?:and|or)\s+)?[A-Z][\w.+-]*){0,3}"
    r"(?:\s+(?:kernel|project|community|developers|maintainers|team|distribution|people"
    r"|licen[cs]e))?\s+(?:(?:\w+ly|still|also|now|both|even)\s+){0,2}"
    r"(?:(?:does|do|did|has|have|will|would|can|may|might)(?:\s+not|n['’]t)?\s+"
    r"(?:(?:\w+ly|also|now|no\s+longer|never)\s+){0,2})?"
    r"(?:allow|permit|accept|forbid|forbade|ban|prohibit|disallow|reject|refuse|require|ask|want"
    r"|expect|welcome|tolerate|encourage|decide|introduce|adopt|merge|take|restrict|limit|discourag|oppos|object"
    r"|frown|penali[sz]|punish|polic|regulat|block|outlaw|curb|curtail)\w*\b"
)
# "Be aware that the Zlib maintainers do not accept ...", "the zstd developers reject ..."
_NAMED_PEOPLE = re.compile(
    r"\b[Tt]he\s+(?P<name>[\w.+-]+)(?:\s+[A-Z][\w.+-]*){0,2}\s+(?:project|community|developers|maintainers"
    r"|authors|team|people|folks|foundation|kernel)(?:['’]s?)?\s+(?:\w+\s+){0,2}?"
    r"(?:(?:does|do|did|has|have|will|would|can|may|might)(?:\s+not|n['’]t)?\s+(?:(?:\w+ly|also|now|never)\s+)?)?"
    r"(?:allow|permit|accept|forbid|ban|prohibit|disallow|reject|refuse|require|ask|want|expect|welcome"
    r"|tolerate|merge|take|close|polic|rule|restrict|limit|discourag|oppos|object|frown|penali[sz]|punish|regulat"
    r"|block|outlaw)\w*\b"
)
_NOT_A_NAME = re.compile(
    r"(?:this|that|these|those|it|an?|each|every\w*|any\w*|i|we|you|they|contribut\w+|all|our|first"
    r"|new|please|code|changes?|commits?|patch(?:es)?|pull|prs?|mrs?|maintainers?|reviewers?"
    r"|users?|committers?|members?|admins?|authors?|developers?|people|no\w*|there|here|now|today"
    r"|currently|whole|entire|main|current|same|core|team|board|council|tsc|steering|committee"
    r"|technical|governance|project|policy|rules?|disclosures?|use|usage|work|docs?|issues?"
    r"|volunteer|package|module|library|app|code|lead|senior|remaining|few|active|human|two|three|busy"
    r"|unpaid|other|original|entire|small|triage|release|security|web|open|source|free|software"
    r"|reviews?|text|images?|tests?|features?|files?|assets?|who\w*|what\w*|if|when|while|as"
    r"|but|and|however|also|only|not|never|do|don|does|\w+(?:ing|[ts]ion|ment|ship)s?)",
    re.IGNORECASE,
)
# The foundation a project belongs to speaks for it. "A PR requires" names no project.
_SPEAKS_FOR_US = re.compile(
    r"\b(?:Foundation|Inc|LLC|Corporation|Conservancy|GmbH|Ltd|PRs?|MRs?|Pull|Merge|Contributors?"
    r"|Maintainers?|Committee|Council|Board)\b"
)
_TITLE_NAME = re.compile(
    r"\b(?:to|for|of|with|on)\s+(?:the\s+)?([A-Z][\w.+-]{2,})|^\W*([A-Z][\w.+-]{2,})(?:['’]s)?\s+"
    r"(?:(?:AI|LLM)\s+)?(?:Contribut|contribut|Polic|polic|Guid|guid)"
)
_OURSELVES = re.compile(r"\b(?:we|us|our|ours|this\s+(?:project|repo\w*)|here)\b", re.IGNORECASE)
_RULING = (
    r"(?:ban|forbid|prohibit|disallow|reject|refuse|require|introduce|adopt|stop|restrict|allow"
    r"|permit|accept|ask\s+for)"
)
_RULED = (
    r"(?:was|were|did|had|banned|forbade|prohibited|disallowed|rejected|refused|closed|required"
    r"|asked|expected|wanted|allowed|accepted|permitted|welcomed)"
)
_FORMER_TIME = (
    r"(?:in\s+the\s+past|formerly|previously|originally|initially|historically|back\s+then"
    r"|at\s+first(?!\s+(?:sight|glance))|early\s+on|in\s+the\s+(?:beginning|early\s+days)|at\s+one\s+(?:time|point)"
    r"|(?:years?|months?|weeks?)\s+ago|(?:until|before|up\s+to)\s+"
    r"(?:recently|last\s+\w+|(?:\w+\s+)?(?:19|20)\d\d))"
)
_LAST_YEAR = (
    r"(?:(?<!since )last\s+(?:year|month|week|quarter|season|release|semester|spring|summer|autumn"
    r"|fall|winter)"
    r"|in\s+(?:early\s+|late\s+|mid[- ]?)?(?:19|20)\d\d|for\s+(?:a\s+(?:while|few\s+\w+)"
    r"|some\s+\w+)"
    r"|in\s+(?:the|our)\s+first\s+\w+|in\s+(?:an?\s+)?(?:earlier|older|previous)\s+\w+)"
)
_HELD_THEN = (
    r"(?:(?:was|were)\s+(?:(?:not|still|always|never|also)\s+)?(?:accepted|allowed|permitted|welcome|required|tolerated"
    r"|optional|mandatory|fine|ok(?:ay)?|to\s+be)|did\s+not|didn['’]t|had\s+to"
    r"|(?<!is )(?<!are )(?<!be )(?<!been )(?<!not )(?:required|allowed|asked|accepted|expected"
    r"|wanted|permitted))"
)
_FORMER_RULE = re.compile(
    rf"\bused\s+to\s+(?:\w+ly\s+)?(?:be\s+(?:\w+\s+)?(?:banned|forbidden|prohibited|allowed"
    rf"|accepted|permitted|welcome|required|closed|rejected)|{_RULING})\b"
    r"|\b(?:we|it|there|project|team|you|contributors?|authors?|people)\s+used\s+to\s+(?:ask|have|want|expect"
    r"|close|be|insist|say|need)\b"
    # "We required it last year", "AI code was not accepted in 2024": a state and not an event.
    rf"|\b{_LAST_YEAR}\b[^.;]{{0,60}}?\b{_HELD_THEN}\b|\b{_HELD_THEN}\b[^.;]{{0,80}}?\b{_LAST_YEAR}\b"
    r"|\b(?:we|it|project|team|board|council|committee|code|contributions?|PRs?|requests?|tools?"
    rf"|maintainers?)\s+once\s+{_RULED}\b"
    rf"|\b{_FORMER_TIME}\b[^.;]{{0,80}}?\b{_RULED}\b|\b{_RULED}\b[^.;]{{0,80}}?\b{_FORMER_TIME}\b",
    re.IGNORECASE,
)
# "AI-generated code was not accepted at first"
_WAS_ONCE = re.compile(
    rf"\b(?:(?:was|were|did|had)\s+(?:[\w'-]+\s+){{0,6}}?{_FORMER_TIME}|{_HELD_THEN}\s+(?:[\w'-]+\s+){{0,8}}?{_LAST_YEAR})\b",
    re.IGNORECASE,
)
_WITHDRAWN = (
    r"(?:lifted|dropped|ended|revoked|repealed|withdrawn|withdrew|abandoned|scrapped|retired"
    r"|reversed)"
)
_RULE_NOUN = r"(?:ban|prohibition|restriction|requirement|rule|polic(?:y|ies))s?"
# "We lifted our ban on AI tools", "the ban on AI tools no longer applies"
_LIFTED = re.compile(
    rf"\b(?:{_WITHDRAWN}|removed)\s+(?:the|our|its|this|that)\s+(?:[\w-]+\s+){{0,2}}?{_RULE_NOUN}\b"
    rf"|\b{_RULE_NOUN}\b[^.;]{{0,60}}?\b(?:(?:was|were|is|has\s+been|have\s+been)\s+(?:\w+\s+)?"
    rf"(?:{_WITHDRAWN}|gone|obsolete|outdated|history|finished|a\s+thing\s+of\s+the\s+past)"
    r"|no\s+longer\s+(?:appl(?:y|ies)|exists?|holds?"
    r"|(?:is\s+)?in\s+(?:force|effect|place)))\b",
    re.IGNORECASE,
)
_A_PERSON = (
    r"(?:\w+\s+){0,2}?(?:you|users?|accounts?|people|contributors?|authors?|persons?|submitters?"
    r"|anyone|members?)\b"
)
_LATER = (
    r"(?:in\s+the\s+(?:\w+\s+)?future|one\s+day|some\s?day|eventually"
    r"|(?:later\s+this|next)\s+(?:year|month|quarter|week|release|version))"
)
# "We will ban", "AI code may be banned", but not "we may ban you"
_WILL_RULE = (
    rf"(?:may|might|could|will|would)\s+(?:\w+\s+){{0,2}}?(?:{_RULING}|be\s+(?:\w+\s+)?(?:banned"
    r"|forbidden|prohibited|disallowed|rejected|refused|required|allowed|accepted|permitted))\b"
    rf"(?!\s+{_A_PERSON})"
)
_PLANNED_RULE = re.compile(
    r"\b(?:we|project|team|maintainers?)\s+(?:may|might|could|would(?!\s+(?:not|never)\b))\s+(?:\w+\s+){0,2}?"
    rf"(?:have\s+to\s+|need\s+to\s+)?{_RULING}\b(?!\s+{_A_PERSON})"
    r"|\b(?:plan(?:s|ning|ned)?|intend(?:s|ing)?|hop(?:e|es|ing)|aim(?:s|ing)?|want|would\s+like"
    rf"|going)\s+to\s+(?:\w+\s+){{0,2}}?{_RULING}\b"
    r"|\b(?:thinking|talking)\s+(?:about|of)\b"
    rf"|\b(?:consider(?:ed|ing)|discuss(?:ed|ing)|debat(?:ed|ing)|propos(?:ed|ing)|proposals?)\s+"
    rf"(?:\w+\s+){{0,3}}?(?:{_RULING}\w*|banning|whether|asking)\b"
    rf"|\bwhether\s+(?:or\s+not\s+)?(?:to|we\s+(?:should|will|can|want\s+to))\s+(?:\w+\s+){{0,2}}?{_RULING}\b"
    rf"|\b{_WILL_RULE}[^.;]{{0,80}}?\b{_LATER}\b|\b{_LATER}\b[^.;]{{0,60}}?\b{_WILL_RULE}"
    r"|\b(?:not\s+(?:yet\s+)?(?:been\s+)?(?:decided|settled)|undecided|under\s+(?:discussion"
    r"|consideration))\b"
    r"|^\W*(?:should|if)\s+(?:this|that|things|the\s+(?:\w+\s+)?(?:situation|quality|number"
    r"|volume|amount|flood|trend|problem|burden|load))\b[^.;]{0,80}?,\s*(?:then\s+)?we\b",
    re.IGNORECASE,
)
_PEOPLE = (
    r"(?:people|maintainers?|users?|contributors?|developers?|members?|reviewers?|persons?|folks"
    r"|authors?|of\s+us|of\s+you|of\s+them)"
)
_HEARSAY = re.compile(
    # A template that asks if you used AI wants to know it.
    r"\b(?:(?<!\bwe )(?<!\btemplate )(?<!\bform )(?<!\bchecklist )asks?|asked|asking"
    r"|wonder(?:s|ed|ing)?|questions?|unsure|unclear|not\s+sure"
    r"|differ\w*|disagree\w*|argu\w+|divided|debate\w*)\s+(?:us\s+|me\s+|themselves\s+)?"
    r"(?:(?:about|on|over|of)\s+)?(?:whether|if)\b"
    rf"|\b(?:{_SOME}|one|two|not\s+all)\s+(?:of\s+(?:our|the|my)\s+)?(?:\w+\s+){{0,2}}?{_PEOPLE}\s+"
    r"(?:[\w'’]+\s+){0,6}?(?:(?:thinks?|thought|believes?|believed|feels?|felt|says?|said|argues?"
    r"|argued|suggest(?:s|ed)?|propos(?:es?|ed)|claims?|claimed|object(?:s|ed)?)\b"
    r"|(?:want|wish|wanted|prefer|like)(?:s|ed)?\s+(?:that|us|AI|the\s+project|a\s+ban)\b)"
    r"|\bI\s+(?:\w+\s+)?(?:think|believe|feel|wish|hope)\b"
    r"|\b(?:in\s+my\s+(?:\w+\s+)?opinion|imh?o)\b"
    # "It is a myth that we reject ...", "contrary to what you read"
    r"|\b(?:myth|misconception|misunderstanding|rumou?rs?|untrue|false|not\s+(?:true|correct|the\s+case))\s+"
    r"(?:is\s+)?that\b|\bcontrary\s+to\b",
    re.IGNORECASE,
)
# "The maintainers do not use AI to review pull requests": their own habit.
_OWN_HABIT = re.compile(
    r"\b(?:maintainers?|(?:core\s+|the\s+)team|reviewers?|triagers?|moderators?)\s+"
    r"(?:(?:\w+ly|also|still|themselves|sometimes)\s+)?(?:(?:do\s+not|don['’]t|never|rarely"
    r"|will\s+not|won['’]t|may|can)\s+)?(?:\w+ly\s+)?(?:use|using|rely\s+on)\b",
    re.IGNORECASE,
)
# "We do not use AI to review pull requests", "... for talking to each other"
_OWN_USE = re.compile(
    r"\b(?:we|I)\s+(?:\w+\s+)?(?:do\s+not|don['’]t|never|rarely|will\s+not|won['’]t)\s+"
    rf"(?:\w+\s+)?(?:use|rely\s+on)\b[^.;]{{0,40}}?{_AI}[^.;]{{0,20}}?\b(?:to|for|in|when|during)\s+"
    r"(?:[\w-]+\s+)?(?:communicat\w+|conversations?|talk\w*|review\w*|triag\w+|moderat\w+|answer\w*"
    r"|respond\w*|repl(?:y|ies|ying)|label\w*|manag\w+|decid\w+|decisions?|judg\w+|merg\w+|clos\w+"
    r"|releas\w+)\b",
    re.IGNORECASE,
)
# "Most AI-generated pull requests are closed within a day": what happens, not a rule.
_ONLY_SOME = re.compile(
    r"\b(?:most|many|some|several|few|certain|much|half\s+of|\d+\s*%\s+of"
    r"|(?:a\s+(?:lot|few|number|majority)|lots|plenty|the\s+majority)\s+of)\s+"
    r"(?:(?:of\s+)?(?:the|these|those|our|all)\s+)?(?:[\w-]+\s+)?$",
    re.IGNORECASE,
)


# "A contributor told us that AI code is not accepted", "the old policy said that ...". Not
# "our policy says that ..." or "the council has stated that ...".
_REPORTED = re.compile(
    r"(?P<who>[^.;:]{1,80}?)\s+(?:(?:has|have|had|once|also|then|recently|already)\s+)*(?:says|said|tells\s+\w+|told\s+\w+"
    r"|states|stated|claims|claimed|writes|wrote|argues|argued|believes|believed|thinks|thought|reports|reported"
    r"|suggests|suggested|insists|insisted|feels|felt|assumes|assumed)\s+that\b",
    re.IGNORECASE,
)
_WE_SAY = re.compile(
    r"\b(?:we|I|it|this|(?:the|our|this|these)\s+(?:[\w'’-]+\s+){0,3}?(?:polic(?:y|ies)|guidelines?|guidance|rules?"
    r"|documents?|pages?|files?|code\s+of\s+conduct|licen[cs]es?|maintainers?|team|council|board|committee|foundation"
    r"|project|section|README|docs|documentation|handbook|manual|constitution|contract|decision|terms|TSC|group"
    r"|agreement))$"
    # "Make sure the description states that AI was used": what the contributor has to say
    r"|\b(?:make\s+sure|ensure|must|should|please|be\s+sure|confirm|check)\b"
    r"|\b(?:description|message|title|body|trailer|label|comment|PR|pull\s+request|template|commit)$",
    re.IGNORECASE,
)
_OTHER_VERSION = re.compile(
    r"\b(?:the|this|our|an?|my|its|that)\s+(?:\w+\s+)?(?:old|former|previous|earlier|draft|drafted|proposed|planned"
    r"|suggested|outdated|obsolete|withdrawn|abandoned|future|upcoming|possible|potential)\s+(?:[\w-]+\s+){0,2}?"
    r"(?:polic(?:y|ies)|rules?|guidelines?|guidance|versions?|wording|proposals?|texts?|drafts?|plans?|bans?)\b"
    r"|\b(?:the|this|our|an?|that|my)\s+(?:(?:first|early|initial|original|current|rejected)\s+)?(?:drafts?|proposals?"
    r"|RFC)\s+(?:says?|said|states?|would|reads?|bans?|forbids?|allows?|permits?|requires?|asks?|proposes?|suggests?)\b",
    re.IGNORECASE,
)
_IF_WE = re.compile(
    r"\b(?:if|whether|unless|until|should|suppose|imagine|in\s+case)\s+(?:we|I|this\s+project|the\s+(?:\w+\s+)?"
    r"(?:project|maintainers?|team|council|foundation|board))\s+(?:(?:ever|should|were|to|decided?|do|did|really|one"
    rf"|day|start(?:ed)?|would|had|have|must|need|eventually|later)\s+){{0,4}}?{_RULING}\w*\b",
    re.IGNORECASE,
)


# "Starting next year, AI use must be disclosed", "AI code is not accepted from version 3 on": a
# rule that starts later. "Effective immediately", "from now on" and "as of 2026" are in force.
_PERIOD = (
    r"(?:days?|weeks?|months?|years?|quarters?|semesters?|terms?|seasons?|summer|autumn|fall|winter|spring"
    r"|(?:(?:major|minor|stable|big|feature)\s+)?(?:releases?|versions?|milestones?|cycles?|sprints?))"
)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?"
    r"|Nov(?:ember)?|Dec(?:ember)?)\b"
)
_DATE = (
    rf"(?:(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?{_MONTH}(?:\s+\d{{1,2}}(?:st|nd|rd|th)?\b)?(?:,?\s+(?:19|20)\d\d\b)?"
    r"|(?:19|20)\d\d\b(?:-\d\d(?:-\d\d)?)?|(?:early|mid|late)[- ]\w+(?:\s+(?:19|20)\d\d)?)"
)
_VERSION = r"(?:v(?:ersion\s+)?\d[\w.]*|version\s+\w+|\d+\.\d[\w.]*)"
_STARTING = (
    r"(?:starting|beginning|commencing|effective)\s+(?:(?:from|with|in|on|at|as\s+of)\s+)?"
    r"(?:(?:the|our)\s+)?"
)
_COMING = rf"(?:next|following|coming|upcoming)\s+(?:\w+\s+)?{_PERIOD}"
_LATER_ON = (
    rf"(?:{_STARTING}(?:{_COMING}|{_VERSION})"
    rf"|(?:from|with|as\s+of|in)\s+(?:(?:the|our)\s+)?{_COMING}(?:\s+(?:on(?:wards?)?|forward))?"
    rf"|(?<!before )(?<!until )(?<!by )(?<!of )(?:the\s+|(?<!the ))next\s+{_PERIOD}"
    rf"|(?:with|from)\s+{_VERSION}(?:\s+on(?:wards?)?)?|later\s+(?:this|next)\s+{_PERIOD}"
    r"|(?<!as )(?:soon(?!\s+(?:as|after|before|enough))|shortly(?!\s+(?:after|before)))|eventually"
    r"|tomorrow|some\s?day"
    r"|(?:at\s+)?some\s+(?:point|time)|one\s+day|sooner\s+or\s+later|in\s+due\s+(?:course|time)"
    r"|in\s+(?:the\s+)?(?:\w+\s+)?future"
    r"|in\s+(?:a\s+few|a\s+couple\s+of|some|several|two|three|four|six|\d+|the\s+(?:next|coming|following))\s+"
    rf"(?:\w+\s+)?{_PERIOD}"
    r"|(?:by|at|towards?)\s+the\s+(?:end|start|beginning|middle)\s+of\s+(?:\d{4}\b|(?:the|this|next)\s+"
    rf"(?:(?:\w+|\d{{4}})\s+)?(?:{_PERIOD}|{_MONTH}))"
    r"|(?:once|when|after|as\s+soon\s+as)\s+(?:the|our|this)\s+(?:new\s+)?(?:vote|proposals?|RFCs?|polic(?:y|ies)|rules"
    r"|migration|transition)\b[^.;:,]{0,40}?"
    rf"|(?:once|when|after|as\s+soon\s+as)\s+{_VERSION}[^.;:,]{{0,30}}?)"
)
_DATED = rf"(?:{_STARTING}{_DATE}|from\s+{_DATE}(?:\s+(?:on(?:wards?)?|forward))?)"
_RULE_FOLLOWS = (
    r"(?:[,:]|\s+(?=(?:we|you|I|they|all|any|every|each|no|the|our|your|contributors?|authors?|maintainers?|code"
    rf"|patches|changes|contributions?|pull|PRs?|use|using|usage|disclos\w+)\b|{_AI}))"
)
_BEFORE_A_RULE = r"^\W*(?:(?:please|note|also|and|but|so|however|then|that|finally)\W+){0,3}"
_AFTER_A_RULE = (
    r"(?:(?:\s{1,3}|-)(?!(?:and|but|or|which|that|if|because|so)\b)\w+(?:['’]\w+)?){0,8}?\s{1,3}"
)
_STARTS_LATER = re.compile(rf"{_BEFORE_A_RULE}{_LATER_ON}{_RULE_FOLLOWS}", re.IGNORECASE)
_STARTS_LATER_AFTER = re.compile(rf"{_AFTER_A_RULE}{_LATER_ON}(?=\s*(?:$|[.,;:!)]))", re.IGNORECASE)
# "Starting in March": a file outlives the date in it, so a ban, a disclosure rule and a review
# rule count. A permission does not, because nobody should use AI too early.
_STARTS_ON = re.compile(rf"{_BEFORE_A_RULE}{_DATED}{_RULE_FOLLOWS}", re.IGNORECASE)
_STARTS_ON_AFTER = re.compile(rf"{_AFTER_A_RULE}{_DATED}(?=\s*(?:$|[.,;:!)]))", re.IGNORECASE)
# "AI use will soon have to be disclosed", "we will eventually close AI-generated patches"
_WILL_SOON = re.compile(
    r"\b(?:will|shall|is|are)\s+(?:(?!not\b)\w+\s+)?(?:soon(?!\s+(?:as|after|before))|shortly(?!\s+after)|eventually"
    r"|one\s+day|some\s?day)\b"
    # "Disclosure will become mandatory", "we will start to require it"
    r"|\b(?:will|shall|going\s+to|about\s+to)\s+(?:become|be\s+made)\s+(?:\w+\s+)?(?:mandatory|required|compulsory"
    r"|obligatory|optional|forbidden|prohibited|banned|allowed|permitted|acceptable|a\s+(?:rule|requirement))\b"
    r"|\b(?:will|shall|going\s+to|about\s+to)\s+(?:start|begin)\s+(?:to\s+\w+|\w+ing)\b",
    re.IGNORECASE,
)


# "We recommend that you do not use AI tools", "our preference is that you do not": less than a ban.
_A_WISH = re.compile(
    r"\b(?:we|I)(?:\s+would|['’]d)?\s+(?:(?:\w+ly|also|still|much)\s+){0,2}(?:prefer|recommend|suggest|hope|wish|rather|love"
    r"|appreciate|like|advise|encourage|propose)\b(?:\s+(?:it|that|if|for|you|to|contributors?|everyone|people|authors?))"
    r"{0,4}\s+(?:do|did|does|would|could)?\s*(?:not|n['’]t)\b"
    r"|\b(?:we|I)(?:\s+(?:are|am|would\s+be)|['’](?:re|m|d\s+be))\s+(?:\w+\s+)?(?:happ(?:y|ier)|glad|grateful|thankful|pleased)\s+(?:if|when|that)\b"
    r"|\b(?:our|my|the)\s+(?:\w+\s+)?(?:preference|recommendation|advice|suggestion|hope|wish)\s+is\b"
    r"|^\W*(?:(?:it\s+is|it['’]s)\s+)?(?:better|best|preferabl[ye]|advisable)\b",
    re.IGNORECASE,
)


def _not_our_rule(
    clause: str, start: int, end: int, names: frozenset[str], permits: bool = False
) -> bool:
    """True when the rule from ``start`` to ``end`` is not a rule of this project today.

    It belongs to another project, an employer or a licence, it no longer applies, it is a
    plan, or the sentence reports a question, an opinion or the maintainers' own habit.
    """
    said = clause[:end]
    lifted = _LIFTED.search(clause)
    if (
        lifted
        and lifted.start() < end
        and start < lifted.end()
        # "The ban on AI-generated code is gone" is a permission.
        and not (permits and _BAN_LIFTED.match(clause, start))
    ):
        return True
    if (
        _FORMER_RULE.search(said)
        or _WAS_ONCE.search(clause, 0, end + 40)
        or _PLANNED_RULE.search(clause)
        or _STARTS_LATER.match(clause)
        or _STARTS_LATER_AFTER.match(clause, end)
        or (permits and (_STARTS_ON.match(clause) or _STARTS_ON_AFTER.match(clause, end)))
        or _WILL_SOON.search(said)
        or _HEARSAY.search(said)
        or _OWN_HABIT.search(said)
    ):
        return True
    if any(m.start() <= start < m.end() for m in _IF_WE.finditer(clause)):
        return True
    if _OTHER_VERSION.search(clause):
        return True
    reported = _REPORTED.match(clause)
    if reported and reported.end() <= end and not _WE_SAY.search(reported["who"]):
        return True
    habit = _OWN_USE.search(clause)
    if habit and start < habit.end():
        return True
    if _OURSELVES.search(said):
        return False
    if _OTHERS_RULE.search(said):
        return True
    subject = _NAMED_RULE.match(said) or _NAMED_PEOPLE.search(said)
    if subject is None or _AI_RE.match(said, subject.start("name")):
        return False
    name = subject["name"].lower()
    # "Qt" is qtbase and "Golang" is go, but "Google" is not.
    ours = any(
        own.startswith(name) or (len(name) > 3 and name in own) or (len(own) > 3 and own in name)
        for own in names
    )
    return not (ours or _NOT_A_NAME.fullmatch(name) or _SPEAKS_FOR_US.search(subject[0]))


# "AI-generated or not, a pull request is closed after 60 days": the rule is for all work.
_AI_OR_NOT = re.compile(
    rf"{_AI}(?:[- ]\w+){{0,5}}\s+or\s+not\b|\bwhether\s+or\s+not\b[^.;,]{{0,60}}?{_AI}"
    rf"|\bwith\s+or\s+without\s+(?:\w+\s+){{0,2}}?{_AI}"
    rf"|\bregardless\s+of\s+whether\b[^.;]{{0,60}}?{_AI}",
    re.IGNORECASE,
)
_EXCUSE = re.compile(
    r"\b(?:acceptable|valid|sufficient) (?:response|answer|excuse|reason|explanation"
    r"|justification|defen[cs]e)\b|\b(?:is|are) (?:not|never) an? (?:answer|excuse)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(?:not|never|no|nor|neither|without|whether|cannot|what|which|how)\b|n't\b", re.IGNORECASE
)
_NEGATED_BAN = re.compile(
    r"(?:\bnot|n't|\bnever|\bno|\bwithout|\brather than|\binstead of|\bneither|\bnor)\s+"
    r"(?:\w+\s+){0,3}?(?:forbid|ban|prohibit|disallow|reject)",
    re.IGNORECASE,
)
# "We do not require it": words that stand for the disclosure, or that name it and nothing more.
# With them a disclosure rule elsewhere in the sentence is optional. "Disclose AI use, and don't
# expect a quick review" still asks for it, and so does "..., we do not need the name of the tool".
_THE_DISCLOSURE = (
    r"(?:(?:\s+for)?\s+(?:it|one|(?:this|that)(?:\s+(?:information|step|section|part|field|box|note))?)"
    r"|(?:\s+for)?\s+(?:(?:an?|any|such|explicit|formal)\s+){0,2}(?:AI\s+)?(?:disclos(?:ures?|ing)"
    r"|declarations?|statements?|notes?|labels?|labell?ing|mentions?|attribution|trailers?|tags?|answers?)"
    r"|\s+(?:that\s+)?(?:you|contributors?|authors?|people|anyone|anybody|everyone)(?:\s+to)?"
    r"(?:\s+(?:do|say|disclose|declare|mention|state|report|tell|answer|tick|check|complete|fill\s+(?:in|out))"
    r"(?:\s+(?:so|us|it|this|that|them|the))?(?:\s+(?:section|part|field|box))?)?)"
    r"(?=\s*(?:$|[,.;:!?)])|\s+(?:(?:and|but|though|either|yet|now|here|any\s*more|at\s+all|currently"
    r"|explicitly|strictly)\b|(?:from|of)\s+(?:you|any\w+|everyone|contributors?)\b))"
)
_NOT_REQUIRED = re.compile(
    r"\b(?:not required|not mandatory|not necessary|not (?:expected|asked) to"
    # "mandatory, not optional" requires it.
    r"|(?<!not )(?<!n't )(?<!never )(?:optional(?:ly)?|appreciated|voluntar\w+|encouraged"
    r"|recommend(?:s|ed)?|(?<=\bis )suggested|(?<=\bare )suggested|(?<=\bwe )suggest"
    r"|(?<=\bstrongly )suggest)"
    r"|no need to|need not|needn't|not obligat\w+|not needed|no requirement"
    r"|(?<!with )(?<!ave )(?<!has )(?<!ing )(?<!contain )(?<!contains )"
    r"(?<!carry )(?<!include )(?<!includes )"
    r"no (?:\w+ )?disclosure|no (?:\w+ )?disclosure (?:rule|requirement|polic)\w*"
    r"|(?:(?:do|does|will)\s+not|don't|doesn't|won't"
    r"|(?:nor|neither)\s+(?:do|does|will)\s+(?:we|I|it|they|(?:the|this|our)\s+\w+))\s+"
    rf"(?:\w+\s+)?(?:require|ask|expect|need){_THE_DISCLOSURE}"
    r"|disclosure (?:is |was )?not|(?:don't|do not|doesn't|does not) (?:need|have) to"
    r"|no longer (?:\w+ )?(?:requir\w*|ask\w*|expect\w*|need\w*|necessary|mandatory|obliged|ha(?:ve"
    r"|s) to|must)"
    # "Nobody is required to declare it", "no one has to mention it".
    r"|(?:nobody|no(?:\s+|-)one|none\s+of\s+(?:you|us|them)|no\s+(?:contributor|author|submitter)s?)"
    r"\s+(?:is|are|will\s+be|gets?)\s+(?:\w+\s+)?(?:required|expected|obliged|obligated|asked"
    r"|forced)|(?:nobody|no(?:\s+|-)one)\s+(?:has|needs)\s+to"
    # "Mention it if you want to", "there's nothing you need to declare".
    r"|if\s+you\s+(?:want|wish|like|prefer|choose)(?:\s+to)?"
    r"(?!\s+(?:to\s+)?(?:contribut|submit|send|open|creat|mak|work|help|participat|get|see|have|be|us)\w*\b)"
    r"|at\s+your\s+(?:discretion|option)"
    r"|up\s+to\s+you|nothing\b[^.;]{0,30}?\b(?:declar|disclos|label|mention|report|flag)\w*"
    r"|no\b[^.;:]{0,60}?\b(?:disclosure|labels?|labell?ing|declaration|statement|attribution)\b"
    r"[^.;:]{0,30}?\b(?:(?:is|are)\s+)?(?:required|needed|necessary|expected|mandatory))\b",
    re.IGNORECASE,
)
# "AI-generated code does not need human review", "we do not require you to review it".
_CHECK_WORD = r"(?:review|understand|check|read|test|verif|explain|vouch)\w*"
_REVIEW_NOT_NEEDED = re.compile(
    r"\b(?:(?:do|does|did|will)\s+not|(?:don|doesn|didn|won)['’]t|no\s+longer|not)\s+(?:\w+\s+)?"
    r"(?:need|requir|have|expect|ask|necessary|mandatory|oblig)\w*(?:\s+[\w'’-]+){0,3}?\s+"
    rf"(?:human\s+|manual\s+|any\s+)?{_CHECK_WORD}"
    rf"|\bno\s+need\s+(?:to|for)\s+(?:[\w'’-]+\s+){{0,2}}?{_CHECK_WORD}",
    re.IGNORECASE,
)
# "AI is welcome in your own projects", "fine in a private fork, not here", "nowhere": no
# permission for this project.
_ELSEWHERE = re.compile(
    r"\b(?:in|on|for|inside|within)\s+(?:(?:your|their|his|her|my)\s+(?:(?:own|private|personal)\s+)+"
    r"(?:\w+\s+)?|(?:an?\s+|the\s+|any\s+)?(?:other|another|private|personal)\s+(?:\w+\s+)?"
    r"|(?:your|their|an?|any)\s+(?=forks?\b))"
    r"(?:forks?|projects?|repo\w*|time|machines?|branch(?:es)?|life|experiments?|scripts?)\b"
    r"|\b(?:(?<!read )(?<!heard )(?<!seen )(?<!said )(?<!told )(?<!written )elsewhere|nowhere)\b"
    r"|\bnot\s+(?:here|in\s+(?:this|our))\b|\beverywhere\s+(?:except|but|else)\b",
    re.IGNORECASE,
)
# "You may use AI in the description", "AI is fine for commit messages"
_ONLY_FOR_TEXT = re.compile(
    r"\b(?:in|for|on|to\s+(?:write|draft|improve|polish|summari[sz]e|shorten|word))\s+(?:(?:the|your|a|an|any|all|its"
    r"|writing|drafting|polishing)\s+)*(?:(?:pull\s+request|PR|MR|commit|issue|review|release)\s+)?"
    r"(?:descriptions?|titles?|messages?|comments?|summar(?:y|ies)|notes|wording|text)\b"
    r"(?!\s*(?:,|and\b|or\b|&|/))",
    re.IGNORECASE,
)
# Narrow uses that projects with a ban often still allow.
_NARROW_USE = re.compile(
    r"\b(?:proofread\w*|translat\w+|spell\w*|grammar|autocomplet\w+|auto[- ]complet\w+"
    r"|search\w*|(?<!machine )(?<!machine-)learn\w*|brainstorm\w*|explor\w+"
    r"|(?<=\bto )understand the code|understanding the code|discover\w*"
    r"|investigat\w+)\b",
    re.IGNORECASE,
)
# A rule against AI use that is hidden is a disclosure rule: "undisclosed AI use is
# prohibited", "hiding the use of AI tools is not allowed", "failing to disclose AI
# use may result in a ban".
_LACKS = (
    r"(?:without|with\s+no|(?:has|have|having|carr(?:y|ies|ying)|contains?|includes?|shows?|bears?)\s+no"
    r"|(?:do|does|did)(?:\s+not|n['’]t)\s+(?:have|carry|contain|include|show|bear|give|provide|come\s+with|add"
    r"|use)|lack(?:s|ing|ed)?|miss(?:es|ing)|omit(?:s|ting|ted)?|leav(?:e|es|ing)\s+(?:out|off))\s+"
    r"(?:(?:an?|the|any|its|this|that|such|proper|clear|explicit|required|corresponding)\s+){0,2}"
)
_UNDISCLOSED = re.compile(
    r"\b(?:undisclosed|undeclared|unlabell?ed|unmarked|unattributed|unacknowledged|unreported"
    # "with no AI disclosure", "that lack a label", "that do not carry an Assisted-by trailer"
    rf"|{_LACKS}(?:[\w`'\"-]+\s+){{0,2}}?(?:disclosures?|declarations?|labels?|tags?|trailers?|attributions?"
    r"|acknowledge?ments?|disclaimers?)"
    # "that do not mention AI use", "which don't say that AI was used"
    r"|(?:do|does|did)(?:\s+not|n['’]t)\s+(?:\w+ly\s+)?(?:mention|state|say|label|mark|flag|tag|indicate|list"
    rf"|name|credit|report|specify|identify)\s+{_AI_USED}"
    r"|(?:do|does|did)(?:\s+not|n['’]t)\s+(?:\w+ly\s+)?(?:say\s+so|tell\s+(?:us|anyone)|let\s+(?:us|anyone)\s+know)"
    r"|unmentioned|unstated"
    rf"|(?:secret|silent|covert|unannounced)(?:ly)?(?=\s+(?:\w+\s+)?(?:use|using|used|usage|{_AI}))"
    # "hiding the use of AI", not "maintainers may hide comments".
    r"|hid(?:e|es|ing)(?=\s+(?:\w+\s+){0,3}?(?:use|usage|involvement|assistance|fact|that|it|origin"
    rf"|source|help)\b|\s+(?:\w+\s+){{0,3}}?{_AI})"
    r"|hidden(?=\s+(?:\w+\s+)?(?:use|usage|involvement|assistance|AI|LLMs?)\b)"
    r"|conceal\w*|disguis\w*|misrepresent\w*|pass(?:es|ed|ing)?\s+(?:\w+\s+){0,4}?off"
    r"|(?:pretend\w*|claim\w*)\s+(?:\w+\s+){0,6}?(?:your|their|his|her)\s+own"
    rf"|(?:ly|li)(?:e[sd]?|ing)\s+about\s+(?:\w+\s+){{0,4}}?(?:{_AI}|it\b|how\b)"
    r"|(?:fail\w*|neglect\w*|omit\w*|forget\w*|refus\w*)\s+to\s+(?:\w+\s+)?(?:disclos\w+|declar\w+"
    r"|label\w*|mark\w*|flag\w*|tag\w*|mention\w*|stat\w+|attribut\w+|acknowledg\w+)"
    r"|(?:not|never|without)\s+(?:being\s+|been\s+|properly\s+|clearly\s+|first\s+)*"
    r"(?:disclos\w+|declar\w+|label(?:l?ed|ling)?|marked|attributed|acknowledged|flagged"
    r"|mentioned|stated|identified))\b",
    re.IGNORECASE,
)
# What a permission depends on: "AI is welcome as long as you disclose it".
_PERMIT_CONDITION = re.compile(
    r"\b(?:as long as|so long as|provided(?:\s+that)?|providing(?:\s+that)?|on (?:the )?condition"
    r"|only (?:if|when|after|once|with)|if and only if|if|when(?:ever)?|once|assuming|subject to"
    r"|but (?:only|you|please|make sure|remember|not\s+(?:as|for|in|on|to|when|if))|unless|until"
    r"|(?<![\w,;:] )(?<![\w,;:])where"
    r"|(?:al)?though|except"
    r"|with the (?:condition|requirement|understanding)"
    # "from people who can vouch for it", "by authors that understand it", "only from ..."
    r"|(?:only\s+)?(?:from|by)\s+(?:(?:the|all|any|only|those|trusted|experienced|human)\s+){0,2}"
    r"(?:people|those|authors?|contributors?|developers?|anyone|everyone|humans?|someone)\s+(?:who|that)"
    # "feel free to use AI, just tell us"
    r"|just\s+(?:please\s+)?(?:tell|say|let|make|note|mention|disclose|be|remember|keep|don['’]t|do\s+not"
    r"|review|read|check)|(?:and\s+)?please)\b",
    re.IGNORECASE,
)
# '"AI"-generated code' is AI-generated code. Quote marks around one short word
# are taken out before the rules are matched. The quote keeps them.
_SCARE_QUOTES = re.compile(r"[\"“”‘’'](\w[\w.]{0,15})[\"“”‘’'](?=[-\s.,;:!?)]|$)")

# ---------------------------------------------------------------- bare terms

_STANCE = (
    r"(?:banned|forbidden|prohibited|disallowed|unwelcome|unacceptable|off[- ]limits|a no[- ]go"
    r"|welcome[d]?|allowed|permitted|accepted|acceptable|tolerated|encouraged|fine|ok(?:ay)?"
    r"|wanted|appreciated)"
)
# The AI term as the whole subject or object of a rule: "AI is banned", "we do not
# accept ChatGPT", "Copilot and ChatGPT are forbidden in this project". There the
# term names AI tools. "The AI is not allowed to see the map", "LLM calls are not
# allowed in tests" and "AI players are welcome" are about a program, so the term
# must stand alone, and only a scope such as "in this project" may follow the rule.
_TERM_LIST = (
    rf"(?:other\s+|similar\s+)?{_AI}"
    # One way to read each separator and a limit on the terms: otherwise the time
    # doubles with every "AI" in "AI AI AI ...".
    rf"(?:(?:\s*[,/&]\s*|\s+)(?:(?:and|or)\s+)?(?:other\s+|similar\s+)?{_AI}){{0,12}}"
    # "Copilot, ChatGPT and the like", "LLMs or similar tools".
    r"(?:,?\s+(?:and|or|&)\s+(?:the\s+like|similar(?:\s+(?:tools?|ones|services|assistants"
    r"|products))?|others?|so\s+on|such(?:\s+tools?)?)|,?\s+etc\.?)?"
)
_BARE_LEAD = (
    r"(?:(?:the\s+)?(?:use|usage)\s+of\s+|using\s+|any\s+(?:kind|form|type)s?\s+of\s+|any\s+|all\s+"
    r"|generative\s+)?"
)
_BARE_END = (
    r"(?=\s*(?:$|[.!?;:,)]"
    r"|(?:here|anywhere|at all|whatsoever|of any kind|in any (?:form|way)|either|please"
    r"|by\s+(?:us|me|the\s+maintainers|the\s+project|this\s+project))\b"
    r"|(?:when|if|as long as|so long as|provided|unless|only|but|although|though|while|with)\b"
    r"|(?:in|for|from|on|within|across|to)\s+(?:this|our|the|any|all|your)\s+(?:\w+\s+)?"
    r"(?:project|repo\w*|codebase|code\s?base|community|organi[sz]ation|contributions?"
    r"|pull requests?|PRs?|patch(?:es)?|submissions?|commits?|code|issues?|work|development)\b"
    r"|for\s+(?:contributions?|code|development|contributing|submissions?|patches)\b))"
)
_BARE_SUBJECT = re.compile(
    rf"(?:^|[,;:(]\s*|\b(?:so|and|but|thus|therefore|hence|also)\s+){_BARE_LEAD}{_TERM_LIST}"
    r"(?:\s+(?:is|are|will\s+be|was|were|isn't|aren't|won't\s+be"
    r"|(?:must|may|should|shall|can|cannot|can't|will)\s+(?:not\s+|never\s+)?be)\s+"
    # "Copilot, Gemini, Claude: all permitted."
    r"(?:\w+\s+){0,2}?|\s*:\s*(?:all\s+|both\s+|strictly\s+)?(?:not\s+)?)"
    rf"{_STANCE}\b{_BARE_END}",
    re.IGNORECASE,
)
_BARE_OBJECT = re.compile(
    r"\b(?:we|I|this project|the project|our project|(?:the\s+)?maintainers?|this repo(?:sitory)?)"
    r"\s+(?:[\w'’]+\s+){0,3}?(?:accept|allow|permit|tolerate|want|welcome|encourage|merge|take|ban"
    rf"|forbid|prohibit|disallow|reject)s?\s+{_BARE_LEAD}{_TERM_LIST}{_BARE_END}"
    # "We have no problem with ChatGPT", "We are fine with Copilot", "Avoid ChatGPT"
    r"|\b(?:(?:have|see)\s+(?:no\s+(?:problems?|issues?|objections?|quarrel)|nothing)\s+(?:with|against|to)"
    r"|(?:are|am|is|['’]re|['’]m)\s+(?:\w+ly\s+)?(?:fine|ok(?:ay)?|happy|comfortable|cool|good|at\s+ease)\s+with"
    r"|(?:^|[.:;]\s+)(?:please\s+)?(?:avoid|stay\s+away\s+from|steer\s+clear\s+of|refrain\s+from))\s+"
    rf"{_BARE_LEAD}{_TERM_LIST}{_BARE_END}",
    re.IGNORECASE,
)
_BARE_NO = re.compile(rf"(?:^|[.:;(]\s*)no\s+{_TERM_LIST}{_BARE_END}", re.IGNORECASE)


_LABEL_ANSWER = re.compile(
    rf"^\W*(?P<what>{_TERM_LIST})\s*(?::|\s[-–—]\s)\s*(?:please\s+)?"
    r"(?:(?P<no>no(?:,?\s+(?:thanks|thank\s+you|please))?|nope|never|not\s+(?:here|allowed|welcome))"
    r"|yes|sure|fine|ok(?:ay)?|welcome|allowed)\W*$",
    re.IGNORECASE,
)


def _bare_rule(text: str) -> bool:
    """True when an AI term is the whole subject or object of a rule in ``text``."""
    return bool(_BARE_SUBJECT.search(text) or _BARE_OBJECT.search(text) or _BARE_NO.search(text))


# ------------------------------------------------------------------ clauses

# A contrast starts a new rule: "we don't accept AI-written issues, but AI-assisted
# pull requests are fine if you disclose them" is two rules. "But only if" and
# "but not" qualify the clause before them and do not start a new one.
_CLAUSE_BREAK = re.compile(
    r"\s*;\s+(?:however,?\s+)?|\s+[—–]\s+"
    r"|,?\s+(?:but|however|whereas)\b,?\s+"
    r"(?!(?:also|not|rather|instead|only|if|unless|when|as long as|so long as|provided)\b"
    # "however you like", "however small", "you can mention it, but you don't have to"
    r"|(?:you|they|we)\s+(?:\w+\s+)?(?:like|want|wish|prefer|please|choose|see\s+fit)\b"
    r"|(?:much|many|little|small|large|big|trivial|minor)\b"
    r"|(?:you|they)\s+(?:do\s+not|don['’]t|need\s+not)\s+(?:(?:have|need)\s+to\s*)?(?:$|[.!]))"
    r"|,\s+while\s+",
    re.IGNORECASE,
)
_NOT_A_BREAK_BEFORE = re.compile(r"\b(?:nothing|all|anything|everything|not only)$", re.IGNORECASE)


def _clauses(text: str) -> list[tuple[int, str]]:
    """The clauses of a sentence, split at a contrast, with where each begins."""
    spans = []
    start = 0
    for match in _CLAUSE_BREAK.finditer(text):
        if _NOT_A_BREAK_BEFORE.search(text, max(start, match.start() - 12), match.start()):
            continue
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    clauses = []
    for begin, end in spans:
        piece = text[begin:end]
        stripped = piece.strip()
        if stripped:
            clauses.append((begin + len(piece) - len(piece.lstrip()), stripped))
    return clauses


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    pattern: re.Pattern[str]
    # "term": the sentence itself must name AI. "context": the sentence, its
    # section heading or the file name must be about AI as an authoring tool.
    needs: str = "term"
    only_kind: str = ""


def _rule(
    rule_id: str, category: str, pattern: str, needs: str = "term", only_kind: str = ""
) -> Rule:
    return Rule(rule_id, category, re.compile(pattern, re.IGNORECASE), needs, only_kind)


# Who states a rule of the project: "we", "our policy", "the steering council".
# "We do not mind", "nothing stops you", "the ban no longer applies"
_PERMITS_WITH_A_NO = frozenset({"permit-not-banned", "permit-feel-free", "permit-ban-lifted"})
_BAN_LIFTED = re.compile(
    rf"\b(?:ban|prohibition|moratorium)\s+(?:on|of|against)\s+[^.;,]{{0,60}}?{_AI}[^.;,]{{0,30}}?\b(?:(?:is|was|has\s+been)\s+"
    r"(?:(?:now|finally|recently|since)\s+)?(?:gone|lifted|over|dropped|removed|withdrawn|repealed|abolished|ended|history)"
    r"|no\s+longer\s+(?:appl(?:y|ies)|exists?|holds?|(?:is\s+)?in\s+(?:force|effect|place)))\b"
    r"|\b(?:lifted|dropped|removed|withdrew|withdrawn|repealed|abolished|ended)\s+(?:the|our|its|this)\s+(?:\w+\s+)?"
    rf"(?:ban|prohibition|moratorium)\s+(?:on|of|against)\s+[^.;,]{{0,60}}?{_AI}",
    re.IGNORECASE,
)
# A label or a note that tells of the AI use: a plain one ("a short note in the description",
# "its own label") or one that names it ("the `ai-assisted` label"). A release note, a `ready`
# label and a statement of the problem do not.
_NOTE_PLAIN = (
    r"(?:an?|its\s+own|their\s+own|one)\s+(?:(?:short|clear|brief|visible|small|separate|special|extra|explicit|simple"
    r"|one-line|prominent|public|matching|distinct)\s+){0,2}(?:labels?|tags?|notes?|comment|line|disclaimer|statement|mention"
    r"|remark|marker|sentence|declaration)"
    r"(?:(?=\s*(?:$|[.;,:!)])|\s+(?:and|or|so\s+that|because|since|when|whenever|if)\b)"
    r"|\s+(?:in|on|to|at\s+the\s+(?:top|start|end|beginning|bottom)\s+of|under)\s+(?:the|its|their|your|each|every|that)\s+"
    r"(?:(?:pull|merge|commit|PR|MR)\s+)?(?:request|descriptions?|titles?|body|PRs?|MRs?|messages?|commits?|files?|headers?|summary"
    r"|text|code)\b"
    r"|\s+(?:that\s+says?|which\s+says?|saying|stating|to\s+say|that\s+states?)\s+(?:so|that|it|this|which|what|how|where)\b"
    r"|\s+(?:about|on|naming|listing|with)\s+(?:it|this|that|(?:the|any|every|each|which|what)\s+(?:AI|tools?|models?|assistants?)"
    rf"|(?:the\s+)?(?:use\s+of\s+)?(?:\w+\s+)?{_AI}(?:\s+(?:use|usage|tools?|help))?)\b)"
)
_NOTE_ON_AI = (
    r"(?:(?:an?|the|our|this)\s+|(?=[\[(`'\"]))(?:(?:label|tag|prefix|trailer|marker)\s+)?[\[(`'\"]*"
    rf"(?:{_AI}[\w-]*|(?:assisted|generated|created|written|co-?authored)-(?:by|with)\b)[\])`'\"]*"
    r"(?:\s+(?:labels?|tags?|notes?|trailers?|prefix|marker|disclaimer|statement|badge)\b"
    r"|\s+(?:as|for)\s+(?:an?|the|its|their)\s+(?:title\s+)?(?:prefix|label|tag)\b|(?<=[\])`'\"])(?=\W*$))"
    r"(?!\s+(?:from|by|automatically|unless)\b)"
)
# "In the description of your pull request": where a disclosure goes. The manual is no such place.
_PR_PLACE = (
    r"(?:in|on|at|to|into|under|within|inside|from)\s+(?:(?:the|your|a|an|each|every|its|their|that|this|any|our)\s+)?"
    r"(?:(?!(?:manual|docs?|documentation|changelog|release|readme|preview|guide|wiki)\b)[\w-]+\s+){0,4}?"
    r"(?:descriptions?|titles?|bod(?:y|ies)|messages?|commits?|PRs?|MRs?|requests?|comments?|issues?|summar(?:y|ies)|text"
    r"|templates?|headers?|top|beginning|start|threads?|letters?|notes?|submissions?|contributions?|forms?|reviews?"
    r"|discussions?|files?|code|changes?|trailers?|sections?|fields?|box(?:es)?|footers?|metadata|docstrings?|patch(?:es)?)\b"
)
# The verbs of "Check every line of it".
_LOOKS_AT = (
    r"(?:read|review|check|test|verify|understand|inspect|proof-?read|double-?check|go\s+(?:through|over)"
    r"|look\s+(?:at|over|through))(?:\s+(?:through|over))?"
)
_RULERS = (
    r"(?:we|I|maintainers|(?:this|the|our|these)\s+(?:(?:AI|LLM|core|current|steering|technical"
    r"|governing|project(?:['’]s)?|contribution|contributing|maintainer)\s+){0,2}?"
    r"(?:project|repo(?:sitory)?|polic(?:y|ies)|rules?|guidelines?|code\s+of\s+conduct|committee"
    r"|council|board|team|TSC|group|maintainers?|owners?))"
)
# Who can say "does not restrict AI tools" for the project: its people and rules, or a name.
# "The gateway does not restrict AI models" is about the product.
_SPEAKS_FOR_IT = (
    rf"(?:\b{_RULERS}|\b(?:this|the|our)\s+(?:community|organi[sz]ation|foundation|document|page|section|guide)"
    r"|(?:^\W*|(?<=[.;:,]\s)|(?<=\bbut\s)|(?<=\bthat\s))"
    r"(?!(?:It|This|That|These|Those|He|She|They|There|What|Which|Who|One|An?|The|Your|My|His|Her|Their|Its"
    r"|Nobody|Everyone|Someone|Nothing|Everything)\b)(?-i:[A-Z])[\w.-]*)"
    r"\s+(?:(?:also|still|now|currently|therefore|however|\w+ly)\s+)?"
)
_REFUSED = (
    r"(?:accepted|allowed|permitted|welcome[d]?|tolerated|merged|considered|acceptable"
    r"|authori[sz]ed|wanted)"
)
# What happens to a contribution that breaks a rule.
_SANCTION = (
    r"\b(?:ban(?:s|ned)?|clos(?:e|ed|es|ing)|reject\w*|remov\w+|block\w*|revert\w*|penalt\w+"
    r"|turn(?:s|ed|ing)?\s+(?:\w+\s+){0,3}?(?:away|down)"
    r"|consequences?|sanction\w*|grounds|unacceptable|zero[- ]tolerance|prohibit\w*|forbid\w*"
    r"|violat\w+|breach\w*|against\s+(?:the|our|these|this project's)\s+rules"
    r"|not\s+(?:\w+\s+)?(?:allowed|accepted|permitted|tolerated|welcome)"
    r"|(?:(?:will|can|may|shall|must)(?:\s+not|n['’]t)|won['’]t|cannot|can['’]t)\s+be\s+(?:\w+\s+)?(?:merged|accepted"
    r"|considered|reviewed|looked\s+at|submitted)"
    r"|(?:(?:do|will)\s+not|don['’]t|won['’]t|cannot|can['’]t)\s+(?:\w+\s+)?(?:accept|merge|take|submit|send|open"
    r"|review|consider|look\s+at))\b"
)
# After "AI may be used": nothing, a scope, or writing code in general.
_GENERAL_USE = (
    r"(?=\s*(?:$|[.!;,)]"
    r"|(?:in|for|when|while|on)\s+(?:this|our|the|your|any|all)?\s*(?:project|repo\w*|code\w*"
    r"|contribut\w+|development|coding|writing|programming|pull requests?|PRs?|patch\w*|changes"
    r"|work)\b"
    r"|to\s+(?:help\s+(?:you\s+)?)?(?:write|writ|generat|creat|develop|contribut|author|produc"
    r"|implement|cod|program)\w*\b))"
)
# "must not be committed", "should never be used".
_NOT_BE_DONE = (
    r"(?<!\bor )(?:must|may|should|shall|can|will)(?:\s*(?:not|n't)|\s+never)\s+be\s+(?:\w+\s+)?"
    r"(?:used|submitted|committed|merged|accepted|included|added|contributed|pushed|posted"
    r"|opened|sent|uploaded|incorporated|relied\s+(?:up)?on|introduced|checked\s+in)"
)
# Hedges, read one way in every rule. The first kind means "as a rule" or "probably": "will
# usually be closed" tells what happens to the next one, so a ban with it is a ban. The second
# kind means "some of the time" or "perhaps", and a ban with it is only shown. Beside a
# permission both kinds leave the question open.
_CASES = r"(?:\w+\s+)?(?:cases|situations|instances|circumstances)"
_AS_A_RULE = (
    r"(?:typically|usually|generally(?:\s+speaking)?|normally|commonly|ordinarily|routinely|customarily|habitually"
    r"|mostly|mainly|largely|primarily|chiefly|predominantly|principally|overwhelmingly"
    r"|for\s+the\s+most\s+part|most\s+of\s+the\s+time"
    r"|on\s+the\s+whole|in\s+general|as\s+a\s+(?:general\s+)?rule"
    r"|probably|presumably|(?<!more )(?<!less )likely"
    r"|(?:almost|nearly|virtually|practically)\s+(?:always|certainly)"
    rf"|in\s+(?:most|almost\s+all|nearly\s+all)\s+{_CASES}|in\s+all\s+(?:likelihood|probability))"
)
_SOME_OF_THE_TIME = (
    r"(?:sometimes|occasionally|often|frequently|regularly|rarely|seldom"
    r"|(?:hardly|scarcely|barely)(?:\s+ever)?"
    r"|possibly|perhaps|maybe|partly|partially|conditionally|provisionally|temporarily|tentatively"
    r"|selectively|sparingly|(?:more|less)\s+likely|at\s+times|on\s+occasion"
    r"|from\s+time\s+to\s+time|more\s+or\s+less|up\s+to\s+a\s+point"
    r"|(?:some|part|half|much)(?:\s+of)?\s+the\s+time|in\s+part"
    r"|to\s+(?:some|a\s+(?:certain|limited))\s+(?:extent|degree)"
    rf"|in\s+(?:many|some|certain|rare|few|special|exceptional|specific|selected|other)\s+{_CASES})"
)
# Small words that leave a rule as it is: "we will immediately close", "do not knowingly
# submit". The verbs in "-ly" are none of them, and neither is "only".
_ADVERB = (
    r"(?:(?!(?:on|re|app?|supp?|imp?|comp?|rep?|multip)ly\b)\w+ly|ever|even|also|just|still|now|yet"
    r"|always|then|thus|hence|therefore|hereby|too|both|all|please|first|again|instead|almost|nearly"
    r"|very|most|quite|more)"
)
# After a "not" these say something else: "not necessarily banned", "not fully accepted".
_NOT_QUITE = (
    r"(?:always|necessarily|automatically|blindly|immediately|instantly|all|both|often|just|simply"
    r"|merely|even|entirely|fully|completely|wholly|totally|universally|exactly|equally|strictly"
    r"|readily|easily|lightly|very|most|quite|more|almost|nearly)"
)
# What may stand between "do not" and the verb it forbids: "do not ever submit", "do not allow
# the use of", "do not try to use". Any other verb there takes the "not" for itself, and the
# sentence forbids nothing: "we do not discourage the use of AI tools", "you do not have to use
# AI tools", "we do not track the use of AI tools".
_BETWEEN = (
    r"(?:(?:under\s+(?:any|no)\s+circumstances?|in\s+any\s+(?:way|form|case)|at\s+any\s+(?:time|point|stage)"
    rf"|{_ADVERB}|only|the|an?|any|your|their|to|and|or|go|make|try|attempt|start|begin|continue|keep|bother"
    r"|dare|resort|copy|cut|take|allow|permit|accept|tolerate|condone|approve|authori[sz]e|of)\s+){0,3}?"
)
# Verbs that restrict. With a "not" in front they permit: "we do not limit the use of AI tools".
_RESTRICT = (
    r"(?:ban|forbid|prohibit|disallow|bar|block|outlaw|restrict|limit|curb|curtail|constrain|discourage"
    r"|oppose|object\s+to|disapprove\s+of|frown\s+(?:up)?on|look\s+down\s+(?:up)?on|penali[sz]e|punish"
    r"|police|regulate)"
)
_RESTRICTED = (
    r"(?:banned|forbidden|prohibited|disallowed|barred|blocked|outlawed"
    r"|(?:restricted|limited|confined)(?!\s+to\b)|curbed|curtailed|constrained|discouraged|opposed"
    r"|frowned\s+(?:up)?on|penali[sz]ed|punished|policed|regulated)"
)
_NOT_DOING = (
    r"(?:(?:do|does|will|would)\s+not|don['’]t|doesn['’]t|won['’]t|wouldn['’]t|never|no\s+longer)"
)
# "We do not actively discourage", but not "we do not always reject" or "not entirely banned".
_PLAINLY = (
    r"(?:(?:currently|presently|actively|explicitly|expressly|formally|officially|specifically|ever"
    r"|also|in\s+any\s+way)\s+)?"
)
_NOT_BE = (
    rf"(?:(?:is|are|was|were|being|be)\s+(?:(?:{_AS_A_RULE}|{_ADVERB})\s+)?(?:not|never|no longer)"
    r"|(?:isn't|aren't|won't be|wouldn't be|can't be|cannot be)"
    # not "may or may not be accepted"
    r"|(?<!\bor )(?:will|would|can|shall|should|may|must)\s+(?:not|never|no longer)\s+be)"
)
_RESTRICTED_VERB = (
    r"(?:use[sd]?|using|includ(?:e|es|ing)|contain(?:s|ing)?|incorporat(?:e|es|ing)"
    r"|submit(?:s|ting)?|contribut(?:e|es|ing)|generat(?:e|es|ing)|writ(?:e|es|ing)"
    r"|creat(?:e|es|ing)|produc(?:e|es|ing)|open(?:s|ing)?|post(?:s|ing)?|rely|employ(?:s|ing)?"
    r"|involv(?:e|es|ing)|send(?:s|ing)?|cop(?:y|ies|ying)|past(?:e|es|ing)"
    r"|author(?:s|ing)?|commit(?:s|ting)?|fil(?:e|es|ing))"
)
_AI_MADE_WORK = (
    rf"(?:{_AI}(?:[- ]{_MADE})?|(?:LLM|AI)(?:[- ]\w+)?)\s+(?:code|commits?|patch(?:es)?|PRs?"
    r"|pull\s+requests?"
    r"|changes|contributions?|submissions?|work|snippets?|functions?|fixes|content|material|slop|output|stuff)\b"
    r"|(?:code|commits?|patch(?:es)?|PRs?|pull\s+requests?|changes|contributions?|work|content|anything"
    rf"|output|stuff)\s+(?:that\s+)?(?:\w+\s+){{0,2}}?(?:by|with|from|using|of)\s+(?:\w+\s+){{0,2}}?{_AI}"
)
_SEND_VERB = (
    r"(?:add|push|share|bring|put|upload|attach|introduce|land|merge|provide|give|slip|sneak|drop|dump"
    r"|feed|offer|propose|present)(?:s|ing)?"
)
_REQUIRE = (
    r"(?:must|shall|should|need(?:s|ed)? to|have to|has to|required? to"
    r"|(?<!may )(?<!might )(?<!could )requires?|expect(?:ed|s)?"
    r"|ask(?:ed|s)?(?: that)?(?: you)?|insists?(?: that| on)?|please|always|mandatory)"
)

# "must not", "should never": the sentence forbids something, it does not require it.
_NOT_NEGATED = r"(?!\s+(?:not|never)\b)"
# What contributors send in, and who may write it.
_SENT_WORK = (
    r"(?:code|contributions?|patch(?:es)?|PRs?|pull\s+requests?|merge\s+requests?|MRs?|submissions?|commits?|changes"
    r"|work|everything|anything)"
)
_HUMANS = (
    r"(?:(?:an?\s+)?(?:real\s+|actual\s+)?(?:human(?:\s+being)?|person|human\s+author)"
    r"|humans|people|human\s+beings)"
)
# "Review", "test" and "check" as what someone does: not "a test", "the test suite",
# "request a review" or "test-only changes".
_CHECKS = (
    # "must have read what the AI wrote": what is read is checked with _IS_REVIEWED_BY_AUTHOR
    r"(?:\b(?:have|has)\s+(?:\w+ly\s+)?read\b|"
    r"(?<!\ba )(?<!\ban )(?<!\bthe )(?<!\bunit )(?<!\bnew )(?<!\bregression )(?<!\bone )"
    r"(?<!\bpass )(?<!\bcode )(?<!\bfor )(?<!\bunder )(?<!\bin )"
    r"\b(?:(?:review|test|check)(?:ed|ing)?(?![- ](?:only|suites?|cases?|coverage|plans?|files?"
    r"|runs?|data|results?|fixtures?|process|requests?|comments?|threads?|queue|steps?)\b)"
    rf"|understand\w*|verif(?:y|ies|ied|ying)|explain\w*|vouch\w*|validat(?:e|es|ed|ing)|{_WENT_OVER})\b)"
)
# "We have to review every one of them" is the maintainers' work. It asks nothing of a
# contributor, so the review rules do not read it.
_OUR_WORK = re.compile(
    # "before we look at them"
    r"\b(?:before|until|after|when|once|so\s+that)\s+(?:we|I|an?\s+(?:maintainer|reviewer)|(?:the\s+)?(?:maintainers?|reviewers?|team))"
    r"\s+(?:(?:can|will|may|even|start\s+to|begin\s+to|is|are)\s+)*(?:reviews?|reads?|looks?(?:\s+(?:at|into|over))?|checks?|tests?"
    r"|verif(?:y|ies)|examines?|inspects?|goes?\s+(?:over|through))\b"
    r"|\b(?:we|I|(?:maintainers?|reviewers?|committers?|moderators?|triagers?|team))\s+"
    r"(?:(?:also|still|then|now|always|often|really|just|all|first|simply|only|will|would|may|might"
    r"|usually|already|therefore|\w+ly)\s+){0,3}"
    r"(?:must|shall|should|need(?:s|ed)?\s+to|have\s+to|has\s+to|had\s+to|(?:are|is|be)\s+"
    r"(?:required|expected|responsible)\s+(?:to|for))\b(?:\s+be\s+(?:able|ready|prepared)\s+to\b)?",
    re.IGNORECASE,
)

RULES: tuple[Rule, ...] = (
    # ------------------------------------------------------------------ ban
    _rule(
        "ban-not-accepted",
        BAN,
        rf"{_AI}.{{0,220}}?\b{_NOT_BE}\s+(?:(?!{_NOT_QUITE}\b)(?:{_ADVERB}|{_AS_A_RULE}"
        r"|an?|being|considered|deemed)\s+)?"
        rf"(?:{_REFUSED}|ok(?:ay)?|fine)\b"
        # "allowed nowhere in this project", "neither welcome nor accepted"
        rf"|{_AI}.{{0,160}}?\b(?:is|are)\s+(?:\w+\s+)?{_REFUSED}\s+nowhere\b"
        rf"|{_AI}.{{0,160}}?\b(?:is|are)\s+neither\s+{_REFUSED}\s+nor\s+(?!(?:\w+\s+)?(?:banned|forbidden"
        r"|prohibited|disallowed|rejected|refused|discouraged)\b)"
        rf"|\bneither\b[^.;]{{0,60}}?{_AI}[^.;]{{0,120}}?\b(?:is|are|will\s+be)\s+(?:\w+\s+)?{_REFUSED}\b"
        # "... are not something we can accept", "... does not make it acceptable"
        rf"|{_AI}.{{0,160}}?\b(?:is|are)\s+not\s+(?:something|anything|what)\s+(?:that\s+)?(?:we|I)\s+(?:(?:can"
        r"|will|would|could|want\s+to|(?:are|am)\s+(?:able|willing)\s+to)\s+)?(?:accept|allow|merge|want"
        r"|take|permit|tolerate|welcome|review)\b"
        rf"|{_AI}.{{0,100}}?\bdo(?:es)?\s+not\s+make\s+(?:it|them|that|this)\s+(?:\w+\s+)?(?:acceptable"
        r"|welcome|ok(?:ay)?|fine|allowed|permitted)\b",
    ),
    _rule(
        "ban-we-do-not-accept",
        BAN,
        r"\b(?:do not|don't|does not|doesn't|will not|won't|would not|wouldn't|cannot|can't"
        r"|no longer|never)"
        # "We do not, under any circumstances, accept ..."
        r"(?:\s*,[^,.;]{1,40},)?\s+"
        rf"(?:(?:(?!(?:always|necessarily|often)\b){_ADVERB}|{_AS_A_RULE})\s+|\w+\s+(?:and|or)\s+"
        r"|under\s+(?:any|no)\s+circumstances?\s+)?"
        r"(?:(?:accept|allow|permit|merge|tolerate)\b.{0,180}?"
        r"|take\s+(?:\w+\s+){0,2}?(?:code|contributions?|patch\w*|PRs?|pull requests?|submissions?"
        r"|changes?|work)\b.{0,180}?"
        r"|(?:want(?!\s+to\b)(?!\s+(?:[\w'’-]+\s+){1,3}?to\s+(?:stop|avoid|give\s+up|quit|abandon|hide"
        r"|refrain|hesitate|feel|worry|ban|forbid|reject|fear|lose)\b)|review|consider|look\s+at)\s+"
        r"(?:[\w'’-]+\s+){0,5}?"
        r"|take\s+(?:any\s+|the\s+)?)"
        rf"{_AI}"
        rf"|\b(?:have|has)\s+never\s+(?:accepted|allowed|permitted|merged|taken|tolerated)\b.{{0,80}}?{_AI}"
        # "We are unable to accept AI-generated code", "we neither want nor accept"
        r"|\b(?:unable|not\s+able|not\s+willing|unwilling|not\s+prepared|not\s+in\s+a\s+position)\s+to\s+"
        rf"(?:accept|merge|take|allow|review|use|include)\b.{{0,100}}?{_AI}"
        r"|\b(?:we|I|maintainers)\s+neither\s+(?:accept|want|allow|permit|welcome|merge|take|tolerate)\s+nor\s+"
        rf"(?:accept|want|allow|permit|welcome|merge|take|tolerate|review|encourage|need)\b.{{0,80}}?{_AI}"
        r"|\b(?:we|I|maintainers|the\s+(?:maintainers|project|team))\s*(?:are|am|is|['’]re|['’]m)\s+(?:\w+\s+)?"
        rf"not\s+(?:\w+\s+)?interested\s+in\s+(?:\w+\s+){{0,3}}?{_AI}",
    ),
    _rule(
        "ban-forbidden",
        BAN,
        rf"{_AI}.{{0,220}}?(?<!not )(?<!n't )(?<!never )\b(?:is|are|will be|be)\s+"
        rf"(?:(?:(?:{_AS_A_RULE}|{_SOME_OF_THE_TIME}|{_ADVERB})\s+|\w+\s+(?:and|or)\s+){{0,2}}?"
        r"(?:forbidden|banned|prohibited|unacceptable|disallowed|off[- ]limits|unwelcome)\b"
        # "a hard no", "a no-go", "out of the question".
        r"|(?:an?\s+)?(?:(?:hard|firm|strict|definite|absolute)\s+)?no(?:[- ]go)?\b"
        r"(?=\s*(?:$|[.!,;:)]|for\s+(?:us|me|this|the)\b|here\b|in\s+this\b))"
        r"|not an option\b|out of the question\b|off the table\b"
        r"|against\s+(?:the|our|these|this\s+project's|the\s+project's)\s+(?:\w+\s+)?"
        r"(?:rules|polic(?:y|ies)|guidelines|terms|code\s+of\s+conduct)\b)"
        # "People who send us AI-generated code will be blocked."
        r"|\b(?:anyone|everyone|people|users?|accounts?|contributors?|authors?|those|you)\b"
        rf"[^.;]{{0,60}}?{_AI}[^.;]{{0,60}}?\bwill\s+be\s+(?:\w+\s+)?blocked\b"
        # "AI has no place in this codebase."
        rf"|{_AI}[^.;]{{0,60}}?\b(?:has|have)\s+no\s+(?:place|business)\b"
        # "Nothing that came out of a language model may be committed here."
        rf"|\bnothing\b[^.;]{{0,60}}?{_AI}[^.;]{{0,40}}?\b(?:may|can|should|will|is|gets?)\s+(?:be\s+)?"
        rf"(?:\w+\s+)?(?:committed|submitted|used|{_REFUSED})\b"
        # "ChatGPT, Copilot: forbidden."
        rf"|(?:{_TERM_LIST}|{_AI}(?:[- ]\w+){{1,5}})\s*:\s*(?:all\s+|both\s+|strictly\s+)?"
        r"(?:forbidden|banned|prohibited"
        r"|disallowed|not\s+(?:allowed|permitted|accepted|welcome))\b"
        # "Using an AI tool to write your patch is a reason for us to close it."
        rf"|{_AI}.{{0,160}}?\b(?:is|are)\s+(?:a\s+|an\s+)?(?:\w+\s+)?(?:reason|grounds|cause)\s+"
        r"(?:for\s+(?:us\s+)?)?(?:to\s+)?(?:clos|reject|declin|remov|revert|refus)\w*",
    ),
    _rule(
        # "Please leave AI tools switched off while you work on a patch for us"
        "ban-switch-off",
        BAN,
        rf"(?:\b(?:leave|keep|turn|switch)\s+(?:[\w'’-]+\s+){{0,3}}?{_AI}[^.;,]{{0,40}}?\b(?:off|disabled|closed)\b"
        rf"|\b(?:(?:turn|switch)\s+off|disable|deactivate)\s+(?:[\w'’-]+\s+){{0,3}}?{_AI})"
        r"[^.;]{0,30}?\b(?:when(?:ever)?|while|before|if)\s+(?:you(?:'re|’re)?\s+)?(?:\w+\s+){0,2}?(?:contribut|work|writ|prepar"
        r"|develop|cod(?:e|ing))\w*\b",
    ),
    _rule(
        "ban-forbids",
        BAN,
        rf"\b(?:{_RULERS}"
        rf"(?:'ll|’ll| will)?\s+(?:(?:{_AS_A_RULE}|{_SOME_OF_THE_TIME}|{_ADVERB}|shall|do|does|can"
        r"|must"
        r"|(?:have|has|need|needs|tends?)\s+to)\s+|\w+\s+(?:and|or)\s+){0,2}?"
        r"(?:forbids?|bans?|prohibits?|disallows?|outlaws?|rejects?"
        rf"|(?:refuses?|declines?)(?!\s+to\s+{_RESTRICT}\b)"
        r"|(?:have|has)\s+(?:\w+\s+)?(?:forbidden|banned|prohibited|disallowed)"
        r"|(?:(?:have|has)\s+)?(?:decided|voted|agreed|chose|chosen|resolved)\s+"
        r"(?:to\s+(?:forbid|ban|prohibit|disallow|reject|stop\s+(?:accepting|merging|taking))"
        r"|(?:not\s+to|to\s+not)\s+(?:accept|allow|merge|take)"
        r"|against\s+(?:(?:accepting|allowing|merging|taking|using|permitting)|(?:any|the|all)\s+(?:use|usage)\s+of)))"
        r"|there(?:'s|’s|\s+is)\s+(?:now\s+)?a\s+(?:\w+\s+)?ban\s+on"
        r"|(?:strictly|expressly|explicitly)\s+(?:forbids?|bans?|prohibits?|forbidden|prohibited|banned)"
        r"|forbidden to|prohibited to)\b"
        rf".{{0,160}}?{_AI}"
        # "We will block anyone who sends AI-generated pull requests."
        r"|\b(?:we|I|(?:the )?maintainers?)(?:'ll|’ll)?\s+(?:(?:will|shall|do|also)\s+){0,2}?"
        rf"block\s+(?:anyone|people|users|accounts|contributors|those)\b.{{0,80}}?{_AI}"
        # "We will close AI-generated pull requests."
        r"|\b(?:we|I|(?:the )?maintainers?)(?:'ll|’ll)?\s+"
        rf"(?:(?:will|shall|do|tend\s+to|{_AS_A_RULE}"
        rf"|{_SOME_OF_THE_TIME}|{_ADVERB})\s+){{0,3}}?(?:close|revert|delete|remove|block)\s+"
        rf"(?:(?:any|all|every|such|the|these|those)\s+)?(?:{_AI}|{_SENT_WORK}\s+(?:that\s+(?:is|are|was|were)\s+)?"
        rf"(?:\w+ly\s+)?{_MADE}\s+(?:by|with|using|via)\s+(?:an?\s+|the\s+)?{_AI})",
    ),
    _rule(
        # "Foo disallows AI-generated code", where Foo is this repository or its
        # owner. A sentence about another project's ban is not a rule here.
        "ban-project-forbids",
        BAN,
        r"(?:^|[\s(\"'])(?P<subject>[\w.-]+)\s+(?:forbids|bans|prohibits|disallows)\s+"
        rf"(?:[\w-]+\s+){{0,3}}?{_AI}",
    ),
    _rule(
        "ban-must-not",
        BAN,
        r"(?:\b(?:must|may|should|shall|can)(?:\s*(?:not|n't)|\s+never)"
        # "Nobody may submit code that came out of a language model."
        r"|\b(?:nobody|no(?:\s+|-)one|no\s+(?:contributor|author|submitter|person)s?)\s+"
        r"(?:may|can|should|shall|is\s+(?:allowed|permitted)\s+to))\s+"
        rf"{_BETWEEN}{_RESTRICTED_VERB}\b.{{0,180}}?{_AI}"
        # "Contributions must not be AI-generated", "Code must never be written by an LLM"
        rf"|\b{_SENT_WORK}\b[^.;:]{{0,80}}?\b(?:must|may|should|shall|can)(?:\s*(?:not|n't)|\s+never)\s+be\s+"
        rf"(?:\w+\s+){{0,2}}?(?:{_AI}[- ]?{_MADE}\b|{_MADE}\s+(?:\w+\s+){{0,2}}?(?:by|with|using"
        r"|via|through)\s+"
        rf"(?:[\w-]+\s+){{0,3}}?{_AI})"
        # "Contributions must be written without AI tools", "... written by hand, without AI"
        rf"|(?P<without>\b{_SENT_WORK}\b[^.;:]{{0,60}}?\b(?:must|should|shall|has\s+to|have\s+to|needs?\s+to)\s+be\s+"
        rf"(?:\w+ly\s+)?{_MADE}(?:\s+(?:by\s+(?:hand|you(?:rself)?|humans?|people|an?\s+(?:human|person))|yourself|manually))?"
        r"(?:\s+and|,)?\s+without\s+(?:(?:any|the)\s+)?(?:(?:help|use|aid|assistance|support|involvement)"
        rf"\s+(?:of|from|by)\s+)?(?:\w+\s+){{0,2}}?{_AI}(?![- ](?:disclosure|label|declaration)))"
        # "No part of a contribution may be generated by AI", "must be free of AI-generated code"
        r"|\b(?:none\s+of|no\s+(?:part|portion|line|piece|bit)s?\s+of|not\s+(?:a\s+single|one)\s+(?:part"
        r"|line|piece)\s+of)\b[^.;]{0,60}?\b(?:may|can|should|must|shall|will|(?:is|are)\s+(?:allowed"
        rf"|permitted)\s+to)\s+(?:be|come|contain|include|have)\b[^.;]{{0,40}}?{_AI}"
        r"|\b(?:must|should|shall|has\s+to|have\s+to|needs?\s+to)\s+be\s+(?:\w+\s+)?free\s+(?:of|from)\s+"
        rf"(?:[\w-]+\s+){{0,2}}?{_AI}",
    ),
    _rule(
        "ban-must-not-be-used",
        BAN,
        rf"{_AI}.{{0,160}}?\b{_NOT_BE_DONE}\b",
    ),
    _rule(
        "ban-do-not-submit",
        BAN,
        # "avoid" only as an instruction: "Please avoid", "Avoid ...", "best to avoid".
        r"(?:\b(?:do not|don't|(?<!have )(?<!has )(?<!had )(?<!'ve )never|refrain from)"
        r"(?:\s*,[^,.;]{1,40},)?"
        r"|(?:^|[.:;]\s+|\bplease\s+(?:\w+\s+)?"
        r"|\b(?:must|should|best to|asked to|(?<!not )(?<!n't )(?<!never )need to|try to)\s+)"
        rf"avoid)\s+{_BETWEEN}(?:{_RESTRICTED_VERB}\b"
        rf"|(?<=avoid )(?:the\s+use\s+of\s+)?(?={_AI}(?:\s+(?:tools?"
        r"|assistants?|assistance|agents?|use))?\s*(?:$|[.!,;]|(?:when|for|in|on|while)\s)))"
        rf".{{0,180}}?{_AI}"
        r"|(?:\b(?:do not|don['’]t|must not|may not|should not|cannot"
        rf"|never))\s+{_BETWEEN}{_SEND_VERB}\s+"
        rf"(?:us\s+)?(?:[\w'’-]+\s+){{0,3}}?(?:{_AI_MADE_WORK})"
        # "Do not let Copilot write your patch."
        r"|\b(?:do\s+not|don['’]t|never|must\s+not|should\s+not|may\s+not|cannot)\s+(?:ever\s+)?"
        r"(?:let|have|get|make|ask|tell|allow|permit|instruct)\s+(?:an?\s+|the\s+|your\s+|any\s+)?"
        rf"{_AI}(?:[- ]\w+)?\s+(?:to\s+)?(?:\w+ly\s+)?(?:write|generate|create|produce|author|draft"
        r"|code"
        r"|implement|prepare|do|make)\s+(?:(?:your|the|a|an|any|this|whole|entire)\s+){0,2}(?:code|patch(?:es)?"
        r"|pull\s+requests?|PRs?|contributions?|changes?|commits?|work|it)\b"
        r"(?=\s*(?:$|[.!,;:)]|(?:for|in)\s+(?:you|us|this|the|your|our)\b|and\b|or\b|here\b|at\s+all\b))",
    ),
    _rule(
        "ban-asked-not-to",
        BAN,
        r"\b(?:ask(?:s|ed|ing)?|request(?:s|ed|ing)?|urg(?:e|es|ed|ing)|expect(?:s|ed)?"
        r"|require[sd]?|instruct(?:s|ed)?|told|agree[sd]?)\s+(?:\w+\s+){0,3}?not\s+to\s+"
        rf"{_BETWEEN}{_RESTRICTED_VERB}\b.{{0,180}}?{_AI}",
    ),
    _rule(
        "ban-no-ai",
        BAN,
        r"(?:^|[\s(/*_\"'])no\s+(?:AI|LLMs?|generative (?:AI|tools?))\b"
        r"(?!\s*(?:co-?auth|review|bot|comment|slop|policy (?:yet|found)|was|were|has|is)"
        # "No AI label is required" and a quoted phrase to type are not bans.
        r"|[-\s]*(?:assist\w*[-\s]*|usage\s+|use\s+)?"
        r"(?:labels?|disclosure|statement|declaration|attribution|tags?|notice)\b"
        r"|(?:\s+\w+)?[\"”'])"
        r"|(?:^|[\s(/*_\"'])no\s+(?:pull requests?|PRs?|MRs?|contributions?|code|patch(?:es)?"
        r"|submissions?|commits?|snippets?|changes|content|output|functions?)\s+"
        rf"(?:[\w,'’-]+\s+){{0,5}}?{_AI}"
        # 'a "no generative AI" repository', "an AI-free project".
        rf"|[\"“]no[- ](?:\w+[- ]){{0,2}}?{_AI}[\"”]\s+(?:repository|repo|project|zone|policy|rule"
        rf"|codebase|stance)\b|{_AI}[- ]free\s+(?:repository|repo|project|zone|codebase)\b"
        # "a strict no-AI rule", "our no-LLM policy".
        rf"|\bno-(?:\w+-){{0,2}}?{_AI}\s+(?:repository|repo|project|zone|policy|rule|codebase"
        r"|stance)\b"
        # "No vibe-coded pull requests", "no Copilot code".
        rf"|(?:^|[\s(/*_\"'])no\s+{_AI}\s+(?:pull requests?|PRs?|MRs?|merge requests?"
        r"|contributions?|code|patch(?:es)?|submissions?|commits?|changes)\b"
        r"(?!\s+(?:\w+\s+){0,3}?(?:was|were|has|have|had|is|are)\b)"
        # "No Copilot-generated code, please." Not "no Copilot-written code was used".
        rf"|(?:^|[\s(/*_\"'])no\s+{_AI}[- ](?:generated|written|authored|produced|assisted"
        r"|created|made)\b(?!\s+(?:\w+\s+){0,3}?(?:was|were|has|have|had)\b)"
        # "No ChatGPT or Copilot may be used"
        rf"|(?:^|[\s(/*_\"':])no\s+(?:\w+\s+){{0,2}}?{_AI}(?:[- ]\w+)?(?:(?:\s*,\s*|\s+(?:or|and"
        rf"|nor)\s+)(?:\w+\s+)?{_AI}"
        r"(?:[- ]\w+)?){0,3}\s+(?:may|can|must|should|shall|will)\s+(?:ever\s+)?be\s+(?:used"
        r"|submitted|sent|accepted|merged)\b"
        # "no machine-generated code is accepted".
        rf"|(?:^|[\s(/*_\"':])no\s+(?:\w+\s+){{0,2}}?{_AI}(?:[- ]\w+)?(?:\s+\w+){{0,2}}?\s+"
        r"(?:is|are|will be|gets?)\s+(?:\w+\s+)?(?:accepted|allowed|permitted|welcome[d]?|merged"
        r"|tolerated|considered)\b",
    ),
    _rule(
        # "AI-generated PRs are closed on sight", "submissions made with AI
        # assistance will be rejected". What follows "closed" says how they are
        # closed, so qualifiers are looked for only up to that word.
        "ban-closed",
        BAN,
        # The AI phrase is the subject: "AI-assisted PRs that skip the template
        # will be closed" closes for another reason, so no "that" or "if" between.
        rf"{_AI}(?:\s*|[- ])(?:(?!(?:if|unless|when|where|because|since|then|so|while"
        rf"|and\s+(?:such|these|those|your|it|they))\b|{_AI})"
        r"[\w,/&'’()\"-]+\s+){0,12}?(?<!not )(?<!n't )(?<!never )"
        r"(?<!\bmay )(?<!\bmight )(?<!\bcould )(?<!\bcan )(?<!\bwould )"
        r"(?:will be|are|get|gets|is|be)\s+"
        rf"(?:(?:{_AS_A_RULE}|{_SOME_OF_THE_TIME}|{_ADVERB})\s+|\w+\s+(?:and|or)\s+){{0,2}}?"
        r"(?:closed|rejected|declined|refused|reverted|removed"
        r"|deleted|locked|turned\s+(?:away|down)|sent\s+back|thrown\s+(?:away|out)|discarded"
        r"|binned|ignored)\b",
    ),
    _rule(
        # The same answer in other words: "we turn away AI-written patches", "please keep
        # ChatGPT out of this project", "code from a chatbot goes straight to the bin".
        "ban-turned-away",
        BAN,
        rf"\b{_RULERS}\s+(?:(?:will|do|also|always|simply|just|politely|have\s+to|\w+ly)\s+){{0,3}}"
        r"(?:turn\s+(?:away|down)|send\s+back|throw\s+(?:away|out)|say\s+no\s+to|discard|ignore)\s+"
        rf"(?:[\w'’-]+\s+){{0,6}}?{_AI}"
        rf"|\b(?:keep|leave)\s+(?:[\w'’-]+\s+){{0,3}}?{_AI}(?:[- ]\w+){{0,5}}?\s+"
        r"(?:(?:well|far)\s+)?(?:out\s+of|away\s+from|outside)\s+(?!it\s+if\b)"
        rf"|\b(?:steer|stay|keep)\s+(?:well\s+)?(?:clear\s+of|away\s+from)\s+(?:[\w'’-]+\s+){{0,3}}?{_AI}"
        rf"|\bno\s+(?:room|place|space|home|use)\s+for\s+(?:[\w'’-]+\s+){{0,3}}?{_AI}"
        # "AI-generated code cannot go into this repository", "... goes to the bin"
        rf"|{_AI}[^.;]{{0,80}}?\b(?:cannot|can['’]t|must\s+not|may\s+not|does\s+not|do\s+not"
        r"|don['’]t|doesn['’]t|will\s+not|won['’]t)\s+(?:go\s+(?:in|into)|get\s+(?:in|into|merged)|enter"
        r"|belong|make\s+it\s+in|end\s+up\s+in|become\s+(?:a\s+)?part\s+of)\b"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:goes|go|land|lands|ends?\s+up)\s+(?:\w+\s+)?(?:to|in|into)\s+the\s+"
        r"(?:bin|trash|garbage)\b"
        # "Submitting LLM-written code gets you blocked", "... means that we close it"
        rf"|{_AI}[^.;]{{0,60}}?(?<!not )(?<!n't )(?<!never )"
        r"\b(?:(?:will\s+)?gets?|(?:will\s+)?means?(?:\s+that)?)\s+"
        r"(?:you|it|them|that|this|(?:your|the|a)\s+(?:\w+\s+){1,2}?)\s*(?:(?:is|are|will\s+be|being)\s+)?"
        r"(?:closed|rejected|declined|refused|blocked|banned|reverted|removed|turned\s+(?:away|down))\b"
        rf"|{_AI}[^.;]{{0,80}}?\b(?P<unread>(?:is|are|will)\s+(?:not|never)\s+(?:be\s+)?(?:\w+ly\s+)?"
        r"(?:reviewed|read|looked\s+at|triaged))\s*(?=$|[.!,;:]|(?:and|here|at\s+all|any\s?more"
        r"|by\s+(?:us|me|the\s+maintainers|anyone\s+here))\b)"
        # "Submitting AI-generated code may result in a ban"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:leads?|results?|ends?)\s+(?:to|in|with)\s+(?:an?|your|the|their)\s+"
        r"(?:\w+\s+){0,2}?(?:ban|block|rejection|closure|removal|suspension)\b"
        # "It is a problem if Copilot wrote the patch": the answer to a question.
        rf"|\b(?:it|that)\s+is\s+a\s+problem\s+(?:if|when|that)\b[^.;]{{0,60}}?{_AI}",
    ),
    _rule(
        # In a section or file about AI use: "All code must be written by a human", "We only
        # accept patches made by people". And "must be your own work, not the output of an AI".
        "ban-human-only",
        BAN,
        rf"\b{_SENT_WORK}\b[^.;]{{0,120}}?\b(?:must|has\s+to|have\s+to|needs?\s+to|should|shall|is\s+to|are\s+to)\s+be\s+"
        r"(?:(?!not\b)\w+\s+){0,2}?(?:human[- ](?:written|made|authored|created)|(?:written"
        r"|authored|produced"
        # "All PRs must be made by humans" is about who opens them.
        r"|typed|coded|done|(?<!PRs must be )(?<!requests must be )(?<!request must be )(?:made"
        r"|created))"
        rf"\s+(?:\w+\s+)?by\s+{_HUMANS})\b"
        r"|\b(?:we|I|maintainers|this\s+(?:project|repo\w*))\s+(?:(?:will|can|do)\s+)?(?:only\s+(?:accepts?|takes?|merges?|wants?"
        rf"|allows?|considers?|reviews?)|(?:accepts?|takes?|merges?|wants?|allows?)\s+only)\s+(?:\w+\s+){{0,2}}?{_SENT_WORK}\s+"
        rf"(?:that\s+(?:is|are|was|were)\s+)?(?:written|made|created|authored|produced|done)\s+(?:\w+\s+)?by\s+{_HUMANS}\b"
        rf"|\b{_SENT_WORK}\b[^.;]{{0,80}}?\b(?:must|has\s+to|have\s+to|needs?\s+to|should|shall)\s+be\s+(?:\w+\s+){{0,2}}?"
        r"(?:(?:own|original)\s+(?:\w+\s+)?(?:work|creations?|code)|original|human\b"
        r"|(?:hand[- ]?)?written|authored|produced)"
        r"[^.;]{0,60}?"
        rf"(?:,|\band\b|\()?\s*(?:and\s+)?not\s+(?:\w+\s+){{0,4}}?{_AI}(?![- ](?:assisted"
        r"|reviewed))",
        needs="context",
    ),
    _rule(
        "ban-zero-tolerance",
        BAN,
        # About AI contributions themselves, not about failing to disclose them.
        r"\bzero[- ]tolerance\b(?:\s+(?:policy|rule|stance|approach))?\s+"
        rf"(?:on|for|towards?|against|regarding)\s+(?:\w+\s+){{0,2}}?{_AI}",
    ),
    _rule(
        "ban-attest-no-ai",
        BAN,
        rf"\b(?:does not|doesn't|do not|don't)\s+contain\b.{{0,180}}?{_AI}"
        rf"|\b(?:I|we|you)\s+(?:have not|haven't|did not|didn't)\s+used?\b.{{0,100}}?{_AI}"
        # "By contributing you certify that no generative AI was used."
        r"|\b(?:certify|confirm|agree|promise|declare|affirm|assert|guarantee|attest|warrant)s?\s+(?:that\s+)?"
        rf"(?:[\w'’-]+\s+){{0,14}}?no\s+(?:\w+\s+){{0,2}}?{_AI}[^.;]{{0,30}}?\b(?:was|were|has\s+been|have\s+been"
        r"|is|are)\s+(?:used|involved)\b"
        # "I declare that this change was made without the help of AI"
        r"|(?P<without>\b(?:I|we)\s+(?:hereby\s+)?(?:certify|confirm|agree|promise|declare|affirm|assert|guarantee|attest"
        r"|warrant)\s+(?:that\s+)?[^.;]{0,80}?\b(?:written|made|created|produced|done|developed|wrote)\b[^.;]{0,40}?"
        r"\bwithout\s+(?:(?:the|any)\s+)?(?:(?:help|use|aid|assistance|support)\s+(?:of|from)\s+)?"
        rf"(?:\w+\s+){{0,2}}?{_AI})",
    ),
    _rule(
        "agents-must-not-open-prs",
        NARROW,
        # A plain "do not open PRs", not "do not open a PR against an issue that ...".
        r"\b(?:never|do not|don't|must not|may not|should not|shall not)\s+(?:\w+\s+){0,3}?"
        r"(?:open|create|submit|file|push|make)\b[^.;:!?]{0,60}?\b(?:pull requests?|PRs?)\b"
        r"(?=\s*(?:$|[.,;:!)]|on (?:your|their|its) own|yoursel\w+|themsel\w+|itself"
        r"|automatically|autonomously|directly|without|unless|under any|at all|unprompted"
        r"|or (?:push|merge|commit)))",
        needs="none",
        only_kind=KIND_AGENTS,
    ),
    _rule(
        "ban-not-allowed-to",
        BAN,
        r"\b(?:(?:are|is|am|be)\s+(?:not|never)\s+(?:\w+\s+)?(?:allowed|permitted|authori[sz]ed)"
        r"|it\s+is\s+(?:not\s+(?:allowed|permitted|acceptable|ok(?:ay)?)|forbidden|prohibited|banned))"
        rf"\s+to\s+(?:\w+\s+){{0,2}}?{_RESTRICTED_VERB}\b.{{0,180}}?{_AI}",
    ),
    _rule(
        # "If you used AI, do not submit": the rule follows its condition.
        "ban-if-then",
        BAN,
        rf"\b(?:if|when|where)\b[^.;]{{0,200}}?{_AI}[^.;]{{0,160}}?(?:,\s*(?:then\s+)?|\s+then\s+)"
        rf"(?:please\s+)?(?P<rule>(?:(?:we|I|the\s+maintainers|maintainers)\s+)?"
        rf"(?:do not|don't|never|won't|will not|cannot|can't|can not)\s+{_BETWEEN}"
        rf"(?:{_RESTRICTED_VERB}|want\s+(?:it|them|that|this)|accept\w*|merge\w*|take\s+(?:it|them))"
        # "... we will close it", "... it will be closed".
        r"|(?:we|I|the\s+maintainers|maintainers)\s+(?:(?:will|shall)\s+)?(?:(?!may\b|might\b|could\b|can\b"
        r"|not\b|never\b)\w+\s+)?(?:close|reject|decline|refuse|revert)"
        r"|(?:it|they|the\s+(?:PR|pull\s+request|patch|change|contribution))\s+(?:will|shall)\s+be\s+"
        r"(?:\w+\s+)?(?:closed|rejected|declined|refused|reverted))\b",
    ),
    # ----------------------------------------------------------- disclosure
    _rule(
        "disclose-must",
        DISCLOSURE,
        rf"\b{_REQUIRE}\b{_NOT_NEGATED}.{{0,100}}?\b(?:disclos\w+|declar\w+|reveal\w*)\b"
        # "We want to see a note about it in every pull request."
        r"|\b(?:do\s+not|don['’]t|never)\s+forget\s+to\s+(?:\w+\s+)?(?:disclose|declare|mention|say|state|note"
        rf"|tell\s+us|label|mark|list|name|credit)\b.{{0,80}}?{_AI}"
        r"|\b(?:we|I|(?:the\s+)?maintainers?|reviewers?)\s+(?:(?:would|['’]d)\s+)?(?:want|like|expect|need)"
        r"\s+(?:to\s+(?:see|find|have)\s+)?(?:a|an|one|some)\s+(?:\w+\s+)?(?:note|line|word|mention|label|tag"
        r"|sentence|remark|comment)\s+(?:about|on|saying|that\s+says|in\s+(?:the|every|each|your))\b"
        # "Pull requests must come with a note about AI use."
        rf"|\b{_REQUIRE}\b{_NOT_NEGATED}[^.;]{{0,60}}?\b(?:a|an)\s+(?:\w+\s+)?(?:note|line|label|tag|mention"
        rf"|comment|remark)\s+(?:about|on|saying|that\s+says|for)\s+[^.;]{{0,40}}?(?:{_AI}|\bit\b|\bthat\b|\bthis\b)"
        # "Every AI-assisted pull request needs a short note", "... must carry the `ai` label"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:needs?|requires?|(?:must|has\s+to|have\s+to|should|shall)\s+(?:have|carry|bear|get|include"
        rf"|contain|come\s+with|use)|needs?\s+to\s+(?:have|carry|bear|include|contain))\s+(?:{_NOTE_PLAIN}|{_NOTE_ON_AI}"
        r"|(?:an?|the|its|their)\s+(?:[\w`'’-]+\s+){0,3}?(?:labels?|tags?|notes?|trailers?|prefix|marker|disclaimer|statement"
        r"|comment|line)\b(?=[^.;:!?]{0,60}?\b(?:tools?|models?|assistants?|AI|LLM)\b))"
        # "They get the `ai-assisted` label"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:gets?|receives?|is\s+given|are\s+given)\s+{_NOTE_ON_AI}"
        # "Your description needs: the AI tools you used"
        r"|\b(?:needs?|requires?|(?:must|should|has\s+to|have\s+to)\s+(?:have|include|contain|list))\b[^.;]{0,60}?"
        rf"{_AI}(?:\s+(?:tools?|models?|assistants?))?\s+(?:that\s+)?you\s+(?:have\s+)?used\b"
        # "Every pull request states which model was used."
        r"|\b(?:pull\s+requests?|PRs?|MRs?|contributions?|commits?|patch(?:es)?|descriptions?|messages?|submissions?)"
        r"\s+(?:states?|names?|says?|lists?|mentions?|notes?|declares?|discloses?)\s+(?:which|what|the|any|whether|if"
        rf"|when|that|how)\b[^.;]{{0,30}}?(?:{_AI}|\b(?:models?|tools?|assistants?)\b)"
        # "Please let the reviewers know when AI was used."
        r"|\blet\s+(?:the\s+|your\s+)?(?:reviewers?|maintainers?|team|reader|everyone|people|others|me)\s+know\b"
        rf"[^.;]{{0,80}}?{_AI}"
        # "We want to know which AI tools you used."
        r"|\b(?:we|I|(?:the\s+)?maintainers?|reviewers?)\s+(?:want|need|would\s+like|have|like)\s+to\s+know\s+"
        rf"(?:(?:if|when|whether|how|where|that|about)\b[^.;]{{0,60}}?(?:{_AI}[^.;]{{0,30}}?\b(?:used|helped|wrote"
        rf"|involved|generated|written|assisted)\b|\byou\s+(?:have\s+|had\s+)?used?\b[^.;]{{0,30}}?{_AI}"
        rf"|\b(?:generated|written|produced|made|created|used)\b[^.;]{{0,20}}?{_AI})"
        rf"|(?:which|what)\s+(?:\w+\s+)?{_AI}[^.;]{{0,40}}?\bused?\b)",
        needs="context",
    ),
    _rule(
        "disclose-must-state",
        DISCLOSURE,
        # The verb has to follow the requirement closely and in its telling
        # sense: "mark it as", not "mark ready", and "note in the PR", not
        # "please note that".
        rf"\b(?:{_REQUIRE}|make\s+sure|be\s+sure|ensure)\b{_NOT_NEGATED}[^.;:!?]{{0,60}}?"
        r"\b(?:state[sd]?(?!\s+of\b)|mention\w*|indicat\w+|label\w*|acknowledg\w+|identif(?:y|ies|ied|ying)"
        r"|mark(?:ed)?|flag(?:ged)?|specif(?:y|ies|ied|ying)|tell us|say so|let\s+(?:us|me"
        r"|(?:the\s+)?(?:reviewers?|maintainers?|team))\s+know"
        r"|(?:name|list|say|give)\s+(?:the|which|what|every|each|any|all)\s+(?:\w+\s+)?"
        r"(?:tools?|models?|assistants?|agents?)"
        r"|say\s+(?:when|if|whether|that|where|which|what|how)\b"
        rf"|(?:add|include|leave|write|put|give|provide|attach)\s+(?:{_NOTE_PLAIN}|{_NOTE_ON_AI})"
        rf"|(?:add|include|write|put|note|document|report|record)\s+(?:it|this|that)\s+{_PR_PLACE}"
        r"|(?:add|include|write|put|give|provide)\s+the\s+names?\s+of\s+(?:the|your|each|every|any|all)\s+(?:\w+\s+)?"
        r"(?:tools?|models?|assistants?)"
        r"|not(?:e|es|ed)\s+(?:it|this|any|the use|your use|if|when|whether|in|which|that you)"
        # "Be upfront about it", but not "be honest about it when asked".
        r"|announc\w+|recogni[sz]able|identifiable|distinguishable"
        r"|describe\s+(?:its|their|your|the|this|that|any)\s+(?:\w+\s+)?(?:use|usage|involvement)"
        r"|transparent|(?:up[- ]?front|(?:open|honest|candid|forthcoming)\s+about)"
        r"(?![^.;]{0,40}?\b(?:when|if|once)\s+(?:you\s+are\s+|you're\s+)?asked)"
        r"|be\s+(?:clearly\s+)?(?:named|listed))\b"
        # "You must credit the tool", "contributors have to describe how AI was used"
        rf"|\b(?:{_REQUIRE}|make\s+sure|be\s+sure|ensure)\b{_NOT_NEGATED}[^.;:!?]{{0,60}}?"
        r"\b(?:describe|explain|record|document|credit|report|list|name|write\s+down|detail|give|provide|include|attach)\s+"
        r"(?:(?:the|your|its|their|any|all|every|each)\s+(?:\w+\s+){0,6}?(?:tools?|models?|use|usage|assistants?|prompts?"
        r"|extent|role|involvement)\b|(?:how|which|what|where|whether|when)\s+[^.;:!?]{0,60}?"
        rf"(?:{_AI}|\b(?:tools?|models?|assistants?|agents?)\b[^.;:!?]{{0,30}}?\b(?:used|wrote|helped|generated)"
        r"|\b(?:was|were|is|are|you)\s+(?:used?|generated)|\bit\s+(?:wrote|generated|helped|did))\b)"
        # "A note must be added to the description"
        rf"|\b(?:{_REQUIRE})\b{_NOT_NEGATED}\s+be\s+(?:\w+ly\s+)?(?:included|added|attached|provided|given)\b",
    ),
    _rule(
        "disclose-required",
        DISCLOSURE,
        # "Disclosure is optional" matches too and is read as an optional disclosure.
        r"\b(?:disclos(?:ure|ing)|declar(?:ation|ing)|telling\s+us|letting\s+us\s+know|mentioning"
        r"|stating|labell?ing|marking|flagging|tagging|transparency)\b.{0,60}?\b(?:required|mandatory"
        r"|necessary|needed|expected|optional|voluntary)\b"
        r"|\b(?:include|add|provide|fill in|complete)\b.{0,40}?\b(?:disclosure|disclaimer)\b"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:(?:needs?|requires?)\s+(?:an?\s+)?(?:\w+\s+)?(?:disclosure|disclosing)"
        r"|(?:is|are)\s+to\s+be\s+(?:\w+ly\s+)?(?:disclosed|declared|labell?ed|marked|stated|mentioned|documented))\b"
        # "AI use must be documented", "the use of AI has to be made visible"
        rf"|{_AI}(?:[- ]\w+)?\s+(?:use\s+|usage\s+|assistance\s+|help\s+|involvement\s+"
        rf"|tools?\s+)?{_REQUIRE}{_NOT_NEGATED}"
        r"\s+(?:be\s+)?(?:\w+ly\s+)?(?:documented|recorded|made\s+(?:visible|clear|known|public|apparent|obvious|plain)"
        r"|visible|obvious|apparent|evident|traceable|reported)\b"
        # "We expect transparency about AI use"
        r"|\b(?:we|I|maintainers?|this\s+project|the\s+project)\s+(?:\w+ly\s+)?(?:expects?|requires?|demands?|insists?\s+on"
        r"|asks?\s+for|needs?|wants?)\s+(?:(?:full|complete|some|your|more)\s+)?(?:transparency|openness|honesty|disclosure"
        rf"|candou?r)\s+(?:about|on|regarding|concerning|around|with|when|in)\b[^.;]{{0,60}}?{_AI}"
        # "A note about AI use is mandatory"
        r"|\b(?:notes?|statements?|remarks?|sentences?|lines?|comments?|declarations?|entr(?:y|ies)|paragraphs?)\s+(?:about|on"
        rf"|regarding|concerning|for)\s+[^.;]{{0,40}}?{_AI}[^.;]{{0,40}}?\b(?:is|are)\s+(?:(?:always|also)\s+)?(?:required|mandatory"
        r"|necessary|needed|expected|obligatory|compulsory)\b",
        needs="context",
    ),
    _rule(
        "disclose-imperative",
        DISCLOSURE,
        # "Before you open a pull request, disclose AI use.", "Read it first, and say that ..."
        rf"(?:^|[.:;]\s+|,\s+(?=and\s))(?:(?:{_ADDS}|regardless|whatever|whichever|due|because|since|these)\b"
        r"[^.;,]{1,80},\s+)?(?:(?:additionally|also|please|then|finally|always|and|clearly"
        r"|explicitly|openly|kindly),?\s+){0,3}"
        r"(?:disclose|declare|state|mention|indicate|label|mark|flag|tag|announce|own\s+up\s+to"
        r"|tell\s+(?:us|(?:the\s+|your\s+)?(?:reviewers?|maintainers?|team))"
        r"|be\s+(?:open|honest|upfront|up-front|transparent|candid|clear)\s+(?:with\s+us\s+)?(?:about|when|if)"
        # "Say in your pull request that you used AI", not "needless to say".
        r"|say\s+(?:(?:in|on)\s+(?:the|your|a|each)\s+(?:\w+\s+){0,2}?)?(?:that|whether|which|how)"
        r"|note\s+(?:in|on)\s+(?:the|your|a|each)\s+(?:\w+\s+){0,2}?(?:that|whether|which|how))\b"
        rf".{{0,120}}?{_AI}"
        # "Add a note when you had help from an AI", "leave a comment if an AI tool helped you"
        r"|(?<!not )(?<!n't )(?<!never )\b(?:add|leave|put|write|insert|attach|append)\s+(?:an?|one"
        r"|some)\s+(?:\w+\s+)?(?:notes?"
        r"|lines?|comments?|sentences?|remarks?|words?|paragraphs?|statements?|mentions?)\b[^.;]{0,60}?\b(?:if|when(?:ever)?"
        rf"|that|about|on|saying|whether)\b[^.;]{{0,60}}?{_AI}"
        # "Write in the description whether you used AI"
        r"|(?<!not )(?<!n't )(?<!never )\bwrite\s+(?:(?:in|on|into)\s+(?:the"
        r"|your)\s+(?:\w+\s+){1,3}?)?(?:whether|if|that|how"
        rf"|which)\b[^.;]{{0,60}}?{_AI}"
        # "Put [AI] in the title", "Start the title with AI:"
        r"|(?<!not )(?<!n't )(?<!never )\b(?:put|add|include|mark|write"
        r"|insert)\s+(?:[\w'’-]+\s+){0,4}?\W?"
        rf"{_AI}(?![- ](?:generated|written|authored|produced|created|made"
        r"|assisted))[^.;]{0,30}?\b(?:in|to|at"
        r"|on|into)\s+(?:the|your|each|every)\s+(?:\w+\s+){0,3}?(?:title|description|subject|message|body|top|name)\b"
        rf"|\b(?:prefix|start|begin|mark)\s+(?:the|your|each|every|their|its|any)\s+(?:\w+\s+){{0,3}}?(?:title|description|subject"
        r"|message)(?:\s+of\s+(?:the|your|each|every|its|their|any)\s+(?:\w+\s+)?(?:pull\s+requests?|PRs?|merge\s+requests?"
        rf"|MRs?|commits?|patch(?:es)?|changes?|contributions?))?\s+with\s+(?:\w+\s+){{0,2}}?\W?{_AI}",
    ),
    _rule(
        "disclose-label",
        DISCLOSURE,
        r"\b(?:apply|add|attach|use|set|include|put|mark|tag|flag)\b[^.;:!?]{0,80}?\b(?:labels?|tags?)\b"
        # "They need the `ai-assisted` label", "such patches get the tag AI"
        r"|\b(?:needs?|gets?|requires?|carry|carries|bears?|have|has|receives?|with)\s+(?:(?:an?|the|our|its|their|own|label"
        rf"|tag|prefix)\s+){{0,3}}\W?{_AI}(?:[- ](?:\w+[- ])?(?:{_MADE}|used"
        r"|involved))?\W{0,2}\s*(?:labels?|tags?"
        r"|prefix(?:es)?|markers?|flags?)\b"
        # "Their title should start with [AI]", "the title must have [AI] in front"
        r"|\b(?:titles?|subjects?(?:\s+lines?)?)\s+(?:\w+\s+){0,3}?(?:starts?|begins?|prefixed|carry|carries|contains?"
        r"|includes?|has|have|say|says)\s+"
        rf"(?:with\s+)?(?:(?:an?|the)\s+)?(?:\w+\s+)?\W?{_AI}"
        rf"|\b(?:has|have|need|needs|with)\s+\W?{_AI}\W?\s+in\s+(?:the|their|its)\s+(?:titles?|subject)\b",
    ),
    _rule(
        "disclose-trailer",
        DISCLOSURE,
        r"\b(?:Assisted-by|Generated-by|AI-assisted-by|Co-developed-by)\b"
        # A Co-authored-by trailer that has to name the model. One that must not
        # name it is a narrow rule.
        r"|(?<!not )(?<!n't )(?<!never )"
        r"\b(?:add|include|includes|use|ensure|must|should|requires?)\b"
        rf"[^.;]{{0,80}}?\bCo-authored-by\b[^.;]{{0,80}}?(?:{_AI}|\b(?:model|agent|tool|assistant)\b)"
        # "List AI tools in a Co-authored-by trailer", "do not remove the trailer that Claude adds"
        rf"|\b(?:add|list|name|credit|include)\b[^.;]{{0,40}}?{_AI}[^.;]{{0,40}}?\bCo-authored-by\b"
        r"|\b(?:add|include|put|write|append)\b[^.;]{0,30}?[\"'“‘`]"
        r"(?:generated|created|made|written|assisted)\s+(?:with|by)\b"
        r"|(?:\b(?:not|never)|n['’]t)\s+(?:remove|strip|delete|omit|drop|hide)\b[^.;]{0,60}?"
        r"\b(?:co-?author\w*|(?:assisted|generated)-by|trailers?|attribution)\b",
        needs="context",
    ),
    _rule(
        # In a template: "Which AI tools did you use?", "AI tools (required): which ones?"
        "disclose-question",
        DISCLOSURE,
        rf"\b(?:which|what)\s+(?:\w+\s+)?{_AI}[^.;?]{{0,40}}?\b(?:did|do|have|has|had|were|was)\b[^.;?]{{0,40}}?"
        r"\b(?:use[sd]?|involved|help(?:ed)?|involve[sd]?)\b"
        rf"|{_AI}[^.;?]{{0,40}}?\brequired\b[^.;?]{{0,10}}?:?\s+\W?(?:which|what|how|list|name|describe)\b"
        # "Did you use AI tools?", "Was any of this written by an LLM?"
        rf"|\b(?:did|have|has|was|were|is|are)\s+(?:you|any|this|the|parts?|some|an?|{_AI})(?!\w)[^.;?]{{0,60}}?"
        rf"{_AI}[^?]{{0,60}}\?"
        # "Were AI tools used?", "Did AI help you with this?"
        rf"|\b(?:did|have|has|was|were|is|are|does|do)\s+(?:(?:an?|any|some)\s+)?(?:\w+\s+)?{_AI}[^.;?]{{0,40}}?"
        r"\b(?:used|involved|help\w*|assist\w*|wr[io]t\w*|generat\w*|contribut\w*|produc\w*|creat\w*"
        r"|a\s+(?:part|hand))\b[^?]{0,60}\?"
        # "Does this pull request contain AI-generated code?"
        r"|\b(?:do|does)\s+(?:this|the|your|it|any)\b[^.;?]{0,40}?\b(?:contain|include|involve|have|use)\b[^.;?]{0,40}?"
        rf"(?:{_AI}[- ]{_MADE}|{_MADE}\s+(?:by|with|using)\s+(?:\w+\s+){{0,2}}?{_AI})[^?]{{0,60}}\?"
        # "Used an AI tool?", "Any AI help?", "AI used?"
        rf"|^\W*(?:(?:have\s+)?used|any)\s+[^.;?]{{0,30}}?{_AI}[^?]{{0,60}}\?|^\W*{_AI}\s+(?:\w+\s+)?used\s*\?"
        # "AI assistance used: yes / no"
        rf"|^\W*{_AI}(?:\s+(?:tools?|assistance|usage|use|used|involvement|involved|disclosure|models?)){{1,3}}\s*"
        r"(?:\([^)]{0,40}\)\s*)?:(?:\s*(?:yes|no|none|n/?a|[\[(_<.…/]|$))",
        only_kind=KIND_PR_TEMPLATE,
    ),
    _rule(
        "disclose-checkbox",
        DISCLOSURE,
        rf"{_AI}",
        only_kind=KIND_PR_TEMPLATE,
    ),
    _rule(
        # "Include a note that it was created by an AI agent", "provide a short
        # statement on how coding assistants were used".
        "disclose-statement",
        DISCLOSURE,
        r"\b(?:include|add|provide|give|put|leave|write)\s+(?:\w+\s+){0,3}?(?:note|notice|statement"
        r"|line|comment|remark|sentence|description|summary|explanation|details?|section|paragraph"
        r"|field|footer)"
        r"(?:\s+(?:on|of)|\b[^.;]{0,50}?\b(?:that|saying|stating|explaining|describing|about"
        r"|regarding|titled|called|named|headed))\b[^.;]{0,80}?"
        rf"(?:{_AI}|\b(?:how|which|whether|what)\b[^.;]{{0,40}}?\b(?:tools?|models?|agents?)\b)"
        r"|\b(?:include|add|provide|give|list|share|attach)\b[^.;]{0,60}?\b(?:the|your|all|any)\s+"
        r"prompts?\b",
    ),
    _rule(
        # "Don't hide it if Gemini wrote part of your change."
        "disclose-do-not-hide",
        DISCLOSURE,
        r"\b(?:do not|don't|never|must not|should not|shall not|may not)\s+(?:try\s+to\s+)?"
        rf"(?:lie\s+about\s+(?:\w+\s+){{0,3}}?(?:{_AI}|it\b)|hide|conceal|disguise|obscure|misrepresent|omit"
        r"|downplay|pass\s+(?:\w+\s+){0,3}?off"
        r"|keep\s+(?:it|this|that|them|your\s+(?:\w+\s+)?\w+)\s+(?:to\s+yourself|secret|quiet|hidden)"
        r"|(?:keep|stay|be)\s+(?:quiet|silent|shy|mum|secretive)\s+about|leave\s+it\s+out)\b",
    ),
    _rule(
        # "If AI tools were used, describe them": a question to answer in the PR.
        "disclose-if-used",
        DISCLOSURE,
        rf"\b(?:if|when|where|in case)\b[^.;]{{0,100}}?(?:{_AI}[^.;]{{0,100}}?"
        r"\b(?:used|involved|helped|assisted|contributed|generated|wrote|written|produced)\b"
        rf"|\b(?:use[sd]?|using|rel(?:y|ied|ies)\s+on|employ\w*|consult\w*)\b[^.;]{{0,60}}?{_AI}"
        # "If your patch was written by an LLM, name the model."
        r"|\b(?:written|generated|created|produced|drafted|made|coded|built|authored|developed"
        r"|prepared|translated|assisted|helped)\s+(?:\w+\s+){0,2}?(?:by|with|using|via|through|from)"
        rf"\b[^.;,]{{0,60}}?{_AI})"
        # A list of tools in brackets may come before the request.
        r"(?:[^.;(]|\([^()]{0,120}\)){0,60}?(?:,|:|\bthen\b|(?<=\)))\s*(?:then\s+)?(?:please\s+)?"
        r"(?:(?:also|briefly|clearly)\s+)?"
        # "Explain how you checked it" asks for review: see review-understand.
        r"(?:describe|list|explain\s+(?:how(?!\s+you\s+(?:\w+\s+)?(?:check|test|review|verif"
        r"|validat)\w*)|which|what|where|whether|why)|specify|document|detail"
        r"|note|state|mention|tell us|let us know|say (?:so|which|what|where|how)|disclose|declare"
        r"|indicate|name|identify"
        r"|(?:we|I|reviewers|maintainers)\s+(?:want|need|have|would\s+like)\s+to\s+(?:know|hear)"
        r"|(?:add|include|provide|give)\s+(?:\w+\s+){0,3}?(?:note|notice|statement|description"
        r"|disclosure|disclaimer|details?|summary|list)"
        # What is recorded, marked or added is read by _tells_something_else.
        r"|(?:be\s+(?:open|honest|transparent|up-?front|candid|clear)\s+(?:about|on))(?![^.;]{0,40}?\b(?:when|if|once)"
        r"\s+(?:you\s+are\s+|you['’]re\s+)?asked)|credit|record|mark|flag|label|tag|acknowledge|report|write|put|fill\s+(?:in|out)|attach|leave|add|include"
        r"|provide|give|announce|own\s+up\s+to)\b",
    ),
    _rule(
        # "Please explain how you used AI", "List the AI tools you used".
        "disclose-describe-use",
        DISCLOSURE,
        r"(?:^|[.:;?!]\s+)(?:(?:please|also|briefly|then|otherwise|additionally|finally),?\s+){0,3}"
        r"(?:(?:describe|list|explain|specify|document|detail|note|state|mention|tell us"
        # "List here: the tools", not "PLEASE NOTE: if you could not explain this"
        r"|let us know|name|identify)(?:\s+(?:here|below|the\s+following)\s*:?)?\s+(?:\w+\s+){0,3}?"
        r"(?:how|which|what|where|whether|when|if|the|any|all|every|each)\b"
        rf"[^.;]{{0,80}}?(?:{_AI}|\b(?:tools?|models?|assistants?|prompts?)\b[^.;]{{0,40}}?"
        r"\b(?:used|helped|wrote|involved|generated|suggested)\b)"
        # "For AI-written docs, name the tool." "Docs written with AI: name the tool."
        rf"|(?:(?:^|[.:;]\s+)(?:for|with|in|on)\b[^.;,]{{0,60}}?{_AI}[^.;,]{{0,60}}?,"
        rf"|{_AI}[^.;,:]{{0,60}}?:)\s+(?:please\s+)?"
        r"(?:disclose|declare|describe|list|specify|state|mention|name|identify|indicate)\s+"
        r"(?:which|what|the|any|all|every)\s+(?:\w+\s+)?(?:tools?|models?|assistants?|prompts?)\b"
        # "Tell us which tool and how", after a question about AI use.
        r"|(?:tell us|describe|list|name|specify|explain|state|mention|let us know)\s+"
        r"(?:\w+\s+){0,2}?(?:which|what)\s+(?:AI\s+)?(?:tools?|models?|assistants?|agents?|services?|products?)\b)",
        needs="context",
    ),
    _rule(
        # "Failing to disclose AI use may result in a ban": a penalty for hiding it.
        "disclose-not-hidden",
        DISCLOSURE,
        rf"(?:{_UNDISCLOSED.pattern})[^.;]{{0,120}}?{_SANCTION}"
        rf"|{_SANCTION}[^.;]{{0,120}}?(?:{_UNDISCLOSED.pattern})"
        # "Do not mark AI-generated code as your own", "never claim that a human wrote it"
        rf"|(?:\b(?:not|never)|n['’]t)\s+(?:mark|label|present|describe|declare|list|credit|sign|claim|say|state"
        rf"|pretend)\b[^.;]{{0,60}}?{_AI}[^.;]{{0,40}}?\b(?:(?:as|is|was)\s+)?(?:(?:your|their|his|her|my)\s+own\b"
        r"|human(?:[- ](?:written|made|authored|work))?\b|written\s+by\s+(?:you|a\s+human|hand))",
        needs="context",
    ),
    _rule(
        # "AI tools are banned for issues; for code, disclose them": the pronoun
        # stands for the AI use that the sentence names.
        "disclose-pronoun",
        DISCLOSURE,
        r"(?:^|[.:;,]\s+|\b(?:to|must|should|shall|please|and)\s+)"
        r"(?:(?:additionally|also|please|then|just|always|and|clearly|kindly|simply),?\s+){0,3}"
        r"(?:(?:you|contributors?|authors?|they)\s+)?"
        r"(?:(?:disclose|declare)\s+(?:it|them|this|that|so)|say\s+so"
        r"|be\s+(?:\w+\s+)?(?:open|honest|transparent|upfront|up-front|clear|candid)\s+(?:with\s+us\s+)?about\s+"
        r"(?:it|this|that|them)(?!\s*,?\s*(?:when|if|once)\s+(?:you\s+are\s+|you['’]re\s+)?asked)"
        r"|(?:label|flag|mention|acknowledge)\s+(?:it|them|this)"
        r"|(?:mark|tag|identify)\s+(?:it|them|this|these|that|those|the\s+\w+|your\s+\w+)\s+(?:\w+ly\s+)?as\s+such"
        r"|(?:disclose|declare|label|flag|mention|acknowledge|state|note)\s+"
        r"(?:its|their|such|that|this|any\s+such)\s+(?:use|usage|involvement)"
        # "Please say which one you used.", "Name the tool that helped you."
        r"|(?:(?:say|state|mention|note|name|specify|indicate|list|write|tell\s+(?:us|(?:the\s+)?reviewers?)"
        r"|let\s+(?:us|(?:the\s+)?reviewers?)\s+know)\s+(?:which|what)|name\s+the)"
        r"\s+(?:ones?|tools?|models?|assistants?|agents?)\s+(?:that\s+)?(?:(?:you|they|the\s+author)\s+(?:have\s+|had\s+)?used"
        r"|(?:was|were|has\s+been)\s+used|helped)\b(?!\s+(?:to\s+(?:build|compile|format|run|test|measure|profile|install)|for\s+the)\b)"
        # "Just tick the box below if you did."
        r"|(?:tick|check|mark|select)\s+(?:the|this|that)\s+(?:\w+\s+)?(?:box|checkbox|option)\b"
        r"[^.;]{0,30}?\bif"
        # "Yes, but tell us about it."
        r"|(?:tell\s+us|let\s+us\s+know)\s+(?:about\s+(?:it|this|that|them)|when\s+you\s+(?:do|did)"
        r"|(?:in|on)\s+(?:the|your)\s+(?:\w+\s+){0,2}?(?:descriptions?|pull\s+request|PR|commit|message|body|summary)"
        r"(?=\s*(?:$|[.,;!)]))"
        r"|that\s+you\s+(?:do|did|have|used))"
        # "Don't use AI, but let us know if you did."
        r"|(?:let\s+us\s+know|tell\s+us|mention\s+it|note\s+it)\s+if\s+(?:you\s+(?:did|have|had|do)"
        r"|so|it\s+(?:was|did)|they\s+(?:were|did)))\b"
        # "It must be labelled in the pull request."
        r"|(?:^|[.:;,]\s+)(?:and\s+)?(?:it|this|that|they|these|those)\s+(?:must|should|shall"
        r"|has\s+to|have\s+to|needs?\s+to|is\s+required\s+to|are\s+required\s+to)\s+be\s+"
        r"(?:\w+\s+)?(?:label+ed|disclosed|declared|marked|flagged|mentioned|noted|stated"
        r"|identified|tagged|acknowledged|called\s+out)\b"
        # "Using AI is OK. Hiding it is not."
        r"|\b(?:hiding|concealing|lying\s+about|keeping\s+(?:quiet|silent)\s+about|not\s+(?:disclosing|saying"
        r"|mentioning|telling\s+us(?:\s+about)?))\s+(?:it|that|this|so|them)\s+(?:is|are)\s+(?:not|never|un\w+"
        r"|forbidden|dishonest)\b",
        needs="context",
    ),
    # --------------------------------------------------------- human review
    _rule(
        # Only a tick box: see _REVIEW_BOX.
        "review-checkbox",
        REVIEW,
        rf"{_AI}",
        only_kind=KIND_PR_TEMPLATE,
    ),
    _rule(
        "review-understand",
        REVIEW,
        r"\b(?:must|shall|should|need(?:s|ed)? to|have to|has to|required? to|expect(?:ed|s)?"
        r"|ensure|make sure|responsible for|be\s+(?:ready|prepared|able)\s+to)\b"
        rf"{_NOT_NEGATED}.{{0,100}}?{_CHECKS}"
        # "We need you to review AI output", "we require that contributors verify it"
        r"|\b(?:ask|require|need|want|request|trust|rely\s+on)(?:s|ed)?\s+(?:that\s+)?"
        r"(?:you|(?:all\s+)?(?:contributors?|authors?|submitters?|developers?)|people|everyone"
        rf"|anyone)\s+(?:to\s+)?(?:[\w-]+,?\s+){{0,6}}?{_CHECKS}"
        # "We ask that all AI-written code is checked by its author."
        r"|\b(?:ask|require|insist|expect)(?:s|ed)?\s+that\s+[^.;]{0,60}?\b(?:is|are|be|has\s+been"
        r"|have\s+been)\s+(?:\w+\s+)?(?:reviewed|tested|checked|verified|validated|understood"
        r"|vetted)\b"
        r"|\b(?:unless|until|only\s+(?:\w+\s+){0,3}?(?:if|when|once|after)|as long as"
        r"|provided(?: that)?)"
        r"\s+(?:you|(?:its|the|their"
        r"|an?)\s+"
        r"(?:authors?|contributors?|submitters?|human|person)|someone|they)\s+(?:[\w,]+\s+){0,8}?"
        rf"(?:understands?|review\w*|verif\w+|test(?:ed)?|explain|check(?:ed)?|read|{_WENT_OVER})\b"
        # "We assume that you checked it."
        r"|\b(?:we|I|maintainers|reviewers)\s+(?:\w+\s+)?(?:assume|trust|presume|take\s+it)\s+(?:that\s+)?"
        r"(?:you|the\s+author|contributors)\s+(?:have\s+|has\s+)?(?:\w+\s+)?(?:reviewed|read|tested|checked"
        r"|verified|understood|understand)\b"
        # "Confirm that you reviewed it yourself."
        r"|\b(?:confirm|certify|affirm|attest)\w*\s+(?:that\s+)?(?:you|the\s+author)\s+"
        r"(?:have\s+|has\s+)?(?:\w+\s+)?(?:reviewed|read|tested|checked|verified|understood"
        r"|understand|vetted)\b"
        # "Explain how you tested it."
        r"|\b(?:explain|describe|say|show|tell\s+us)\s+how\s+you\s+(?:have\s+)?(?:\w+\s+)?"
        r"(?:reviewed|tested|checked|verified|validated)\b",
        needs="context",
    ),
    _rule(
        "review-responsible",
        REVIEW,
        r"\b(?:you|contributors?|authors?|submitters?|humans?|persons?|people|anyone|everyone"
        r"|whoever)\b.{0,60}?"
        r"\b(?:are|is|remain|remains|stay|bear|bears|take|takes|hold|holds|carry|carries|accepts?)\b.{0,40}?"
        r"\b(?:responsib\w+|accountab\w+|answerable|ownership)\b"
        # An instruction to the contributor, not "we take responsibility ...".
        r"|(?<!we )(?<!\bI )\btake\s+(?:full\s+|personal\s+|complete\s+)?"
        r"(?:responsibility|ownership)\b"
        # "AI can assist, but you own the code."
        r"|\b(?:you|contributors?|authors?|submitters?)\s+(?:(?:still|always|fully|alone|must|should|have\s+to)\s+){0,2}owns?\s+"
        r"(?:the|your|their|every|each|all|any|what(?:ever)?|it)\b(?!\s+(?:copyright|rights|licen[cs]e))"
        # "You vouch for every line", "you are the one who answers for it"
        r"|\b(?:you|contributors?|authors?|submitters?)\s+(?:(?:are|is)\s+the\s+(?:one|person)\s+(?:who|that)\s+"
        r"|(?:(?:still|always|must|should|personally|fully|have\s+to|need\s+to)\s+){0,2})"
        r"(?:vouch(?:es)?\s+for|answers?\s+for|(?:have\s+to|has\s+to)\s+answer\s+for|stands?\s+behind)\b"
        # "You are the author of what you submit."
        r"|\b(?:you|contributors?|submitters?)\s+(?:are|remain|stay)\s+(?:the\s+)?"
        r"(?:sole\s+|real\s+|actual\s+|only\s+)?authors?\s+of\b"
        # "The responsibility is yours", "... stays with the contributor"
        r"|\b(?:responsib\w+|accountab\w+)\s+(?:still\s+|always\s+|fully\s+)?(?:is|stays?|remains?|lies|rests?|falls?)"
        r"\s+(?:\w+ly\s+)?(?:yours\b|(?:with|on)\s+(?:you\b|(?:the|its|their|each)\s+(?:\w+\s+)?(?:authors?|contributors?"
        r"|submitters?|humans?|persons?|people)\b))",
        needs="context",
    ),
    _rule(
        "review-human-in-loop",
        REVIEW,
        r"\bhuman[- ]in[- ]the[- ]loop\b|\bhuman (?:review\w*|oversight|verification|approval)\b"
        r"|\b(?:reviewed|verified|checked|edited|approved)\b.{0,30}?\bby a (?:human|person)\b"
        r"|\bhumans?\b[^.;]{0,30}?\bin the loop\b"
        r"|\b(?:human|person|people|humans)\s+(?:must|should|has to|have to|needs? to|will"
        r"|is required to)\s+(?:\w+\s+)?(?:review|read|check|verify|approve|look at|vet|sign off)\b"
        # "if your user has inspected the diff"
        r"|\byour\s+(?:human|user|operator|owner)\s+(?:has|must|should|needs\s+to|has\s+to)\s+"
        r"(?:\w+\s+)?(?:reviewed?|read|checked?|approved?|inspect(?:ed)?|verif(?:y|ied)|look(?:ed)?\s+at)\b"
        # "A human maintainer must review", "the person you work for has to review".
        r"|\b(?:human|person)(?:\s+[\w'’-]+){1,4}?\s+(?:must|has to|needs to|is required to)\s+"
        r"(?:have\s+)?(?:\w+\s+)?(?:review(?:ed)?|check(?:ed)?|verif(?:y|ied)|approved?"
        r"|vet(?:ted)?|sign(?:ed)?\s+off)\b"
        r"|\bwithout\s+(?:a\s+|any\s+)?(?:human|person)(?:'s)?\s+(?:\w+\s+)?(?:review\w*|read\w*"
        r"|check\w*|approv\w+|look\w*|oversight|sign[- ]off|involvement)"
        r"|\bunless\s+a\s+(?:human|person)\b"
        # "AI-generated code requires a careful review by its author"
        rf"|{_AI}[^.;]{{0,60}}?\b(?:needs?|requires?|must\s+(?:have|get)|should\s+(?:have|get))\s+(?:an?\s+|your\s+)?"
        r"(?:\w+\s+){0,2}?(?:self-review|(?:review|check|reading|look)\s+(?:by|from)\s+(?:its|the|their)\s+"
        r"(?:own\s+)?(?:author|contributor|submitter|person))\b",
        needs="context",
    ),
    _rule(
        # "What is not allowed is sending us code you have never looked at", "unread AI
        # output is closed": a rule against sending what nobody has checked.
        "review-not-skipped",
        REVIEW,
        rf"(?:{_UNCHECKED})[^.;]{{0,120}}?{_SANCTION}|{_SANCTION}[^.;]{{0,120}}?(?:{_UNCHECKED})"
        r"|\b(?:do not|don['’]t|never|must not|may not"
        rf"|please\s+avoid)\s+(?:\w+\s+){{0,2}}?{_RESTRICTED_VERB}\b"
        rf"[^.;]{{0,80}}?(?:{_UNCHECKED})",
        needs="context",
    ),
    _rule(
        # "Read what the model wrote before you send it", "If you paste code from a chatbot,
        # run it first": an instruction to check AI output.
        "review-first",
        REVIEW,
        rf"\b(?:if|when(?:ever)?)\b[^.;]{{0,100}}?{_AI}[^.;,]{{0,80}}?,\s*(?:then\s+)?(?:please\s+)?(?:(?:always|first"
        r"|carefully)\s+)?(?:read|run|review|check|test|verify|understand|inspect|go\s+(?:through|over)"
        r"|look\s+(?:at|over|through)|know)\s+(?:through\s+|over\s+)?(?:it|them|that|this|the\s+(?:code|output"
        r"|result\w*|suggestions?|diff|change\w*)|what|every|all)\b"
        r"|(?:^|[.:;,]\s+)(?:(?:please|always|carefully|first|and|then|so)\s+){0,3}(?:read|review|check|test|verify"
        r"|understand|inspect|go\s+(?:through|over)|look\s+(?:at|over|through))\s+(?:through\s+|over\s+)?"
        # "Check what the AI wrote", "Review AI output carefully"
        rf"(?:(?:what|everything|anything|all|whatever)\s+(?:that\s+)?(?:the\s+|an?\s+|your\s+)?{_AI}\s+(?:\w+\s+)?"
        r"(?:wrote|writes|generat\w+|produc\w+|suggest\w*|gives?|gave|says?|did|does|creat\w+|returns?)\b"
        rf"|(?:all\s+|any\s+|the\s+|your\s+){{0,2}}{_AI}(?:[- ]{_MADE})?\s+(?:output|code"
        r"|suggestions?|changes|results?"
        r"|work|text)\b(?=\s*(?:$|[.!,;]|carefully|thoroughly|yourself|line\s+by\s+line|critically|manually|by\s+hand"
        r"|closely|like)))"
        rf"|(?:^|[.:;,]\s+)(?:(?:please|always|carefully|first|and|then|so)\s+){{0,3}}(?:read|review|check|test|verify"
        r"|understand|inspect|go\s+(?:through|over)|look\s+(?:at|over|through))\s+(?:through\s+|over\s+)?"
        rf"(?:(?:[\w'’-]+\s+){{0,4}}?{_AI}(?![- ]?(?:\w+\s+)?(?:polic|section|guid|rules|page"
        r"|document))"
        r"|it|them|every\s+line|all\s+of\s+it|what\s+(?:it|they|the\s+\w+)\s+\w+|(?:the|your|its|their|any|all)\s+"
        r"(?:\w+\s+)?(?:output|result\w*|suggestions?|diff|patch|changes?|answers?|code(?!\s+of\b)))\b[^.;]{0,80}?"
        r"\bbefore\s+(?:you\s+)?(?:\w+\s+)?(?:submit|send|open|commit|push|post"
        r"|contribut|propos|ask)\w*"
        # "Check every line of it", "go through the result yourself", "read the diff carefully"
        rf"|(?:^|[.:;,]\s+|\band\s+)(?:(?:please|always|carefully|first|then|so|but)\s+){{0,3}}{_LOOKS_AT}\s+"
        r"(?:(?:every|each|all\s+the|any)\s+(?:single\s+)?(?:lines?|changes?|parts?|suggestions?|word)\b"
        r"|all\s+of\s+it\b|what\s+(?:it|they)\s+(?:\w+\s+)?(?:tells?|told|gives?|gave|wrote|writes|says?|said|suggest\w*"
        r"|produc\w*|generat\w*)\b"
        r"|(?:it|them|the\s+(?:\w+\s+)?(?:code(?!\s+of\b)|outputs?|results?|diff|patch|changes?|suggestions?|answers?))\s+"
        r"(?:yourself|carefully|thoroughly|critically|closely|line\s+by\s+line|by\s+hand|manually|first|properly))"
        # "Send us something you stand behind", "only submit code you understand"
        r"|\b(?:send|submit|contribute|propose|share|open|push|commit|give)\w*\s+(?:us\s+)?(?:only\s+)?(?:[\w'’-]+\s+){0,3}?"
        r"(?:code|work|patch(?:es)?|changes?|something|things|lines|contributions?|pull\s+requests?|PRs?|what)\s+"
        r"(?:that\s+|which\s+)?(?:you|the\s+author)\s+(?:(?:have|can|could|also|fully|really|actually|personally)\s+){0,2}"
        rf"(?:understand|explain|stand\s+behind|vouch\s+for|reviewed|tested|checked|read|verified|{_WENT_OVER})\b",
        needs="context",
    ),
    _rule(
        "review-no-excuse",
        REVIEW,
        r"\b(?:acceptable|valid|sufficient) (?:response|answer|excuse|reason|explanation"
        r"|justification|defen[cs]e)\b|\b(?:is|are) (?:not|never) an? (?:answer|excuse)\b",
    ),
    _rule(
        # "Describe the problem in your own words", "descriptions must be human-written": about
        # written text, and no rule about code.
        "text-own-words",
        NARROW,
        r"\byour\s+own\s+(?:words|voice)\b"
        rf"|\b{_REQUIRE}\b{_NOT_NEGATED}[^.;]{{0,60}}?\bhuman[- ]written\b",
        needs="context",
    ),
    _rule(
        # "You can mention it, but you don't have to", "We do not ask which AI tools you used."
        "disclose-if-you-like",
        OPTIONAL,
        r"\b(?:you|contributors?|authors?)\s+(?:can|may|are\s+(?:free|welcome)\s+to)\s+(?:also\s+)?(?:mention"
        rf"|disclose|declare|note|say|state|tell\s+us|list|name)\b[^.;]{{0,60}}?{_AI}"
        r"|\b(?:we|I|maintainers|nobody)\s+(?:(?:do|will|does)\s+not|don['’]t|won['’]t|never|(?=asks))\s*(?:ask|need"
        r"\s+to\s+know|want\s+to\s+know|care)s?\s+(?:you\s+)?(?:which|whether|if|what|how|about|for)\b[^.;]{0,40}?"
        rf"{_AI}"
        rf"|{_AI}[^.;]{{0,80}}?\b(?:(?:do\s+not|don['’]t|need\s+not)\s+(?:have\s+to\s+|need\s+to\s+)?|no\s+need\s+to\s+)"
        r"(?:mention|disclose|declare|tell\s+(?:us|anyone|anybody)|say\s+(?:so|it|that))\b",
    ),
    # ----------------------------------------------------------- permission
    _rule(
        "permit-welcome",
        ALLOWED,
        rf"{_AI}.{{0,100}}?\b(?:is|are)\s+"
        r"(?:explicitly |generally |warmly |also |perfectly |all |both |still |always |certainly "
        r"|absolutely |completely |totally |(?:just )?as |equally |only |now )?"
        r"(?:welcome[d]?|allowed|permitted|encouraged|fine|ok(?:ay)?|acceptable|accepted"
        r"|tolerated)\b"
        rf"|{_AI}.{{0,100}}?\b(?:may|can)\s+(?:also\s+|still\s+)?be\s+used\b{_GENERAL_USE}"
        # "It's fine to use generative AI".
        r"|\b(?:it|that)(?:'s|’s|\s+is)\s+(?:\w+\s+)?(?:fine|ok(?:ay)?|acceptable|allowed|permitted"
        r"|alright|all\s+right)\s+(?:for\s+you\s+)?to\s+(?:\w+\s+)?(?:use|employ|rely\s+on|ask"
        rf"|consult|write|code|develop|contribute|work)\b.{{0,60}}?{_AI}"
        # "We are fine with AI-generated contributions."
        r"|\b(?:we|I|the\s+maintainers|maintainers|the\s+project)(?:'re|’re|\s+are|\s+am|\s+is)\s+"
        r"(?:\w+\s+)?(?:fine|ok(?:ay)?|happy|comfortable|alright|all\s+right)\s+with\b"
        rf".{{0,60}}?{_AI}"
        # "Copilot, Cursor, Claude: all permitted."
        rf"|(?:{_TERM_LIST}|{_AI}(?:[- ]\w+){{1,5}})\s*:\s*(?:all\s+|both\s+)?"
        r"(?:allowed|permitted|welcome|fine|ok(?:ay)?"
        r"|accepted)\b"
        # "Whether you write it by hand or with a chatbot is up to you."
        rf"|{_AI}[^.;]{{0,60}}?\bis\s+(?:entirely\s+|completely\s+|totally\s+)?(?:up\s+to\s+you"
        r"|your\s+(?:own\s+)?(?:call|choice|decision|business))\b"
        # "This project is open to AI-assisted contributions", "open to work by coding agents"
        r"|\b(?:is|are)\s+open\s+to\s+(?!discuss|talk|ideas?|feedback|question|suggestion)(?:[\w'’-]+\s+){0,4}?"
        rf"{_AI}"
        # "Contributors choose their own tools, and that includes LLMs", "whatever you like: vim,
        # a pencil, Claude"
        r"|\b(?:choose|pick|use|bring|select)\s+(?:your|their)\s+own\s+(?:\w+\s+)?(?:tools?|editors?|setup)\b"
        rf"[^.;]{{0,40}}?{_AI}"
        r"|\b(?:whatever|whichever|any)\s+(?:(?:\w+\s+){0,3}?(?:tools?|editors?)\s+)?(?:(?:that\s+)?(?:you|they)\s+)"
        rf"(?:\w+\s+)?(?:like|want|prefer|wish|choose)\b[^.;]{{0,60}}?{_AI}",
    ),
    _rule(
        "permit-we-allow",
        ALLOWED,
        rf"\b{_RULERS}\s+"
        r"(?:warmly |gladly |explicitly |do |now |also |generally |happily |only )?"
        rf"(?:welcome|allow|accept|permit|embrace|encourage|take|merge|love|enjoy|appreciate)s?\b"
        rf"(?P<what>.{{0,100}}?){_AI}"
        # "You can write the code yourself or have an AI tool write it"
        r"|\b(?:you|contributors?|authors?|people|anyone|everyone)\s+(?:may|can|are\s+(?:free|welcome|allowed)\s+to)\s+"
        rf"[^.;]{{0,60}}?\bor\s+(?:have|let|ask)\s+(?:\w+\s+){{0,2}}?{_AI}"
        # "We are happy for you to use Copilot"
        r"|\b(?:we|I|maintainers)\s*(?:are|am|['’]re|['’]m)\s+(?:\w+\s+)?(?:happy|glad|pleased|fine|ok(?:ay)?)\s+(?:for|with|if"
        r"|when)\s+(?:you|contributors?|people|anyone)\s+(?:to\s+use|using|use)\b"
        # "We are happy to take AI-generated patches."
        r"|\b(?:we|I|maintainers)\s*(?:are|am|['’]re|['’]m)\s+(?:\w+\s+)?(?:happy|glad|willing|pleased|open)\s+to\s+"
        rf"(?:take|accept|merge|receive|review|consider|see|have|get)\b(?P<taken>.{{0,80}}?){_AI}"
        r"|\b(?:you|(?:contributors?|authors?|people|anyone|everyone)(?:\s+(?:of|to|in|on)\s+(?:\w+\s+){1,3}?)?)\s*"
        r"(?:may|can|are free to|are welcome to|are allowed to"
        r"|are permitted to)\s+(?:also\s+)?(?:use\b(?P<used>.{0,60}?)"
        rf"|(?:send|submit|contribute|include|commit|paste)\s+(?:us\s+)?(?:\w+\s+){{0,5}}?){_AI}"
        # "You may write your patch with Copilot."
        r"|\b(?:you|contributors?|authors?|people|anyone|everyone)\s+(?:may|can|are\s+(?:free|welcome|allowed"
        r"|permitted)\s+to)\s+(?:also\s+)?(?:write|develop|prepare|produce|create|generate|draft|author|make"
        rf"|implement)\s+(?:[\w-]+\s+){{0,3}}?{_SENT_WORK}\b[^.;,]{{0,40}}?\b(?:with|using|via|through)\s+"
        rf"(?:[\w-]+\s+){{0,4}}?{_AI}"
        # "Coding agents may open PRs here."
        rf"|{_AI}[^.;]{{0,40}}?\b(?:may|can|are\s+(?:allowed|permitted|welcome|free)\s+to)\s+"
        r"(?:also\s+)?(?:(?:open|submit|send|file|contribute)\b|(?:create|author)\s+(?:\w+\s+){0,2}?"
        r"(?:PRs?|pull\s+requests?|merge\s+requests?|MRs?|issues?|patch(?:es)?|commits?|contributions?)\b)",
    ),
    _rule(
        # "The ban on AI-generated code is gone", "We have lifted our ban on AI tools"
        "permit-ban-lifted",
        ALLOWED,
        _BAN_LIFTED.pattern,
    ),
    _rule(
        "permit-not-banned",
        ALLOWED,
        rf"{_AI}.{{0,160}}?\b(?:is|are|was|were)\s*(?:not|n't|never|no\s+longer)\s+{_PLAINLY}{_RESTRICTED}"
        r"(?!\w)"
        rf"|{_AI}.{{0,160}}?\b(?:is|are)\s+neither\s+{_RESTRICTED}\s+nor\s+(?:{_RESTRICTED}|rejected)\b"
        # "We do not turn away patches written with AI", "... because AI was used"
        r"|\b(?:we|I|maintainers)\s+(?:(?:do|will|would)\s+not|don['’]t|won['’]t|never)\s+(?:turn\s+(?:away|down)|refuse|reject"
        r"|close|decline)\s+[^.;]{0,60}?(?:\b(?:just|only|simply|merely)\s+)?"
        r"(?:(?:(?<=turn away )|(?<=turn down ))[^.;]{0,60}?|\b(?:because|for\s+being"
        rf"|on\s+the\s+grounds)\b[^.;]{{0,60}}?){_AI}"
        rf"|\b(?:we|I|maintainers)\s+neither\s+(?:{_RESTRICT}|reject)\s+nor\s+(?:{_RESTRICT}|reject)\b"
        rf".{{0,60}}?{_AI}"
        rf"|{_AI}[^.;]{{0,60}}?\bis\s+(?:not\s+a|no)\s+(?:problem|issue)\b"
        # "We do not limit the use of AI tools", "we refuse to ban them"
        rf"|{_SPEAKS_FOR_IT}(?:{_NOT_DOING}\s+{_PLAINLY}|(?:refuse|decline)s?\s+to\s+)"
        rf"{_RESTRICT}\b(?P<what>.{{0,80}}?){_AI}"
        # "We do not stop anyone from using Copilot", "you are not prohibited from using AI"
        rf"|{_SPEAKS_FOR_IT}{_NOT_DOING}\s+{_PLAINLY}(?:stop|prevent|keep|deter)\s+(?:you|anyone|anybody|people"
        rf"|contributors?|authors?|developers?|them)\s+(?:from\s+)?(?:using|employing|working\s+with)\b.{{0,60}}?{_AI}"
        r"|\b(?:(?:you|contributors?|authors?|people|developers?)\s+(?:are|is)\s+(?:not|never)"
        rf"|(?:nobody|no\s+one)\s+is)\s+{_PLAINLY}(?:{_RESTRICTED}|prevented|stopped)\s+(?:from|in|for)\s+(?:using"
        rf"|employing|the\s+use\s+of|(?:your|their)\s+use\s+of|working\s+with)\b.{{0,60}}?{_AI}"
        # "We are not opposed to AI tools"
        r"|\b(?:we|I|maintainers|(?:this|the|our)\s+(?:project|team|maintainers))\s*(?:are|am|is|['’]re|['’]m)\s+"
        rf"not\s+(?:\w+ly\s+)?(?:opposed\s+to|against|hostile\s+to(?:wards?)?)\s+(?P<taken>.{{0,60}}?){_AI}"
        # "We have no objection to chatbots", "whether a model typed it makes no
        # difference", "we don't care if you use Copilot".
        rf"|\bno\s+objections?\s+(?:to|against)\b.{{0,60}}?{_AI}"
        rf"|\b(?:we|I)\s+(?:have|see)\s+no\s+(?:problems?|issues?)\s+with\b.{{0,60}}?{_AI}"
        rf"|\b(?:we|I)\s+have\s+nothing\s+against\b.{{0,40}}?{_AI}"
        rf"|(?P<frame>\b(?:(?:we|I)\s+(?:do\s+not|don['’]t)\s+mind|(?:nobody|no\s+one)\s+(?:\w+\s+)?minds"
        r"|(?:it|that|this)\s+is\s+(?:not\s+a|no)\s+problem\s+(?:if|when|that|for|to))\b[^.;]{0,60}?"
        rf"{_AI}(?:\s+(?:wrote|made|helped|generated|did)\b[^.;,]{{0,40}})?)"
        rf"|\b(?:have|has)\s+(?:never|not)\s+(?:banned|forbidden|prohibited|disallowed)\b.{{0,60}}?{_AI}"
        # "AI-assisted changes are treated like any other contribution."
        rf"|{_AI}(?!\s+(?:guid|polic|rule))(?:[- ]\w+){{0,5}}\s+(?:is|are)\s+treated\s+"
        r"(?:exactly\s+|just\s+)?(?:like\s+(?:any|every|all)|the\s+same|no\s+different\w*)\b"
        rf"|\b(?:do not|don't|won't|will not)\s+object\s+to\b.{{0,60}}?{_AI}"
        rf"|\bwhether\b[^.;]{{0,80}}?{_AI}[^.;]{{0,80}}?\b(?:makes?\s+no\s+difference|doesn't\s+matter"
        r"|does\s+not\s+matter|is\s+irrelevant|is\s+(?:entirely\s+|completely\s+|totally\s+)?"
        r"(?:up\s+to\s+you|your\s+(?:own\s+)?(?:call|choice|decision)))\b"
        r"|\b(?:(?:do not|don't)\s+care|(?:doesn't|does\s+not)\s+matter(?:\s+to\s+us)?)\s+"
        rf"(?:whether|if|how)\b[^.;]{{0,80}}?{_AI}",
    ),
    _rule(
        # "Feel free to use Copilot", "nothing stops you from using Gemini".
        "permit-feel-free",
        ALLOWED,
        r"\b(?:feel free to|go ahead and|(?:you're|(?:you|contributors?|authors?|people"
        r"|everyone) are) (?:free|welcome) to"
        r"|don't hesitate to"
        r"|do not hesitate to|(?:are|is) encouraged to)\s+(?:\w+\s+){0,2}?(?:use|using|employ\w*"
        r"|let|have"
        r"|try|ask|consult\w*|rely\s+on|lean\s+on|work\s+with|get\s+help\s+from)\b"
        rf".{{0,60}}?{_AI}"
        # "Half of this was written with Claude, so feel free to do the same."
        rf"|{_AI}[^.;]{{0,60}}?\buse\s+(?:it|them)\s+(?:as|if|however|whenever|when|where(?:ver)?|for\s+whatever)\s+"
        r"(?:you|it|they)\s+(?:\w+\s+)?(?:like|want|wish|prefer|please|see\s+fit|helps?|suits?|find)\b"
        rf"|{_AI}[^.;]{{0,60}}?\bfeel\s+free\s+to\s+(?:do\s+(?:so|it|that|the\s+same|likewise)|use\s+(?:it|them|one))\b"
        # "If a coding assistant helps you get there faster, great." The "if" frames
        # the permission and is not a condition on it.
        rf"|(?P<frame>\b(?:if|when|where)\b[^.;]{{0,100}}?{_AI}[^.;]{{0,80}}?,\s*(?:then\s+)?"
        r"(?:(?:that['’]s\s+|that\s+is\s+|it['’]s\s+|it\s+is\s+)?(?:great|fine|ok(?:ay)?|good|perfect|wonderful"
        r"|excellent|no\s+problem|go\s+for\s+it|go\s+ahead|all\s+good)\b"
        r"|(?:we|I)\s+(?:have\s+(?:no\s+(?:problems?|issues?|objections?)\s+(?:with|to)|nothing\s+against)\s+"
        r"(?:that|it|this)|(?:do\s+not|don['’]t)\s+mind(?:\s+(?:that|it|this|at\s+all))?"
        r"|(?:are|am)\s+(?:\w+ly\s+)?(?:fine|ok(?:ay)?|happy)\s+with\s+(?:that|it|this))(?=\s*(?:$|[.!]))"
        r"|you\s+are\s+(?:welcome|free)\s+to\s+(?:contribute|submit|send|open)\s+(?:it|them|this|that"
        r"|your\s+\w+)(?=\s*(?:$|[.!]))))"
        # "If you like, use Copilot."
        r"|\bif\s+(?:you\s+(?:like|want|wish|prefer)|it\s+helps(?:\s+you)?)\s*,\s+(?:just\s+)?use\s+"
        rf"(?:[\w'-]+\s+){{0,2}}?{_AI}"
        # "Use Copilot, Cursor, or anything else you like."
        rf"|(?:^|[.:;]\s+)(?:please\s+|just\s+|so\s+)?use\s+{_AI}[^.;]{{0,60}}?\b(?:or|and)\s+"
        r"(?:anything|whatever|whichever)\s+(?:else\s+)?(?:\w+\s+)?(?:you\s+)?(?:like|want|prefer"
        r"|wish|choose)\b"
        r"|\bnothing\s+(?:(?:in|about)\s+(?:this|our|the|these)\s+(?:\w+\s+){1,2}?|here\s+|to\s+)?(?:stops?|prevents?|keeps?)"
        r"\s+(?:you|anyone|contributors?|people)\s+(?:from\s+)?(?:\w+\s+)?(?:using|employing|working\s+with)\b"
        rf".{{0,60}}?{_AI}"
        # "Nothing here forbids the use of AI tools"
        r"|\bnothing\s+(?:(?:in|about)\s+(?:this|our|the|these)\s+(?:\w+\s+){1,2}?|here\s+)?"
        rf"(?:{_RESTRICT}s?|rules?\s+out)\s+[^.;]{{0,40}}?{_AI}"
        r"|\b(?:there (?:is|are) )?no (?:(?:restrictions?|limits?|ban|prohibition)\s+"
        rf"(?:on|against|about|for|regarding)|rules?\s+against)\s+(?:\w+\s+){{0,3}}?{_AI}"
        r"|(?:^|[.:;]\s+)(?:please\s+)?use\s+(?:whatever|any)\s+(?:\w+\s+){0,3}?"
        rf"(?:tools?|editors?|assistants?)\b.{{0,80}}?{_AI}",
    ),
)

# A tick box in a pull request template that states no AI was used.
_NO_AI_BOX = re.compile(
    rf"\b(?:does not|doesn't|do not|don't)\s+contain\b.{{0,180}}?{_AI}"
    rf"|\b(?:I|we)\s+(?:have not|haven't|did not|didn't)\s+used?\b.{{0,100}}?{_AI}"
    r"|\b(?:has|have|had|was|were|is|are)\s+not\s+(?:been\s+)?(?:\w+\s+){0,2}?"
    rf"(?:generated|written|produced|created|authored|made|assisted|drafted)\b.{{0,100}}?{_AI}"
    rf"|\b(?:is|are|was|were)\s+not\s+{_AI}[- ]?(?:generated|written|authored|assisted)\b"
    rf"|\bnot\s+by\s+(?:an?\s+)?{_AI}"
    rf"|\bno\s+(?:\w+\s+)?{_AI}[^.;]{{0,40}}?"
    r"\b(?:(?:was|were|has been|have been)\s+(?:used|involved)"
    r"|produced|wrote|written|generated|created|helped|assisted|contributed|touched)\b"
    # "written without AI", not "I could explain it without an assistant".
    rf"|\b(?:{_MADE}|wrote|write|did|done|coded|prepared)\s+(?:\w+,?\s+){{0,4}}?without\s+"
    rf"(?:\w+\s+){{0,3}}?{_AI}"
    r"|\b(?:no\s+(?:part|portion|line|piece|bit)s?|none|neither|nothing)\b[^.;]{0,80}?"
    r"\b(?:was|were|has been|have been|is|are)\s+"
    rf"(?:\w+\s+)?(?:generated|written|produced|created|authored|made|assisted)\b[^.;]{{0,60}}?{_AI}",
    re.IGNORECASE,
)
# "This file was generated by Copilot" describes the file and states no rule.
_ABOUT_FILE = re.compile(
    r"\bthis (?:file|document|guide|page|readme)\b[^.;]{0,60}?"
    r"\b(?:generated|written|created|maintained|produced|drafted)\b",
    re.IGNORECASE,
)
_WITHOUT_FOLLOWS = re.compile(r"\s*,?\s+without\b", re.IGNORECASE)
# "Closed without review" says that nobody will look at it.
_REFUSES_TO_REVIEW = re.compile(
    r"\s*,?\s+without\s+(?:(?:a|any|further|human|careful|full|proper|prior|even|us|being)\s+){0,3}"
    r"(?:review|reading|looking|consideration|discussion)\w*\b(?!\s+(?:by|from)\s+(?:you|the\s+(?:author|contributor)))",
    re.IGNORECASE,
)
_CONDITION_FOLLOWS = re.compile(r"\s*,?\s*(?:if|unless|when|until|where)\b", re.IGNORECASE)
# "Do X, otherwise your PR will be closed": the close is the penalty for not doing X.
_PENALTY_FOR_ANOTHER_RULE = re.compile(r"\b(?:otherwise|or else)\b", re.IGNORECASE)
# "Read the section on AI-generated code": the AI phrase names a part of the document.
_NAMES_A_SECTION = re.compile(
    r"\b(?:read|see|consult|refer\s+to|check\s+out|look\s+at|follow)\s+"
    r"(?:(?:the|our|this|its|a)\s+)?(?:(?:section|part|chapter|page|policy|guidelines?|guide"
    r"|rules|notes?|document)\s+(?:on|about|for|titled|called|named|regarding)\s+)?"
    r"(?:the\s+)?[\"'“‘]?$",
    re.IGNORECASE,
)
# In a file written for coding agents every sentence is about AI use, but only
# rules that name a human or an AI trailer are safe to apply without more context.
_AGENT_FILE_RULES = frozenset({"review-human-in-loop", "disclose-trailer"})
# A disclosure rule in a file for coding agents is about AI use when the sentence
# or its heading names a disclosure: "Always add a disclosure line to the PR".
_AGENT_DISCLOSURE = re.compile(
    r"\b(?:disclos\w+|disclaim\w*|Assisted-by|Generated-by|AI-assisted-by)\b"
    # "Agents must identify themselves as AI".
    r"|\bidentif\w+\s+(?:\w+\s+){0,2}?as\s+(?:an?\s+)?(?:AI|LLM|bot|agent|machine)\b",
    re.IGNORECASE,
)
# A section of a pull request template or agent file headed "AI disclosure".
_DISCLOSURE_HEADING = re.compile(
    rf"{_AI}[^.;]{{0,40}}?\b(?:disclos\w+|declar\w+|transparen\w+)"
    rf"|\b(?:disclos\w+|declar\w+)\b[^.;]{{0,40}}?{_AI}",
    re.IGNORECASE,
)
# "the AI policy", "the AI section of the template": the AI term names a
# document, so a rule about it is not a rule about AI use.
_NO_HYPHEN = re.compile(r"\bno-(?:\w+-){0,2}$", re.IGNORECASE)
_DOCUMENT_AFTER = re.compile(
    r"[- ]?(?:polic(?:y|ies)|section|guidelines?|guidance|rules|disclosure|statement|template"
    r"|checklist|questions?|FAQ|page|document)\b",
    re.IGNORECASE,
)
# "It is not acceptable to use AI tools to:" leaves what it forbids to the list
# that follows, so it is not a ban on its own. Its items are read with it.
_LIST_LEAD = re.compile(
    r"(?:\b(?:to|for|by|that|which|who|if|when|where|with|in|on|from|of|like|including"
    r"|such as)|\b(?:the following|as follows|these|below|listed)\b[^:]{0,200})\s*:\s*$",
    re.IGNORECASE,
)
# "Our product includes an AI assistant": the project's own features.
_PRODUCT_TALK = re.compile(
    # A part of a game: "AI: the computer opponents are hopeless at sieges."
    r"\b(?:computer|AI)[- ](?:controlled\s+)?(?:opponents?|players?|enem(?:y|ies)|units?"
    r"|factions?)\b"
    r"|\b(?:pathfinding|behaviou?r\s+trees?|NPCs?|difficulty\s+(?:levels?|settings?))\b"
    r"|\bthe\s+AI\s+(?:of|for)\s+(?:the|our|its|each|every)\b|"
    r"\b(?:our|the|this)\s+(?:product|app|application|library|software|service|platform|framework"
    r"|engine|game|server|client|plugin|extension|module|package|editor|website|site|SDK|API|CLI)\s+"
    r"(?:\w+\s+){0,2}?(?:includes?|has|have|provides?|offers?|supports?|ships?|integrates?|contains?"
    r"|exposes?|implements?|features?|comes with|lets you|allows you)\b",
    re.IGNORECASE,
)
# "The assistant inside our product may not be used for medical data" is about a
# feature of the project's product, not about how contributions are written.
_IN_PRODUCT = re.compile(
    # "the AI opponent", "patches for the AI engine", "our chatbot"
    r"\b(?:LLM|ML|GPT|chatbot)[- ](?:benchmarks?|evals?|clients?|servers?|providers?|wrappers?"
    r"|adapters?|connectors?"
    r"|endpoints?|modules?|backends?|engines?|packages?|crates?|components?)\b"
    r"|\bAI[- ](?:benchmarks?|evals?|clients?|servers?|adapters?|connectors?|opponents?|players?"
    r"|enem(?:y|ies)|engines?|modules?|subsystems?|backends?"
    r"|components?"
    r"|behaviou?rs?|pathfinding|factions?|difficulty|crates?|packages?|endpoints?|characters?|companions?"
    r"|(?:bots?|units?)\s+(?:in|of|for)\s+the\s+game)\b"
    r"|\bour\s+(?:\w+\s+)?(?:AI\s+)?(?:assistants?|agents?|models?|chatbots?|(?:AI\s+)(?:features?|bots?"
    r"|integrations?|plugins?|services?|products?))\b"
    rf"|\b(?:the|our|this|its)\s+(?:\w+\s+)?{_AI}(?:\s+(?:assistants?|agents?|models?|bots?|chatbots?|features?"
    r"|integrations?))?\s+(?:inside|within|built\s+into|bundled\s+with"
    r"|shipped\s+with|integrated\s+(?:in|into|with)|powering|behind|in|of)\s+(?:our|the|this)\s+"
    r"(?:product|app|application|service|platform|software|website|site|editor|extension|plugin"
    r"|API|SDK|CLI|game|engine)\b",
    re.IGNORECASE,
)
# The rules read only the last clause of a lead-in: "When you use AI tools, make
# sure that:" gives "make sure that:", and "Follow the policy: <link> I used AI
# for:" gives "I used AI for:".
_LEAD_CLAUSE = re.compile(r",\s+|:\s+(?=\S)")
# A line that is only a file name, such as a link file that holds its target.
_ONLY_A_PATH = re.compile(r"^[\w./-]+\.(?:md|markdown|txt|rst|adoc|org)$", re.IGNORECASE)
_MAINTAINERS_ACT = re.compile(
    r"\b(?:maintainers?|we|reviewers?|triagers?|moderators?|the (?:core )?team|a bot|bots)\s+"
    r"(?:(?:will|may|might|can|could|would|then|also|sometimes|usually)\s+)*"
    r"(?:apply|add|attach|set|put|use)\b",
    re.IGNORECASE,
)
# A list item that is the whole job: "submit code", "write pull requests".
_GENERAL_PURPOSE = re.compile(
    r"\W*(?:to\s+)?(?:writ\w+|generat\w+|creat\w+|produc\w+|submit\w*|author\w*|open\w*|send\w*"
    r"|contribut\w+|develop\w*|implement\w*|cod(?:e|ing))\s+(?:\w+\s+){0,2}?(?:code|patch\w*|PRs?"
    r"|pull requests?|contributions?|changes?|commits?|features?|fixes?)\b",
    re.IGNORECASE,
)
# "AI code is not allowed, except in tests": a ban with an exception is shown and
# does not decide the verdict.
_EXCEPTION = re.compile(
    r"\b(?:except(?:\s+(?:for|in|when|where|if))?|apart from|other than|with the exception of"
    r"|excluding|save for|aside from|by default)\b",
    re.IGNORECASE,
)
# A condition that narrows "if you used AI": "if you cannot explain it", "if
# most of it was generated", "if you can't guarantee its provenance".
_IF_QUALIFIED = re.compile(
    r"\b(?:not|never|cannot|unable|without|unless|fail\w*|only|more than|most(?:ly)?|majority"
    r"|entire(?:ly)?|full(?:y)?|whol(?:e|ly)|complete(?:ly)?|large|significant|substantial"
    r"|primarily|mainly|heavily|blindly|guarantee|explain|understand|review\w*|verif\w+"
    r"|test(?:ed|ing)?"
    r"|un(?:reviewed|verified|tested|checked|edited))\b|n't\b",
    re.IGNORECASE,
)
# "If you use AI and ignore our questions, the PR will be closed" has a second
# condition, so it is not a ban on AI use.
_SECOND_CONDITION = re.compile(
    r"\b(?:if|when(?:ever)?|where|in case)\b[^.;]{0,200}?\b(?:and|but)\s+(?:then\s+)?"
    r"(?:(?:you|it|they|there|this|that)\b"
    r"|(?:the|your|an?|its|our|their|any|no)\s+(?:[\w-]+\s+){1,4}?(?:is|are|was|were|has|have|does"
    r"|do|did|looks?|seems?|appears?|fails?|cannot|\w+n't)\b"
    r"|(?:ignor|refus|skip|leav|forget|fail|break|violat|spam|do|did|have|are|were)\w*\b)",
    re.IGNORECASE,
)
# "If you did not use AI, delete this section" is a condition, not a statement.
_FORM_FIELD = re.compile(
    r"\b(?:sections?|fields?|forms?|answers?|descriptions?|summar(?:y|ies)|titles?)\b",
    re.IGNORECASE,
)
_IS_REVIEWED = re.compile(
    r"\b(?:is|are|gets?)\s+(?:\w+\s+)?(?:reviewed|verified|checked|edited|approved)\b",
    re.IGNORECASE,
)
_MONEY = re.compile(
    r"\b(?:donations?|sponsor\w*|funding|funds|money|investments?|payments?)\b", re.IGNORECASE
)
_NAMES_CODE = re.compile(r"\b(?:code|patch(?:es)?|contributions?)\b", re.IGNORECASE)
_CREDIT_PLACE = re.compile(
    r"\b(?:metadata|trailers?|co-?author\w*|attributions?|signatures?|footers?|commit\s+(?:messages?|log|history))\b",
    re.IGNORECASE,
)
# "I want to be honest about it": not asked of the contributor.
_WE_WANT_TO = re.compile(
    r"\b(?:we|I)(?:['’]d|\s+would)?\s+(?:\w+\s+)?(?:want|like|wish|have|need|try|aim|hope|promise|going)\s*$",
    re.IGNORECASE,
)
_IF_BEFORE = re.compile(r"\b(?:if|unless|whether|when|in case)\b[^,;:]{0,200}$", re.IGNORECASE)
# "The code has not yet been reviewed by a human" says that no review happened.
_NO_REVIEW_YET = re.compile(
    r"\b(?:not|never)\s+(?:yet\s+)?(?:been\s+)?(?:\w+\s+)?(?:reviewed|verified|checked|edited"
    r"|approved)\b|\bhuman\s+review\b[^.;]{0,40}?\b(?:has|have|had)\s+(?:not|never)\b"
    r"|\bno\s+human\s+review\b",
    re.IGNORECASE,
)
_RULE_WORD = re.compile(
    r"\b(?:must|should|shall|needs?|required?|expect\w*|ensure|make sure|only|always|mandatory"
    r"|accept\w*|allow\w*|clos\w+|reject\w*|merg\w+|permit\w*|forbid\w*|prohibit\w*|ban\w*)\b",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://\S+|\bwww\.\S+", re.IGNORECASE)
_WITHOUT_AI = re.compile(rf"\bwithout\s+(?=(?:\w+\s+){{0,3}}?{_AI})", re.IGNORECASE)
_OR_DISCLOSED = re.compile(
    r"\bor\b[^.;]{0,80}?\b(?:disclos\w+|declar\w+|describ\w+|list(?:ed)?|explain\w*)\b"
    r"|\b(?:I|we)\s+(?:have\s+)?(?:\w+\s+)?(?:reviewed|understand|understood|verified|tested"
    r"|checked|disclosed|declared|listed|described|explained)\b[^.;]{0,120}?,?\s+or\s+"
    r"(?:I|we|no|none)\b",
    re.IGNORECASE,
)
# A tick box in which the contributor confirms review or understanding of AI output.
_REVIEW_BOX = re.compile(
    # "If the PR includes AI-generated edits, I have reviewed them" confirms
    # review. The condition does not state that AI was used.
    r"^\W*(?:(?:if|when|where|in case)\b[^,;]{0,160},\s*)?"
    r"(?:(?:I|we)\s+(?:hereby\s+)?(?:confirm|certify|affirm|attest)\s+(?:that\s+)?)?"
    r"(?:I|we)\s+(?:(?:wrote|write|authored)\s+(?:\w+\s+){0,3}?or\s+)?"
    r"(?:(?:have|personally|fully|carefully|manually|also|thoroughly)\s+)*"
    r"(?:reviewed|read|understand|understood|verified|tested|checked"
    rf"|vouch(?:\s+for)?|{_WENT_OVER}"
    r"|(?:can|am able to|could)\s+(?:\w+\s+)?explain|take\s+(?:\w+\s+)?responsibility"
    r"|am\s+(?:\w+\s+)?(?:responsible|accountable))\b"
    r"|^\W*(?:all|any|every)\b[^.;]{0,80}?\b(?:has|have)\s+been\s+(?:\w+\s+)?"
    r"(?:reviewed|verified|tested|checked)\b"
    r"|^\W*(?:the\s+)?(?:PR\s+)?(?:author|contributor|submitter)s?\s+(?:has|have)\b[^.;]{0,80}?"
    r"\b(?:reviewed|verified|tested|checked|understood)\b",
    re.IGNORECASE,
)
# "I did not use AI, or I have reviewed the code it wrote": the second answer
# confirms review. A subject after "or" keeps "write or review" out.
_OR_REVIEWED = re.compile(
    r"\bor\s+(?:I|we|any|all|every|each|its?|the|this|that|they|such)\b[^.;]{0,80}?"
    r"\b(?:reviewed|understand|understood|verified|tested|checked"
    r"|(?:can|am able to|could)\s+(?:\w+\s+)?explain|take\s+(?:\w+\s+)?responsibility)\b",
    re.IGNORECASE,
)
# A tick box that states or discloses AI use, even when it also confirms review.
_BOX_STATES_USE = re.compile(
    r"\b(?:disclos\w+|declar\w+)\b|\b(?:I|we)\s+(?:have\s+)?used\b"
    r"|\b(?:was|were|has\s+been|have\s+been)\s+used\b",
    re.IGNORECASE,
)
# A sentence that only says who a file is written for says nothing about AI use.
_AUDIENCE = re.compile(
    r"\b(?:guidance|guide|instructions?|entry point|context|notes?|conventions?|file|document"
    r"|reference|overview|tips|handbook|cheat ?sheet|primer)\b"
    r"[^.;]{0,40}?\b(?:for|to|guiding|helps?|assists?|instructs?|tells?|gives?)\s+"
    r"(?:all\s+|both\s+)?(?:humans? and\s+)?"
    r"(?:LLMs\b|(?:AI|LLM|automated|coding)[\w ,()/…-]{0,80}?\b(?:agents?|assistants?|tools?"
    r"|models?)\b)",
    re.IGNORECASE,
)

# No AI term, but a sentence that can hardly be about anything else. It is shown, the
# verdict is at least "unclear", and it never decides more than that.
_OWN_WORK = (
    r"(?:code|contributions?|pull\s+requests?|PRs?|patch(?:es)?|commits?|submissions?|issues?"
    r"|comments?|work|everything|anything)"
)
_SENT_IN = r"(?:pull\s+requests?|PRs?|contributions?|submissions?|patch(?:es)?)"
_AI_IMPLIED = re.compile(
    # "All code must be written by a human", "we only accept patches made by people"
    rf"\b{_OWN_WORK}\b[^.;]{{0,60}}?\b(?:written|made|authored|created|produced|coded|done|typed"
    r"|developed|drafted|composed)\s+(?:\w+\s+){0,2}?by\s+"
    r"(?:(?:an?|real|actual|living|only|other|fellow)\s+)*(?:humans?|persons?|people)\b"
    r"(?!\s+(?:who|with|that|from|at|in|on|outside)\b)"
    r"|\bhuman[- ](?:written|authored|made|created|crafted)\b|\bhumans?\s+only\b|\bonly\s+humans?\b"
    # "Automatically generated pull requests will be closed"
    rf"|\b(?:(?:auto|automatically)[- ]?)?(?:generated|automated)\s+{_SENT_IN}\b[^.;]{{0,80}}?"
    r"(?:\b(?:not|never|unwelcome|clos\w+|reject\w*|bann?\w*|forbidden|prohibited|disallowed|spam)\b"
    r"|n['’]t\b)"
    rf"|(?:\b(?:no|not|never|reject|close|ban|refuse)|n['’]t)\s+(?:\w+\s+){{0,3}}?"
    rf"(?:(?:auto|automatically)[- ]?)?(?:generated|automated)\s+{_SENT_IN}\b"
    # "Agents may not open pull requests", "pull requests opened by agents"
    r"|\bagents?\s*[:,]?\s+(?:you\s+)?(?:may|must|can|cannot|can['’]t|should|shall|are|do|don['’]t)\b"
    r"[^.;]{0,60}?\b(?:(?:open|submit|send|file|create|propose|write|author|contribute)\w*\s+(?:\w+\s+)?"
    rf"(?:{_OWN_WORK}|changes?)|contribute)\b"
    rf"|\b{_SENT_IN}\s+(?:\w+\s+)?(?:opened|submitted|sent|filed|{_MADE})\s+(?:\w+\s+)?by\s+"
    r"(?:\w+\s+){0,2}?agents?\b"
    # "Agents are welcome here", not "agents are allowed to connect from any subnet"
    r"|\b(?:open|closed)\s+to\s+(?:\w+\s+){0,2}?agents?\b"
    # "Agents: never commit on your own"
    r"|^\W*(?:\w+\s+)?agents?\s*[:,]?\s+(?:you\s+)?(?:may|must|can|cannot|should|shall|are|do|don['’]t|never)\b[^.;]{0,60}?"
    r"\b(?:commit|push|merge|open|submit)\b"
    r"|\bagents?\s+(?:are|is)\s+(?:\w+\s+){0,2}?(?:welcome|allowed|permitted|accepted|banned|forbidden)\s+"
    r"(?:here|to\s+contribute|(?:in|on)\s+(?:this|our)\s+(?:project|repo\w*))\b"
    # "Tell us if a tool wrote it", "when a bot writes your code"
    r"|\b(?:an?|any|some)\s+(?:tool|robot|bot)\s+(?:wrote|writes?|generated|generates?)\s+"
    r"(?:it|this|that|them|your|(?:the\s+)?code(?!\s+coverage)|parts?|most|all|some)\b"
    rf"|\byour\s+{_OWN_WORK}\s+(?:was|were|is|are|has\s+been|have\s+been)\s+(?:\w+\s+){{0,2}}?"
    r"(?:generated|written|produced|created)\s+(?:\w+\s+)?(?:by|with)\s+(?:an?|any|some)\s+"
    r"(?:\w+\s+)?(?:tool|robot|bot)s?\b"
    r"|\b(?:automat\w+\s+code\s+generat\w+|code\s+generation\s+tools?)\b[^.;]{0,60}?"
    r"\b(?:disclos\w+|declar\w+|not\s+(?:allowed|accepted|welcome|permitted)|forbidden|banned)\b",
    re.IGNORECASE,
)

# In a file for coding agents: "Never add yourself as a co-author."
# "Add the author of the issue as a co-author" is about a person.
_AGENT_CREDIT = re.compile(
    r"\b(?:yourself|itself|your\s+(?:own\s+)?name|agents?)\b[^.;]{0,40}?\bco-?author"
    r"|(?:\b(?:not|never|no|without|avoid|omit|remove|strip)\b|n['’]t\b)[^.;]{0,40}?\bco-?author",
    re.IGNORECASE,
)
# "Autonomous agents are not authorized to change this repository": what an agent may do
# on its own, and not how people may use AI.
_AGENTS_ACT = re.compile(
    r"^\W*(?:\w+\s+)?(?:automated|autonomous|unattended|unsupervised)\s+(?:[\w/]+\s+){0,6}?"
    r"(?:agents?|systems?|bots?)\s+(?:is|are|may|must|can|cannot|should|shall|will)\b",
    re.IGNORECASE,
)

# What credits a tool in a commit or a pull request: "Co-authored-by", "Generated with Claude
# Code", "AI attribution", a sign-off.
_CREDIT = (
    r"(?:\b(?:co-?author(?:s|ship|ed-by|ing)?|(?:signed-off|generated|assisted|created|written|made"
    r"|co-developed)-by|sign-?offs?|trailers?|footers?|bylines?|watermarks?|attributions?"
    r"|signatures?|commit\s+authors?|(?:authors?|contributors?)\s+(?:list|file|field|section)"
    r"|(?:list|names?)\s+of\s+(?:the\s+)?(?:co-?)?(?:authors|contributors))\b"
    r"|(?-i:\b(?:Generated|Created|Made|Written|Produced|Built|Authored|Assisted)\s+(?:with|by|using"
    r"|via)\b))"
)
# The words between a verb and the credit it is about. "Do not use AI tools without a trailer"
# and "do not use AI tools or add a trailer" say more than that.
_TO_CREDIT = (
    r"(?:(?!\b(?:or|and|nor|but|without|unless|if|until|when|than|need|needs|required|obligation"
    r"|requirement|reason)\b)[^.,;:!?]){0,50}?"
)
_NOT_TO = (
    r"(?:\b(?:not|never|cannot)|n['’]t)\s+"
    r"(?:(?:to|ever|also|just|simply|even|manually|please)\s+){0,2}"
)
_REFUSES_CREDIT = re.compile(
    rf"(?:{_NOT_TO}(?:(?:be|get|being)\s+)?(?:add|includ|carr|contain|use|using|list|credit|mention|name"
    r"|naming|put|insert|append|have|has|sign|attribut|write|writing|leave|leaving|set|attach|appear"
    rf"|show|display|claim|request)\w*\b{_TO_CREDIT}{_CREDIT}"
    # "Never list any agent, model or tool in a Co-authored-by line"
    rf"|{_NOT_TO}(?:add|includ|use|using|list|credit|name|put|insert|append)\w*\b"
    r"(?:(?!\b(?:but|without|unless|if|until|when|than|add|use|include|put|list|disclose|mention|state)\b)"
    rf"[^.;:!?]){{0,80}}?{_CREDIT}"
    # "Never attribute commits to an AI tool", "do not commit with an AI tool as the author"
    rf"|{_NOT_TO}(?:attribut\w*|credit\w*)\b[^.,;:!?]{{0,40}}?{_AI}"
    rf"|{_NOT_TO}[^.,;:!?]{{0,40}}?{_AI}[^.,;:!?]{{0,20}}?\bas\s+(?:the\s+|an?\s+)?(?:co-?)?authors?\b"
    # "Keep AI tools out of the list of authors"
    r"|\bkeep(?:s|ing)?\b[^.,;:!?]{0,40}?\b(?:out\s+of|away\s+from|off)\s+(?:(?:the|your|our)\s+)?"
    rf"(?:\w+\s+){{0,3}}?{_CREDIT}"
    # "AI agents must not sign commits"
    rf"|{_NOT_TO}sign(?:ing|ed)?(?:\s+|-)(?:off\b|(?:(?:any|your|the|these|their)\s+)?(?:commits?"
    r"|patch(?:es)?)\b|as\b)"
    # "Remove any Co-authored-by lines", "no AI co-author trailers", but not "do not remove"
    r"|(?<!not )(?<!never )(?<!n't )(?<!n’t )(?<!cannot )(?<!without )"
    r"\b(?:remov(?:e|es|ing)|strip(?:s|ping)?|delet(?:e|es|ing)|drop(?:s|ping)?|omit(?:s|ting)?"
    r"|avoid(?:s|ing)?|skip(?:s|ping)?|suppress(?:es|ing)?|disabl(?:e|es|ing)|leav(?:e|ing)\s+(?:out|off)"
    rf"|no)\b{_TO_CREDIT}{_CREDIT})",
    re.IGNORECASE,
)


# "Please do not add the AI label yourself": the verb of a disclosure rule, turned down.
_TURNED_DOWN = re.compile(
    rf"(?:{_NOT_TO}|\b(?:avoid|stop|refrain\s+from)\s+(?:\w+\s+)?)$", re.IGNORECASE
)


# "Please do not mention AI use in the title", "do not mark commits as AI-generated". Not "do not
# mark AI code as your own", which is about hiding it.
_REFUSES_MENTION = re.compile(
    rf"{_NOT_TO}(?:(?:disclose|declare|reveal|state|mention|indicate|label|mark|tag|flag|note"
    rf"|specify|identify|acknowledge|announce|say|list|name|credit)\b(?=[^.;:!?]{{0,80}}?{_AI})"
    r"|(?:add|include|put|write|append|insert|leave)\s+(?:(?:an?|any|the|your|AI)\s+){0,3}(?:[\w-]+\s+){0,2}?"
    r"(?:labels?|tags?|notes?|notices?|disclosures?|declarations?|statements?|disclaimers?|mentions?)\b"
    r"|write\s+(?:that|in\s+the\s+\w+\s+that)\b)"
    r"(?![^.;]{0,80}\b(?:human|(?:your|their|his|her|my|its)\s+own|(?:wrote|made|did|created|coded)\b[^.;]{0,30}?"
    r"\b(?:your|them|him|her)sel\w+|by\s+hand|no\s+AI|without\s+AI"
    r"|not\s+(?:use|involve)\w*|false\w*|incorrect\w*|only|unless|if|when|without|just)\b)"
    rf"(?:[^.,;:!?]{{0,60}}?{_AI})?",
    re.IGNORECASE,
)
# "Commits that do not carry a trailer are closed", "if you do not mention AI use" state what is
# missing. "Make sure that you do not add ..." refuses it.
_IN_A_CONDITION = re.compile(
    r"\b(?:if|when(?:ever)?|unless|who(?:se|ever)?|which|anyone|anybody|those|where|because|since|although|though"
    r"|(?<!sure )(?<!ensure )(?<!ask )(?<!we request )(?<!require )"
    r"(?<!careful )(?<!check )(?<!remember )"
    r"(?<!note )that)\b[^,;:]{0,200}$",
    re.IGNORECASE,
)


def _without_refusals(clause: str) -> str:
    """The clause without the parts that turn down credit for a tool or a mention of it."""

    def blank(match: re.Match[str]) -> str:
        if _IN_A_CONDITION.search(clause, 0, match.start()):
            return match[0]
        return " " * len(match[0])

    return _REFUSES_MENTION.sub(blank, _REFUSES_CREDIT.sub(blank, clause))


RULE_IDS = (*(rule.id for rule in RULES), "ban-ai-credit")

# ------------------------------------------------------------- text handling

_FENCE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_UNDERLINE = re.compile(r"^\s*([=\-~^\"*+#])\1{2,}\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#\.)\s+")
_CHECKBOX = re.compile(r"^\s*\[[ xX]?\]\s*")
_BLOCKQUOTE = re.compile(r"^\s{0,3}(?:>\s?)+")
# reStructuredText: ".. note:: text" keeps its text, a target or comment is dropped.
_RST_DIRECTIVE = re.compile(r"^\s*\.\.\s+[\w-]+::\s*(.*)$")
_RST_MARKUP = re.compile(r"^\s*\.\.(?:\s|$)")
_ALERT = re.compile(r"^\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$", re.IGNORECASE)
_LINK = re.compile(r"\[([^\]]{0,500})\]\([^)]{0,2000}\)")
_RST_LINK = re.compile(r"`([^`<]{1,500}?)\s*<[^>]{1,2000}>`_+")
_TAG = re.compile(r"</?[A-Za-z][^>]{0,500}>")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\[(\"'“])")
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|etc|vs|cf|approx|incl)\.$", re.IGNORECASE)
# A longer "sentence" is not prose (a table, a data blob, a paragraph without a
# full stop). It is matched in pieces of about this size, which keeps the time
# that the rules take in proportion to the size of the file.
_LONGEST_SENTENCE = 1_500


@dataclass(frozen=True)
class Sentence:
    # As it stands in the file, without Markdown marks. Quotes show this.
    written: str
    line: int
    end_line: int
    heading: str = ""
    checkbox: bool = False
    is_heading: bool = False
    # For a list item: the sentence ending in ":" that introduces the list, as
    # in "When you use AI tools, make sure that:".
    lead: str = ""
    # The paragraph or list item the sentence is in, counted from 0.
    block: int = 0
    # For a list item under a heading such as "Not allowed": what the heading
    # says about each item (" is not allowed." or " is allowed.").
    stance: str = ""
    # For the answer to a question about AI use, the line of that question.
    lead_line: int = 0
    # For a table row: what the row says. "| Copilot | Not allowed |" says
    # "Copilot is not allowed". The text stays the row as it is written.
    says: str = ""
    # For a "yes" or "no" under a column title such as "Works?": the title.
    column: str = ""
    # True for the row of column titles above a table.
    titles: bool = False

    @cached_property
    def text(self) -> str:
        """The sentence as the rules read it, with plain quotes and hyphens."""
        return _straight(self.written)


_COMMENT_MARK = re.compile(r"<!--+|(?<!-)-{2,}>")
# A heading that says what the list under it is: "Please don't", "Not allowed",
# "Allowed". Each item is read with it.
_HEADING_DO_NOT = re.compile(
    r"^\W*(?:please\s+)?(?:do\s+not|don't|dont|never|avoid|don'?ts|do\s+nots?"
    r"|things\s+(?:not\s+to\s+do|to\s+avoid))\W*$",
    re.IGNORECASE,
)
_THINGS = (
    r"(?:what|things|changes|contributions|submissions"
    r"|pull\s+requests|PRs|patches|kinds?\s+of\s+\w+)"
)
_HEADING_NOT_ALLOWED = re.compile(
    r"^\W*(?:what(?:'s|\s+is)?\s+)?(?:(?:not|never)\s+(?:allowed|accepted|permitted|welcome"
    r"|ok(?:ay)?|acceptable)|prohibited|forbidden|banned|disallowed|unacceptable)"
    r"(?:\s+(?:uses?|practices?|contributions?))?\W*$"
    # "What we turn away", "Pull requests we do not merge", "We do not accept:"
    rf"|^\W*(?:{_THINGS}\s+(?:that\s+|which\s+)?)?we\s+(?:(?:will|always|usually|also)\s+)?"
    r"(?:(?:do\s+not|don['’]t|won['’]t|will\s+not|cannot|can['’]t|never)\s+(?:accept|allow|merge|want"
    r"|take|review|consider|look\s+at)|reject|refuse|decline|close|ban|forbid|prohibit"
    r"|turn\s+(?:away|down)|send\s+back)\W*$"
    # "Reasons for closing a pull request", "Why we close pull requests"
    r"|^\W*(?:(?:common\s+)?reasons?|why|when)\b[^.;?]{0,40}?\b(?:clos|reject|declin|refus"
    r"|turn(?:ed|ing)?\s+(?:away|down))(?:e|es|ed|ing|s)?\b[^.;?]{0,40}$"
    # "The following will be closed:", "Pull requests that are not accepted"
    rf"|^\W*(?:{_THINGS}|the\s+following(?:\s+[\w-]+){{0,3}}?)\s+(?:that\s+|which\s+)?(?:will\s+be|are|is|gets?)\s+"
    r"(?:\w+\s+)?(?:closed|rejected|declined|refused|turned\s+(?:away|down)"
    r"|not\s+(?:accepted|allowed|merged|welcome|reviewed|permitted))\W*$"
    r"|^\W*(?:out\s+of\s+scope|not\s+(?:in\s+scope|wanted)|deal[- ]breakers?)\W*$",
    re.IGNORECASE,
)
_HEADING_ALLOWED = re.compile(
    r"^\W*(?:what(?:'s|\s+is)?\s+)?(?:allowed|accepted|permitted|welcome|fine|ok(?:ay)?|acceptable"
    r"|encouraged)(?:\s+(?:uses?|practices?|contributions?))?\W*$"
    rf"|^\W*(?:{_THINGS}\s+(?:that\s+)?)?we\s+(?:accept|allow|welcome|merge|take)\W*$",
    re.IGNORECASE,
)
# "Please tell us", "What to include", "List here:": each item is something to state.
_HEADING_TELL = re.compile(
    r"^\W*(?:(?:in|at|on)\s+[^.;?]{1,60},\s*)?(?:please\s+)?(?:tell\s+us|let\s+us\s+know|include|mention"
    r"|state|disclose|declare|describe|list|note|name)(?:\s+(?:here|below|the\s+following|about))*\W*$"
    r"|^\W*(?:what|things)\s+(?:we\s+(?:need|want|would\s+like)\s+to\s+know|to\s+(?:include|mention"
    r"|tell\s+us|disclose|declare|state|list))\W*$",
    re.IGNORECASE,
)


# "don\u2019t" and "AI\u2011generated" are read as "don't" and "AI-generated".
_TYPOGRAPHY = {
    **dict.fromkeys(map(ord, "\u2018\u2019\u201b\u2032\u02bc\u00b4"), "'"),
    **dict.fromkeys(map(ord, "\u201c\u201d\u201e\u201f"), '"'),
    **dict.fromkeys(map(ord, "\u2010\u2011\u2212"), "-"),
}
# "AI\u2013generated" with an en dash
_DASH_AS_HYPHEN = re.compile(
    r"(?<=\w)\u2013(?=(?:generated|written|assisted|authored|produced|created|made|aided|powered"
    r"|free)\b)",
    re.IGNORECASE,
)
# Marks that take up no room: a soft hyphen, zero-width spaces and joiners, a byte order mark.
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")


def _straight(text: str) -> str:
    """Plain quotes, apostrophes and hyphens. The length stays the same."""
    return _DASH_AS_HYPHEN.sub("-", text.translate(_TYPOGRAPHY))


def _clean(line: str) -> str:
    line = _COMMENT_MARK.sub(" ", _INVISIBLE.sub("", line))
    line = _RST_LINK.sub(r"\1", line)
    line = _LINK.sub(r"\1", line)
    line = html.unescape(_TAG.sub(" ", line))
    line = re.sub(r"[*`]|(?<!\w)_+|_+(?!\w)", "", line)
    return re.sub(r"\s+", " ", line).strip()


# The cells of a table row that answer "is this allowed?".
_CELL_NO = re.compile(
    r"^\W*(?:(?:strictly\s+)?(?:not\s+(?:allowed|permitted|accepted|welcome|acceptable|ok(?:ay)?|fine)"
    r"|forbidden|banned|prohibited|disallowed|unacceptable))\b",
    re.IGNORECASE,
)
_CELL_YES = re.compile(
    r"^\W*(?:allowed|permitted|accepted|acceptable|welcome|encouraged|fine|ok(?:ay)?)\b",
    re.IGNORECASE,
)
_CELL_BARE = re.compile(
    r"^\W*(?:(?:yes|no|never)\b|[✅✔✓☑❌✖✗✘🚫⛔])\s*(?:$|[.,;:!(–—-])", re.IGNORECASE
)
_CELL_SHORT = re.compile(
    r"^\W*(?:(?P<yes>yes\b|[✅✔✓☑])|(?P<no>no\b|never\b|[❌✖✗✘🚫⛔]))", re.IGNORECASE
)
# "Allowed?", "Can I use it?", "Do we accept it?" ask whether something is allowed. "Blocks the
# merge?", "Allowed in the core?" and "Accepted without tests?" ask something else.
_HERE = (
    r"(?:\s+(?:here|now|today|at\s+all|by\s+(?:us|the\s+(?:project|maintainers?))"
    r"|(?:in|for|to)\s+(?:(?:this|the|our|my|your|a|an)\s+)?(?:projects?|repos?|repositor(?:y|ies)|contributions?|PRs?"
    r"|pull\s+requests?|submissions?)))?"
)
_ASKS_PERMISSION = re.compile(
    r"^\W*(?:(?:is|are|will)\s+)?(?:(?:it|this|that|they|these|use|usage|AI)\s+)?(?:be\s+)?"
    r"(?:allowed|permitted|accepted|acceptable|ok(?:ay)?|welcome|wanted|fine|merged|mergeable)"
    rf"(?:\s+(?:to\s+(?:use|submit|send|contribute)(?:\s+(?:it|this|them))?|for\s+(?:code|contributions?|patches|PRs)))?{_HERE}\W*$"
    r"|^\W*(?:can|may|could)\s+(?:it|this|that|they)\s+be\s+(?:used|merged|accepted|submitted|sent|contributed)"
    rf"{_HERE}\W*$|^\W*(?:can|may)\s+be\s+(?:used|merged|accepted|submitted){_HERE}\W*$|^\W*(?:use\s+it|merge)\W*$"
    rf"|^\W*(?:can|may|could)\s+(?:I|we|you|contributors)(?:\s+(?:use|submit|send|contribute)\s+(?:it|this|that|them|AI))?{_HERE}\W*$"
    rf"|^\W*(?:do|will|would)\s+(?:we|you)\s+(?:accept|allow|permit|take|merge|welcome)\s+(?:it|this|that|them|AI){_HERE}\W*$"
    rf"|^\W*(?:we|you)\s+(?:accept|allow|permit)(?:\s+(?:it|this))?{_HERE}\W*$",
    re.IGNORECASE,
)
_ASKS_DISCLOSURE = re.compile(
    r"^\W*(?:(?:must|should|do|does|is|are|needs?|requires?|has|have)\s+)?(?:(?:it|this|I|we|you|they|AI|use|usage|the\s+use"
    r"|to|be|an?)\s+){0,3}(?:disclos\w+|declar\w+|label\w*|mention(?:ed)?)"
    r"(?:\s+(?:it|this|AI|required|needed|necessary|mandatory|rule|duty))*\W*$",
    re.IGNORECASE,
)
# "LLM-written code", "code written with AI", "using Copilot": what a "No" can be about.
_MADE_WITH_AI = re.compile(
    rf"^\W*(?:{_AI}[- ]{_MADE}\s+\w+(?:\s+\w+)?|(?:code|patch(?:es)?|PRs?|pull\s+requests?"
    r"|contributions?|commits?|work)\s+"
    rf"(?:that\s+(?:is|are|was|were)\s+)?{_MADE}\s+(?:by|with|using)\s+(?:\w+\s+){{0,2}}?{_AI}(?:\s+\w+)?"
    rf"|(?:(?:the\s+)?use\s+of|using)\s+(?:\w+\s+)?{_AI}(?:\s+\w+)?"
    rf"|{_AI}\s+(?:code|patch(?:es)?|PRs?|pull\s+requests?|contributions?|commits?))\W*$",
    re.IGNORECASE,
)
# A column for the project's answer: "Status", "Our answer", "Policy".
_CELL_SAYS_NO = re.compile(r": \W*(?:no|never)\b|: \W*[❌✖✗✘🚫⛔]", re.IGNORECASE)
_PLAIN_TITLE = re.compile(
    r"^\W*(?:(?:our|the|current|short)\s+)?(?:status|answers?|verdict|polic(?:y|ies)|rules?|decision|response|stance|position"
    r"|result|ok(?:ay)?|yes\s*/\s*no|what\s+we\s+(?:do|say|take|want|think)|comments?|notes?)\W*$",
    re.IGNORECASE,
)
_TABLE_RULE = re.compile(r"^[\s:|+=-]*$")


def _cells(row: str) -> list[str]:
    return [_straight(_clean(cell)) for cell in re.split(r"(?<!\\)\|", row.strip().strip("|"))]


def _heading_stance(title: str) -> str:
    if _HEADING_NOT_ALLOWED.match(title):
        return " is not allowed."
    return " is allowed." if _HEADING_ALLOWED.match(title) else ""


def _row_sentences(
    row: str, header: list[str], line: int, heading: str, block: int
) -> list[Sentence]:
    """What a table row says, one statement for each cell that says something.

    A cell that answers "is this allowed?" is about the first cell: "| Copilot |
    Not allowed |" says "Copilot is not allowed". Under the column heading "Not
    allowed", any other cell is an item that is not allowed, as in a list. The
    rest is read as "<first cell>: <cell>".
    """
    cells = _cells(row)
    whole = Sentence(_clean(row), line, line, heading, block=block)
    statements = []
    for index, cell in enumerate(cells):
        title = header[index] if index < len(header) else ""
        column = _heading_stance(title)
        about = cells[0] if index else ""
        said = _cell_answer(about, cell, title) if about and cell else ""
        if about.endswith("?") and cell:
            said = _answer(about, cell) or said
        if said:
            statements.append(replace(whole, says=said))
        elif cell and column and not title.endswith("?"):
            statements.append(replace(whole, says=cell, stance=column))
        elif about and cell:
            # "| Gemini | No |" under "Works?" does not say that Gemini is not allowed.
            other = _CELL_BARE.match(cell) and not _PLAIN_TITLE.match(title)
            statements.append(
                replace(whole, says=f"{about}: {cell}", column=title if other else "")
            )
    return statements or [whole]


def _cell_answer(about: str, cell: str, title: str) -> str:
    """The statement a cell makes when it only says whether ``about`` is allowed."""
    stated = _CELL_NO.match(cell) or _CELL_YES.match(cell)
    if stated:
        is_ = "is not" if _CELL_NO.match(cell) else "is"
        return f"{about} {is_} allowed{cell[stated.end() :]}"
    short = _CELL_SHORT.match(cell)
    if short is None:
        return ""
    no = short["no"] is not None
    # "Yes, with disclosure" is "allowed with disclosure"
    rest = re.sub(rf"^\s*[,;:–—-]\s*(?={_ADDS}\b)", " ", cell[short.end() :])
    if _ASKS_DISCLOSURE.search(title):
        return f"Disclosure of {about} use {'is not' if no else 'is'} required{rest}"
    if _HEADING_NOT_ALLOWED.match(title):
        no = not no
    elif not _ASKS_PERMISSION.search(title) and not (
        _PLAIN_TITLE.match(title) and _MADE_WITH_AI.match(about)
    ):
        return ""
    return f"{about} {'is not' if no else 'is'} allowed{rest}"


# A last word that cannot end a sentence.
_UNFINISHED = re.compile(
    r"(?:\b(?:must|should|shall|can|cannot|may|will|would|not|need|needs|requires?|have|has|are"
    r"|is|be|to|that|if|when|and|or|with|for|includes?|contains?|accepts?|allows?|wants?|expects?"
    r"|means|please|the|an?)|n['’]t)\s*$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[Sentence]:
    """Split Markdown or reStructuredText into sentences that keep their line numbers.

    Hard-wrapped paragraphs are joined first, so a sentence that runs over
    several lines is matched as one sentence. Fenced code blocks are skipped.
    """
    sentences: list[Sentence] = []
    heading = ""
    stack: list[tuple[int, str]] = []
    underline_levels: dict[str, int] = {}
    block: list[tuple[int, str]] = []
    checkbox = False
    is_item = False
    lead = ""
    heading_lead = ""
    stance = ""
    # A question about AI use that the next paragraph answers, and its line.
    asked, asked_line = "", 0
    in_fence = False
    count = 0
    # The first row of the table that is being read.
    header: list[str] = []

    def flush() -> None:
        # A paragraph that ends in ":" introduces the list items that follow it, and so
        # does one that stops in the middle, such as "Each commit must". Without
        # one, a heading such as "Please don't" or "Not allowed" does.
        nonlocal block, checkbox, is_item, lead, count, asked, asked_line
        if block:
            if is_item:
                # "We turn away:" says it of each item, "List here:" asks for each item.
                said = _heading_stance(lead) if lead else stance
                first = "Tell us" if lead and _HEADING_TELL.match(lead) else lead or heading_lead
                made = _block_sentences(
                    block, heading, checkbox, "" if said and lead else first, count, said
                )
            else:
                made = _block_sentences(
                    block, heading, checkbox, "", count, asked=asked, asked_line=asked_line
                )
            count += 1
            sentences.extend(made)
            asked, asked_line = "", 0
            if not is_item:
                last = made[-1].text if made else ""
                lead = last if last.endswith(":") or _UNFINISHED.search(last) else ""
                if last.endswith("?"):
                    asked, asked_line = last, made[-1].line
        block = []
        checkbox = False
        is_item = False

    def enter(level: int, title: str, number: int) -> None:
        # The heading text of a sentence is its whole section path, so that
        # "AI policy > Human understanding" still reads as an AI section.
        nonlocal heading, lead, heading_lead, stance, count, asked, asked_line
        written, title = title, _straight(title)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        heading = " > ".join(text for _level, text in stack)
        lead = ""
        heading_lead = (
            "Do not"
            if _HEADING_DO_NOT.match(title)
            else "Tell us"
            if _HEADING_TELL.match(title)
            else ""
        )
        stance = _heading_stance(title)
        sentences.append(Sentence(written, number, number, heading, False, True, block=count))
        count += 1
        # "### Can I use Copilot?" and the answer under it.
        asked, asked_line = (title, number) if title.rstrip().endswith("?") else ("", 0)

    for index, raw in enumerate(numbered_lines(text)):
        number = index + 1
        if _FENCE.match(raw):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        raw = _BLOCKQUOTE.sub("", raw)
        if raw.lstrip().startswith("|"):
            flush()
            lead, asked, asked_line = "", "", 0
            if _TABLE_RULE.match(raw):
                continue
            if header:
                sentences.extend(_row_sentences(raw, header, number, heading, count))
            else:
                header = _cells(raw)
                # A single cell is often a notice in a frame and no title.
                titles = sum(bool(re.search(r"\w", cell)) for cell in header) > 1
                sentences.append(
                    Sentence(_clean(raw), number, number, heading, block=count, titles=titles)
                )
            count += 1
            continue
        header = []
        directive = _RST_DIRECTIVE.match(raw)
        if directive:
            flush()
            raw = directive.group(1)
        elif _RST_MARKUP.match(raw):
            flush()
            continue
        if not raw.strip() or _ALERT.match(raw):
            flush()
            continue
        if _UNDERLINE.match(raw):
            # A Setext or reStructuredText heading: its text is the line above.
            if len(block) == 1:
                mark = raw.strip()[0]
                level = underline_levels.setdefault(mark, len(underline_levels) + 1)
                number_above, title = block[0]
                block = []
                enter(level, title, number_above)
            else:
                flush()
            continue
        match = _HEADING.match(raw)
        if match:
            flush()
            enter(
                len(raw) - len(raw.lstrip(" #")) - (len(raw) - len(raw.lstrip(" "))),
                _clean(match.group(1)),
                number,
            )
            continue
        if _LIST_ITEM.match(raw):
            flush()
            is_item = True
            raw = _LIST_ITEM.sub("", raw, count=1)
            if _CHECKBOX.match(raw):
                checkbox = True
                raw = _CHECKBOX.sub("", raw, count=1)
        # A backslash at the end of a line is a line break.
        cleaned = _clean(raw.rstrip().removesuffix("\\"))
        if cleaned:
            block.append((number, cleaned))
    flush()
    return sentences


def _cut_long(text: str, begin: int, end: int) -> list[tuple[int, int]]:
    """Cut a span longer than ``_LONGEST_SENTENCE`` at spaces into pieces."""
    pieces = []
    while end - begin > _LONGEST_SENTENCE:
        cut = text.rfind(" ", begin + _LONGEST_SENTENCE // 2, begin + _LONGEST_SENTENCE)
        if cut <= begin:
            cut = begin + _LONGEST_SENTENCE
        pieces.append((begin, cut))
        begin = cut
    pieces.append((begin, end))
    return pieces


def _block_sentences(
    block: list[tuple[int, str]],
    heading: str,
    checkbox: bool,
    lead: str = "",
    number: int = 0,
    stance: str = "",
    asked: str = "",
    asked_line: int = 0,
) -> list[Sentence]:
    joined = ""
    offsets: list[tuple[int, int]] = []
    for line_number, piece in block:
        if joined:
            joined += " "
        offsets.append((len(joined), line_number))
        joined += piece

    written, joined = joined, _straight(joined)
    starts = [start for start, _number in offsets]

    def line_at(position: int) -> int:
        return offsets[max(0, bisect.bisect_right(starts, position) - 1)][1]

    pieces: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(joined):
        if _ABBREVIATION.search(joined, max(start, match.start() - 12), match.start()):
            continue
        pieces.extend(_cut_long(joined, start, match.start()))
        start = match.end()
    pieces.extend(_cut_long(joined, start, len(joined)))
    result = []
    # A question about AI use introduces the sentence after it: "Did you use AI?
    # Tell us which tool and how." A question heading or a paragraph that is only
    # a question introduces the first sentence of the next paragraph.
    question, question_line = asked, asked_line
    for begin, end in pieces:
        sentence = joined[begin:end].strip()
        if sentence:
            first = line_at(begin)
            result.append(
                Sentence(
                    written[begin:end].strip(),
                    first,
                    line_at(max(begin, end - 1)),
                    heading,
                    checkbox,
                    lead=lead or question,
                    block=number,
                    stance=stance,
                    lead_line=0 if lead else question_line,
                )
            )
            question, question_line = (sentence, first) if sentence.endswith("?") else ("", 0)
    return result


# ------------------------------------------------------------- classification


@dataclass(frozen=True)
class PolicyMatch:
    category: str
    rule: str
    path: str
    line: int
    end_line: int
    quote: str
    kind: str = ""


@dataclass
class PolicyResult:
    verdict: str
    label: str
    reason: str
    matches: list[PolicyMatch] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\x85\u2028\u2029]")


def numbered_lines(text: str) -> list[str]:
    """The lines of a file as GitHub numbers them: only a line feed ends a line.

    ``str.splitlines`` also breaks at form feeds and a few other characters,
    which shifts every later line number away from the one in the link.
    """
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [_CONTROL.sub(" ", line) for line in lines]


_DEDICATED_NAME = re.compile(
    r"(?:^|/)\.?(?:ai|llms?|gen[-_]?ai|generative[-_]?ai)"
    r"(?:\.\w+$|[-_ ](?:polic\w*|usage|use|covenant|tools?|tooling|contribut\w*|guid\w*"
    r"|assist\w*|disclos\w*|rules?|generated|conduct|statement|notice|declaration|code|coding)"
    r"(?![a-z]))"
    r"|(?<![a-z])ai[-_ ]?(?:policy|usage|use|covenant|tool|contribution|guidelines|assist)",
    re.IGNORECASE,
)
# "AI.md" and "llm.md" may as well describe the computer players of a game or a feature
# of the product.
_BARE_NAME = re.compile(r"(?:^|/)\.?(?:ai|llms?|gen[-_]?ai|generative[-_]?ai)\.\w+$", re.IGNORECASE)
_AT_THE_TOP = re.compile(r"(?:^|\s)(?:\.github/)?[\w.-]+$", re.IGNORECASE)
_QUOTE_LIMIT = 240


# ``llms.txt`` is an index of the documentation for language models, and forms
# for issues and discussions are not rules for pull requests.
_NOT_A_POLICY = re.compile(
    r"(?:^|/)llms(?:[-_.][\w.-]*)?\.txt$|(?:^|/)(?:issue|discussion)_template(?:[/.]|$)",
    re.IGNORECASE,
)


def is_dedicated_policy_path(path: str) -> bool:
    """True for files whose name says they are about AI use, such as ``AI_POLICY.md``."""
    return bool(_DEDICATED_NAME.search(path)) and not _NOT_A_POLICY.search(path)


def _quote(text: str) -> str:
    return text if len(text) <= _QUOTE_LIMIT else text[: _QUOTE_LIMIT - 1].rstrip() + "…"


# "in pull requests" says where a narrow thing such as an image is not accepted.
_IN_PLACE = re.compile(
    rf"\b(?:in|on|to|for|with|via|through|into)\s+(?:(?:the|your|our|any|an?|their|its)\s+)?"
    rf"{_PLACES}\b",
    re.IGNORECASE,
)


def _is_narrow(text: str) -> bool:
    """True when a restriction covers one narrow thing, such as co-author trailers or images."""
    if _ALWAYS_NARROW.search(text):
        return True
    outside = _IN_PLACE.sub(" ", _PARENTHETICAL.sub(" ", text))
    return bool(_NARROW_OBJECT.search(text)) and not _CODE_OBJECT.search(outside)


# Where to disclose ("in the description") is not what the rule is about.
_DISCLOSURE_PLACE = re.compile(
    r"\bof\s+(?:the|your)\s+(?:\w+\s+){0,2}?(?:templates?|descriptions?|messages?)\b|"
    r"\b(?:in|within|on|under|to|into|from|at\s+the\s+(?:top|start|beginning|end|bottom|head)\s+of)\s+"
    r"(?:the|your|a|an|each|every|its)\s+"
    r"(?:\w+\s+){0,2}?(?:comments?|descriptions?|messages?|issues?|discussions?|titles?|reviews?)\b",
    re.IGNORECASE,
)


_DISCLOSURE_VERB = re.compile(
    r"\b(?:disclos\w+|declar\w+|reveal\w*|state[sd]?|mention\w*|indicat\w+|label\w*|not(?:e|es|ed)"
    r"|mark(?:ed)?|flag(?:ged)?|specif\w+|identif\w+|acknowledg\w+|tell us|say(?:s|ing)?|named?"
    r"|names"
    r"|put|add|includ\w+|writ\w+|leave|announc\w+|credit\w*|note\s+about"
    r"|documented|recorded|visible|transparent|clear|obvious|apparent|evident|known|public"
    # "describe how in the description" names a place too.
    r"|describ\w+|explain\w*|list(?:s|ed)?|detail(?:s|ed)?|documents?|report(?:s|ed)?|records?|fill)\b",
    re.IGNORECASE,
)


# "The description must say that AI was used" names a place as well.
_PLACE_SAYS = re.compile(
    r"\b(?:the|your|each|every|a|an|its|their|any)\s+(?:[\w-]+\s+){0,3}?(?:descriptions?|messages?|titles?|body|summary"
    r"|comments?|cover\s+letter)\s+(?=(?:(?:must|should|has\s+to|have\s+to|needs?\s+to|shall|will)\s+)?"
    rf"(?:\w+ly\s+|also\s+|always\s+)?(?:{_DISCLOSURE_VERB.pattern}|(?:starts?|begins?)\s+with\b|contains?\b|ha(?:s|ve)\b"
    r"|carr(?:y|ies)\b|be\s+prefixed\b))",
    re.IGNORECASE,
)


# "Leave a comment if an AI tool helped you": the comment is the disclosure.
_A_NOTE = re.compile(
    r"\b(?:add|leave|put|write|insert|attach|append|include)\s+(?:an?|one|some)\s+(?:\w+\s+)?(?:comments?|remarks?"
    r"|sentences?|lines?|notes?|words?|paragraphs?)\b",
    re.IGNORECASE,
)


# "Prefix the title with [AI]": the title is where the disclosure goes.
_PREFIX_THE_TITLE = re.compile(
    r"\b(?:prefix|start|begin|mark)\s+(?:the|your|each|every|their|its|any)\s+(?:\w+\s+){0,3}?"
    r"(?:titles?|subjects?|descriptions?|messages?)(?:\s+of\s+(?:the|your|each|every|its|their|any)\s+(?:\w+\s+)?"
    r"(?:pull\s+requests?|PRs?|merge\s+requests?|MRs?|commits?|patch(?:es)?|changes?|contributions?))?\s+with\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ what a disclosure rule tells
# "Mention the tool" and "mention the issue you fix" are the same words up to the object. A rule
# counts as a disclosure rule only when what has to be told is the AI use: "it", "which model
# wrote it", "the tools you used", a plain note or label. Anything else is shown and decides
# nothing.
_TELLING = re.compile(
    r"\b(?:(?P<tell>disclos(?:e|es|ed|ing)|declar(?:e|es|ed|ing)|reveal(?:s|ed|ing)?|stat(?:e|es|ed|ing)"
    r"|mention(?:s|ed|ing)?|indicat(?:e|es|ed|ing)|not(?:e|es|ed|ing)|specif(?:y|ies|ied|ying)"
    r"|identif(?:y|ies|ied|ying)|acknowledg(?:e|es|ed|ing)|say(?:s|ing)?|said|nam(?:e|es|ed|ing)|list(?:s|ed|ing)?"
    r"|describ(?:e|es|ed|ing)|explain(?:s|ed|ing)?|detail(?:s|ed|ing)?|credit(?:s|ed|ing)?|announc(?:e|es|ed|ing)"
    r"|own\s+up\s+to|(?:tell(?:s|ing)?|inform(?:s|ing)?|notif(?:y|ies|ying))\s+(?:us|me|(?:(?:the|your|a|any|our)\s+)?"
    r"(?:reviewers?|maintainers?|team|readers?|everyone|people|others))"
    r"|let(?:s|ting)?\s+(?:us|me|(?:(?:the|your|a|any|our)\s+)?(?:reviewers?|maintainers?|team|readers?|everyone"
    r"|people|others))\s+know"
    r"|(?P<frank>(?:open|honest|transparent|up[- ]?front|candid|clear"
    r"|forthcoming)\s+(?:with\s+(?:us|reviewers|the\s+\w+)\s+)?"
    r"(?:about|on|regarding)|transparent)|called\s+out|call\s+out)"
    r"|(?P<show>document(?:s|ed|ing)?|record(?:s|ed|ing)?|report(?:s|ed|ing)?|visible|obvious|apparent|evident|traceable"
    r"|recogni[sz]able|identifiable|distinguishable|known|public)"
    r"|(?P<mark>label(?:s|led|ed|ling|ing)?|mark(?:s|ed|ing)?|flag(?:s|ged|ging)?|tag(?:s|ged|ging)?)"
    r"|(?P<add>add(?:s|ed|ing)?|includ(?:e|es|ed|ing)|put(?:s|ting)?|writ(?:e|es|ing)|written|leav(?:e|es|ing)"
    r"|giv(?:e|es|ing)|provid(?:e|es|ed|ing)|attach(?:es|ed|ing)?|append(?:s|ed|ing)?|insert(?:s|ed|ing)?"
    r"|shar(?:e|es|ed|ing)|(?:apply|set|use)(?=\s+[^.;:!?,]{0,60}?\b(?:labels?|tags?|trailers?|prefix)\b)"
    r"|(?:needs?|requires?|have|has|gets?|bears?|receives?|comes?\s+with|contains?)"
    r"(?=\s+[^.;:!?,]{0,60}?\b(?:labels?|tags?|notes?|trailers?|prefix|markers?|disclaimers?|statements?|comments?|lines?)\b)"
    r"|carr(?:y|ies)|fill(?:s|ed|ing)?\s+(?:in|out)))\b",
    re.IGNORECASE,
)
# "a feature flag", "the release notes": the same words as nouns. What may stand before the verb.
_ALSO_A_NOUN = re.compile(
    r"(?:states?|mentions?|notes?|marks?|marked|labels?|flags?|tags?|names?|lists?|details?|documents?|records?|reports?"
    r"|credits?|reveals?|leaves|set|shares?|needs?|known|public|clear|open|use)$",
    re.IGNORECASE,
)
_VERB_PLACE = re.compile(
    r"(?:^\W*|[.;:,!?()\[\]\"“”–—/]\s*|\b(?:must|shall|should|will|would|can|could|may|to|please|and|or|but|also|then"
    r"|always|just|simply|kindly|first|either|both|you|we|they|I|it|who|which|that|not|never|n['’]t|be|been|is|are|was"
    r"|were|being|get|gets|\w+ly|contributors?|authors?|submitters?|people|users?|everyone|anyone|somebody|someone"
    r"|descriptions?|messages?|titles?|body|PRs?|MRs?|requests?|commits?|contributions?|patch(?:es)?|code|changes?|work"
    r"|AI|by|for|of|without|before|after|when|if|how|only|at\s+least|so|here|below|least|possible|yes|no|note|up)\s+)$",
    re.IGNORECASE,
)
_TOLD_END = r"(?=\s*(?:$|[.;,:!?)(\]\"“”–—]))"
_TOLD_MANNER = (
    r"(?:\s+(?:clearly|explicitly|openly|honestly|briefly|publicly|also|always|up[\s-]?front|there|here|first"
    r"|prominently|properly|accordingly|beforehand|too|as\s+well|early|separately|in\s+detail|in\s+full|fully|plainly"
    r"|visibly|below|above|as\s+such|in\s+advance|right\s+away|every\s+time|each\s+time))*"
)
_TOLD_GLUE = (
    r"\s+(?:when|whenever|if|before|after|and|or|but|even|because|since|so|unless|until|while|by|with|via|through"
    r"|during|upon|for|using|where|regardless|as\s+soon|as\s+part|rather|instead|up|to\s+(?:us|me|the|your|a|everyone"
    r"|anyone|reviewers|maintainers|avoid|help|make|let))\b"
)
# "it", "this", "so", "the same": what the sentence or the one before it said about AI
_TOLD_PRONOUN = (
    r"\s+(?:it|this|that|so|them|these|those|such|which|one|everything|the\s+same|(?:all|any|most|some|much|none|each)"
    r"(?:\s+of\s+(?:it|this|that|them|these|those))?|(?:that|this)\s+(?:fact|clearly))"
)
# What names the AI use: the tool, its use, the parts it wrote.
_TOLD_AI = re.compile(
    rf"{_AI}|\bwhich\s+ones?\b|\b(?<!build )(?<!data )(?<!domain )(?<!test )(?<!threat )(?:tool(?:s"
    r"|ing)?|models?)\b"
    r"(?!\s+(?:needed|required|necessary|to\s+(?:build|run|test)|for\s+(?:building|testing|running)))"
    r"|\b(?:assistants?|agents?|chatbots?|bots?|prompts?|prompting|authorship|provenance|origins?|extent|involvement"
    r"|assistance|generated|assisted|automated|automation|automatically|synthetic"
    r"|machine(?:[- ]\w+)?|non-human|usage"
    r"|disclosure|disclaimer|attribution|generation|session\s+logs?|transcripts?|chat\s+logs?|percentage|proportion)\b"
    r"|\b(?:the|your|its|their|any|such|this|that|of|about|every|each|all|our|to)\s+use\b(?!\s+(?:a|an|the)\b)"
    r"|^\s+(?:\w+\s+)?use\b(?=\W*$)"
    r"|\b(?:you|I|they|we|it|he|she|that|who|what|which|parts?|was|were|is|are|been|being|be|has|have|had|not|you['’]ve"
    r"|yourself|lines?|code|files?|sections?|the)\s+(?:(?:have|has|had|did|was|were|also|actually|not|\w+ly)\s+)*"
    r"(?:used?|wrote|written|generated|produced|made|created|helped|contributed|suggested|involved|authored|drafted"
    r"|relied|employed|came\s+from|comes?\s+from|did)\b(?!\s+(?:changes?|sure)\b)"
    r"|\b(?:help|helped|used|using)\s+(?:from|by|of|with|it|them|this)\b|\bhelp\s+(?:you\s+)?(?:had|got|received)\b"
    r"|\byou\s+did\b|\b(?:yes|no|none|n/a)\b(?=\s*(?:/|or\b|$|[.;,)\"”]))",
    re.IGNORECASE,
)
# Where the object ends: "mention the issue you fix | if you used AI"
_TOLD_STOPS = re.compile(
    r"\s(?:if|when|whenever|unless|because|since|before|after|so\s+that|in\s+case|while|until|even|then|rather\s+than"
    r"|instead\s+of|without)\s|[.;!?]\s|,\s+(?:and|or|but|so|then|even|because|since|as)\s|\s[–—]\s",
    re.IGNORECASE,
)
_WH = re.compile(
    r"\s+(?:that|which|what|how|where|when|whether|if|who|why|whatever|whichever|whom|whose|the\s+(?:way|ways|fact\s+that))\b",
    re.IGNORECASE,
)
_TOLD_OMITTED = re.compile(
    rf"{_TOLD_MANNER}(?:{_TOLD_END}|{_TOLD_GLUE}|\s+{_PR_PLACE})", re.IGNORECASE
)
_TOLD_BY_PRONOUN = re.compile(
    rf"{_TOLD_PRONOUN}{_TOLD_MANNER}(?:{_TOLD_END}|{_TOLD_GLUE}|\s+{_PR_PLACE}|\s+(?:in|on|at|as)\b)",
    re.IGNORECASE,
)
_PLACE_FIRST = re.compile(
    rf"{_TOLD_MANNER}\s+(?:{_PR_PLACE}(?:,?\s+(?:or|and)\s+{_PR_PLACE})?,?"
    r"|(?:clearly|explicitly|openly|honestly|briefly|here|there|below|once|up[\s-]?front))"
    r"(?=\s+(?:that|which|what|how|where|when|whether|if|who|why|the|your|any|all|every|each)\b)",
    re.IGNORECASE,
)
_SHOWN = re.compile(
    # "Traceable to an issue" is not about the tool.
    r"(?!\s+to\s+(?:an?|the)\s+(?:\w+\s+)?(?:issue|commit|request|ticket))"
    rf"{_TOLD_MANNER}(?:{_TOLD_END}|\s+(?:{_PR_PLACE}|as\s+such|as\s+(?:\w+\s+)?{_AI}|to\s+(?:us|the\s+(?:reviewers?|maintainers?"
    r"|team|readers?)|reviewers?|maintainers?|everyone|anyone|readers?)|when|if|and|or|before|so|for|with|by)\b)",
    re.IGNORECASE,
)
# "Mark it as such", "label the pull request", "flagged with a comment"
_MARKED_THING = (
    r"(?:(?:it|this|that|them|these|those|such|one)|(?:the|your|each|every|any|all|such|these|those|its|their|this|that|a|an)"
    r"\s+(?:(?!ready\b|draft\b)[\w-]+\s+){0,2}?(?:PRs?|MRs?|requests?|commits?|code|changes?|patch(?:es)?|work|contributions?"
    r"|submissions?|text|comments?|blocks?|files?|parts?|sections?|lines?|portions?|snippets?|functions?|content))"
)
_MARKED = re.compile(
    rf"(?:\s+{_MARKED_THING})?{_TOLD_MANNER}(?:{_TOLD_END}|\s+accordingly\b|\s+as\s+such\b"
    r"|\s+as\s+(?:(?!bug\b|draft\b|ready\b|feature\b)[\w-]+\s+){0,4}?"
    rf"(?:{_AI}|generated|assisted|automated|synthetic|machine[- ]\w+|non-human)"
    r"|\s+with\s+(?:an?|the|its|one|that|this)\s+(?:(?:short|clear|visible|special|separate|matching|appropriate|relevant"
    r"|corresponding|right|code)\s+)?(?:labels?|comments?|notes?|tags?|trailers?|markers?|statement|disclaimer|prefix|line)\b"
    r"(?!\s+(?:for|of|that|naming|about|from)\b)"
    rf"|{_TOLD_GLUE.replace('|with|', '|').replace('|for|', '|')}|\s+for\s+(?:us|the\s+reviewers?"
    rf"|reviewers?|(?:human\s+)?review)\b|\s+{_PR_PLACE})",
    re.IGNORECASE,
)
_ADDED_NOTE = re.compile(
    rf"\s+(?:{_NOTE_PLAIN}|{_NOTE_ON_AI})"
    # "Put [AI] in the title", "start it with AI:"
    rf"|\s+(?:[\w'’-]+\s+){{0,2}}?[\[(`'\"“]*{_AI}[\])`'\"”:]*\s+{_PR_PLACE}",
    re.IGNORECASE,
)
_ADDED_AI = re.compile(
    r"\b(?:notes?|statements?|lines?|comments?|remarks?|sentences?|descriptions?|summar(?:y|ies)|explanations?|details?"
    r"|sections?|paragraphs?|fields?|footers?|disclosures?|disclaimers?|declarations?|attributions?|info(?:rmation)?"
    r"|mentions?|words?|labels?|tags?|trailers?|notices?|acknowledg\w+|credits?|lists?|overview|report|links?|names?"
    r"|versions?|box(?:es)?|parts?|account|badge|prefix|marker)\b",
    re.IGNORECASE,
)
# "The AI section", "the tool name"
_AI_JUST_BEFORE = re.compile(
    rf"(?:{_AI}|\b(?:tools?|models?|assistants?))(?:[- ](?:use|usage|tools?|disclosure"
    r"|assistance))?[-\s\])`'\"”]+$"
    # "the existing ai-assisted repository label"
    rf"|{_AI}[- ]\w{{4,10}}ed[\])`'\"”]*\s+(?:[\w-]+\s+){{0,2}}$",
    re.IGNORECASE,
)
_PROMPTS = re.compile(
    r"\b(?:prompts?|transcripts?|(?:chat|session)\s+(?:logs?|links?|history)|disclosures?|disclaimers?"
    r"|(?:which|what)\s+(?:\w+\s+)?(?:tools?|models?|assistants?))\b",
    re.IGNORECASE,
)
# "Which platform you use" is not about the tool.
_WHICH_OTHER = re.compile(
    rf"\s+(?:which|what)\s+(?!(?:of\s+(?:it|this|that|them|these|your|the)\s+)?(?:(?:\w+\s+)?(?:{_AI}|(?:tools?|models?|assistants?"
    r"|agents?|services?|products?|prompts?)\b)|(?:ones?|parts?|portions?|sections?|lines?|files?|code|changes?|it|you|they"
    r"|was|were|is|are|has|had|kinds?|sort|extent|role|bits?|functions?|commits?|pieces?|percentage|proportion|share|work)\b))\w+",
    re.IGNORECASE,
)
_THE_NOTE = re.compile(rf"(?:{_NOTE_PLAIN}|{_NOTE_ON_AI})", re.IGNORECASE)


# "Describe how in the description", "say which."
_WH_ALONE = re.compile(
    rf"\s+(?:which|what|how|where|when|whether)(?:\s+(?:ones?|and\s+(?:how|why|where|which|what)))?{_TOLD_MANNER}"
    rf"(?:{_TOLD_END}|\s+{_PR_PLACE})",
    re.IGNORECASE,
)
# "The issue number must be mentioned": in a passive sentence the subject is what is told.
_PASSIVE = re.compile(
    r"\b(?:be|been|being|is|are|was|were|gets?)\s+(?:(?:\w+ly|also|always|then|first)\s+){0,2}$",
    re.IGNORECASE,
)
_MODAL = (
    r"(?:must|shall|should|will|needs?|has|have|had|is|are|was|were|be|been|being|gets?|can|may|ought"
    r"|also|always|then)"
)
_SUBJECT_STOPS = re.compile(
    rf"[,;:]\s+(?:(?:and|but|or|so|then)\s+)?|\b{_MODAL}\b[^,;:]{{0,120}}?\s(?:and|but|or)\s",
    re.IGNORECASE,
)
_SUBJECT_PRONOUN = re.compile(
    r"^\W*(?:(?:and|but|so|then|also|please|all|any|each|both)\s+(?:of\s+)?){0,4}"
    r"(?:(?:it|this|that|these|those|they|them|such|which|so|the\s+(?:fact|same)|everything|anything|all|both)\s+"
    rf"(?={_MODAL}\b)|(?:this|that|such)\s+(?:fact|information|use|usage|help)\b)",
    re.IGNORECASE,
)
_SUBJECT_WORK = re.compile(
    r"^\W*(?:the|your|each|every|any|all|such|an?|its|their|this|that|these|those)\s+"
    r"(?:(?:whole|entire|resulting|affected|corresponding|pull|merge|final|same|relevant|submitted)\s+){0,2}"
    r"(?:PRs?|MRs?|requests?|commits?|code|changes?|patch(?:es)?|work|contributions?|submissions?|files?|parts?|sections?"
    r"|lines?|functions?|snippets?|blocks?|output|results?|text)\s",
    re.IGNORECASE,
)
_SUBJECT_NOTE = re.compile(
    r"^\W*(?:an?|one|such\s+an?)\s+(?:(?:short|clear|brief|visible|small|separate|special|explicit|simple)\s+){0,2}"
    r"(?:notes?|comment|label|tag|line|statement|disclaimer|remark|mention|trailer|notice|declaration)\s+"
    rf"(?:{_MODAL}\b|(?:about|on|that|which|saying|stating|naming|with)\b[^.;,]{{0,60}}?(?:{_AI}|\b(?:tools?|models?|used?|it)\b))",
    re.IGNORECASE,
)


_OTHER_DISCLOSURE = re.compile(
    r"\b(?:secur\w+|vulnerab\w+|exploits?|bugs?|issues?|problems?|flaws?|weakness\w*|incidents?|breach\w*|conflicts?"
    r"|interests?|affiliat\w+|employ\w+|sponsor\w*|fund\w*|financ\w+|payments?|relationships?|licen[cs]\w+|cop(?:y|ied)\w*"
    r"|sources?|secrets?|passwords?|keys?|credentials?|names?|data|derivative|dependenc\w+|breaking|limits?|limitations?"
    r"|details|reports?|results?|numbers?|versions?)\b",
    re.IGNORECASE,
)


# Who answers for what: "the author is responsible for the change".
_ANSWERS = re.compile(
    r"\b(?:responsib\w+|accountab\w+|answerable|ownership"
    r"|(?<!your )(?<!their )(?<!its )(?<!his )(?<!her )(?<!my )(?<!our )(?<!the )(?<!an )owns?"
    r"|vouch(?:es)?|stands?\s+behind|answers?(?=\s+for\b)"
    r"|authors?(?=\s+of\b))\b",
    re.IGNORECASE,
)
_NOT_THE_AUTHOR = re.compile(
    r"\b(?:we|our|maintainers?|reviewers?|project|team|managers?|organi[sz]ation|foundation|company|vendor|provider|nobody"
    r"|no\s+one|not|no|never)\b|n['’]t\b",
    re.IGNORECASE,
)
_THE_AUTHOR = re.compile(
    r"\b(?:you|I|your|yours|yourself|contributors?|authors?|submitters?|humans?|persons?|people|anyone|everyone|whoever|who|they"
    r"|their|he|she|user|users|developers?)\b",
    re.IGNORECASE,
)
_ANSWERED_FOR = re.compile(
    r"\s+(?:for|of|behind|over|about|to)?\s*(?:(?:all|any|both|the\s+whole\s+of|\d+\s?%)\s+(?:of\s+)?)?"
    rf"(?:{_THE_WORK}|(?:the|your|its|their|any|all|every|each|this|that|these|those|such|an?)\s+(?:[\w'’-]+\s+){{0,3}}?(?:quality"
    r"|correctness|accuracy|outcomes?|consequences?|bugs?|mistakes?|errors?|defects?|behaviou?rs?|contents?|use|usage|decisions?"
    r"|copyright|licen[cs]ing|compliance|originality|validity|legality|provenance|origins?|maintenance|issues?|problems?|actions?|code|change|work|whole|modifications?"
    r"|fix(?:es)?|features?|documents?|final\s+\w+)\b|everything\b|anything\b|whatever\b|what\b|whether\b|it\b|them\b"
    r"|issues?\b|problems?\b|bugs?\b|errors?\b"
    r"|(?:ensuring|making\s+sure|checking|verifying|reviewing|testing|understanding|validating|explaining|having|knowing"
    r"|editing|correcting|fixing|vetting|reading|maintaining|(?:the\s+)?(?:quality|correctness|accuracy|legality|licen[cs]ing|compliance))\b"
    r"|(?:code|changes|contributions?|work|content|patches|submissions?|commits?|pull\s+requests?|PRs)\b)",
    re.IGNORECASE,
)


def _answers_for_something_else(clause: str, start: int) -> bool:
    """True when nobody who contributes answers for the work in this clause."""
    for word in _ANSWERS.finditer(clause, start):
        after = clause[word.end() :]
        if re.match(r"\s+(?:for|of|about|over)\b", after) and not _ANSWERED_FOR.match(after):
            continue
        # "If you use AI, the maintainers are responsible": who stands closest to the word
        front = re.split(r"[,;:]\s|\b(?:and|but|while)\s", clause[: word.start()])
        for part in reversed(front):
            if _THE_AUTHOR.search(part) or _NOT_THE_AUTHOR.search(part):
                break
        else:
            return False
        others, author = _NOT_THE_AUTHOR.search(part), _THE_AUTHOR.search(part)
        if not others or (author and author.start() > others.start()):
            return False
    return _ANSWERS.search(clause, start) is not None


def _subject_of(clause: str, verb: re.Match[str]) -> str:
    """The subject of a passive verb: "the tool" in "If AI was used, the tool must be named"."""
    front = clause[: verb.start()]
    for cut in reversed([0, *(stop.end() for stop in _SUBJECT_STOPS.finditer(front))]):
        subject = front[cut:]
        if re.match(rf"\W*(?:{_MODAL}\b|$)", subject, re.IGNORECASE):
            # "AI-generated code, including its tests, must be labelled"
            continue
        if re.match(r"\W*(?:if|when|whenever|where|in\s+case)\b", subject, re.IGNORECASE):
            return ""
        return subject
    return ""


_AS_AI = re.compile(
    rf"\bas\s+(?:such\b|(?:[\w-]+\s+){{0,4}}?(?:{_AI}|generated|assisted|automated|synthetic"
    r"|machine[- ]\w+|non-human))",
    re.IGNORECASE,
)
# "declared as a draft", and not "as such", "as AI-generated" or "as part of the description"
_AS_OTHER = re.compile(
    r"\s+as\s+(?!(?:of|part|well|soon|early|described|explained|required|specified|outlined|stated|shown|set|per|follows"
    rf"|such|(?:[\w-]+\s+){{0,3}}?(?:{_AI}|generated|assisted|automated|synthetic|machine[- ]\w+"
    r"|non-human))\b)",
    re.IGNORECASE,
)


# "If a test is flaky, say so": "so" stands for what the condition says. In "If you used one, say
# so" and "When you open the pull request, mention it" that is the AI use.
_CONDITION_FIRST = re.compile(
    r"(?:^\W*|[;:,]\s+|\b(?:and|but|also|please)\s+)(?:if|when|whenever|where|once|as\s+soon\s+as|in\s+case|should|in\s+the"
    r"\s+event\s+that)\s+(?P<what>[^.;:]{1,160}?),\s",
    re.IGNORECASE,
)
_CONDITION_LAST = re.compile(
    r"^(?:\s+(?:so|it|this|that|them|us|me|about\s+(?:it|this|that)))?\s+(?:if|when|whenever|once|in\s+case)\s+(?P<what>[^.;:]{1,160})",
    re.IGNORECASE,
)
_ON_AI_USE = re.compile(
    rf"{_AI}|\b(?:tools?|models?|assistants?|agents?|chatbots?|bots?|generated|assisted|automat\w+|machine|prompts?)\b"
    r"|\b(?:used?|using|tried|try|rel(?:y|ied)\s+on|had|got|took)\s+(?:one|any|it|them|these|those|some|such|this|that|either)\b"
    r"|\b(?:one|it|they|any|some|something|someone)\s+(?:of\s+(?:them|these|those)\s+)?(?:else\s+)?(?:(?:has|have|had|also)\s+)?"
    r"(?:wrote|written|helped|generated|made|produced|did|suggested|contributed)\b"
    r"|\b(?:you|they|it|one|this|that|any|contributors?)\s+(?:did|do|does|have|has|had|was|were|is|are|applies|apply)"
    r"(?:\s+(?:so|the\s+case|true|to\s+you|apply))?\s*$|^\W*(?:so|yes|applicable|relevant|true|needed|necessary|possible|not)\W*$"
    r"|(?<!need )(?<!want )(?<!for )(?<!with )\bhelp(?:ed)?\b|\b(?:not"
    r"|n['’]t)\s+(?:\w+\s+){0,3}?(?:your\s+own|by\s+hand|yourself|human)\b"
    # "When you open the pull request, mention it"
    r"|\b(?:open|submit|send|creat|fil|mak|post|writ|push|commit|contribut|propos|upload|describ)\w*\s+(?:(?:an?|the|your|any"
    r"|such)\s+)?(?:\w+\s+)?(?:PRs?|pull\s+requests?|MRs?|merge\s+requests?|patch(?:es)?|issues?|contributions?|changes?"
    r"|commits?|descriptions?|code|work|reports?)\b|\byou\s+(?:submit|contribute|send\s+it|submit\s+it|open\s+it)\b",
    re.IGNORECASE,
)


def _stands_for_another(clause: str, verb: re.Match[str]) -> bool:
    """True when "it" or "so" after this verb stands for a condition that is not about AI use."""
    conditions = list(_CONDITION_FIRST.finditer(clause, 0, verb.start()))
    last = conditions[-1] if conditions else None
    if last is not None and not _ON_AI_USE.search(last["what"]):
        # "If in doubt, disclose it" is about the AI use all the same.
        return not re.match(r"(?:disclos|declar)", verb[0], re.IGNORECASE) or bool(
            _OTHER_DISCLOSURE.search(last["what"])
        )
    after = _CONDITION_LAST.match(clause[verb.end() :])
    return bool(
        last is None
        and after
        and not re.match(r"\s+(?:it|this|that|them)\b", after[0])
        and not _ON_AI_USE.search(after["what"])
        and not re.match(r"(?:disclos|declar)", verb[0], re.IGNORECASE)
    )


def _subject_told(subject: str, verb: re.Match[str], after: str) -> bool:
    """True when the subject of a passive verb is the AI use: "the tool must be named"."""
    about_ai = bool(_SUBJECT_PRONOUN.match(subject) or _TOLD_AI.search(subject))
    if verb["add"]:
        # "A note must be added to the description", "the model name must be in the message"
        return bool(
            _PROMPTS.search(subject)
            or (_SUBJECT_NOTE.match(subject) and _TOLD_OMITTED.match(after))
            or (
                about_ai
                and re.search(
                    r"\b(?:use|usage|tools?|models?|names?|extent)\b", subject, re.IGNORECASE
                )
                and re.match(rf"{_TOLD_MANNER}\s+{_PR_PLACE}", after, re.IGNORECASE)
            )
        )
    if verb["mark"]:
        marked = _MARKED.match(after)
        return bool(
            marked and (about_ai or _SUBJECT_WORK.match(subject) or _AS_AI.search(marked[0]))
        )
    if verb["show"]:
        return bool(about_ai and _SHOWN.match(after))
    if verb[0].lower().startswith("disclos") and subject and not _OTHER_DISCLOSURE.search(subject):
        # "Trivial completions need not be disclosed"
        about_ai = True
    return about_ai and not _AS_OTHER.match(after)


def _told(clause: str, verb: re.Match[str]) -> bool:
    """True when what ``verb`` tells, marks or adds is the AI use."""
    after = clause[verb.end() :]
    other = _stands_for_another(clause, verb)
    if not verb["frank"] and _PASSIVE.search(clause, max(0, verb.start() - 40), verb.start()):
        subject = _subject_of(clause, verb)
        if other and _SUBJECT_PRONOUN.match(subject) and not _TOLD_AI.search(subject):
            return False
        return _subject_told(subject, verb, after)
    if _WH_ALONE.match(after):
        return not other
    place = _PLACE_FIRST.match(after)
    if place:
        # "Include in the message, or in the description, the prompts you used"
        after = after[place.end() :]
    if verb["mark"]:
        marked = _MARKED.match(after)
        if marked and (not other or _AS_AI.search(marked[0])):
            return True
    elif other:
        pass
    elif verb["show"]:
        if _SHOWN.match(after):
            return True
        pronoun = _TOLD_BY_PRONOUN.match(after)
        if pronoun and re.search(_PR_PLACE, after[: pronoun.end() + 60]):
            # "document it in the description"
            return True
        if not _WH.match(after) and not re.match(
            r"\s+(?:the|your|its|any|all|every|each)\b", after
        ):
            return False
    elif verb["add"]:
        if _ADDED_NOTE.match(after) or _TOLD_BY_PRONOUN.match(after):
            return True
    elif _TOLD_BY_PRONOUN.match(after) or (
        not place and _TOLD_OMITTED.match(after) and not _WH.match(after)
    ):
        return True
    # The object up to "if", "when" or the next statement. "Say when you used it" starts with one.
    question = _WH.match(after)
    stop = _TOLD_STOPS.search(after, question.end() if question else 1)
    if (
        question
        and stop
        and re.match(
            r",\s+(?:and|or)\s+(?:the\s+)?\w+\s+(?:is|are|was|were)\b", after[stop.start() :]
        )
    ):
        # "that the code, the comments, and the docs are LLM-generated" goes on
        stop = _TOLD_STOPS.search(after, stop.end())
    end = stop.start() if stop else len(after)
    if _WHICH_OTHER.match(after):
        return False
    if verb["add"] and not question and not _PROMPTS.search(after, 0, end):
        # "Include the generated files" adds no note about them.
        note = _ADDED_AI.search(after, 0, end)
        if note is None:
            return False
        if _AI_JUST_BEFORE.search(after, 0, note.start()):
            return True
        after = after[note.start() : end]
        end = len(after)
    return _TOLD_AI.search(after, 0, end) is not None


def _tells_something_else(clause: str, start: int, end: int) -> bool:
    """True when a disclosure rule that matched tells of something other than the AI use.

    "Contributors who use Copilot must mention the issue they fix."
    """
    front, hit, rest = (
        _PARENTHETICAL.sub("", part) for part in (clause[:start], clause[start:end], clause[end:])
    )
    clause, start, end = front + hit + rest, len(front), len(front) + len(hit)
    verbs = [
        verb
        for verb in _TELLING.finditer(clause, start)
        if not _ALSO_A_NOUN.match(verb[0])
        or _VERB_PLACE.search(clause, max(0, verb.start() - 40), verb.start())
    ]
    if any(_told(clause, verb) for verb in verbs) or _THE_NOTE.search(clause):
        return False
    # Without a verb only a noun was read: "must have a feature flag". "Disclosure is required"
    # and "in full transparency" have neither.
    return any(verb.start() < end for verb in verbs) or (
        _TELLING.search(clause, start, end) is not None
        and not re.search(
            r"\b(?:disclos|declar|transparen|honest|open|credit)", clause[start:end], re.IGNORECASE
        )
    )


def _narrow_disclosure(text: str) -> bool:
    """A disclosure rule about images only, or about quoted AI text in comments only."""
    text = _A_NOTE.sub("leave a note", _PREFIX_THE_TITLE.sub("mark it with", text))
    text = _PLACE_SAYS.sub("it ", text)
    outside = _PARENTHETICAL.sub(" ", text)
    if _CODE_OBJECT.search(outside):
        return False
    # "state it in the description" names a place. "AI text in your comments
    # must be disclosed" names what the rule covers.
    verb = _DISCLOSURE_VERB.search(outside)
    if verb is not None:
        outside = outside[: verb.end()] + _DISCLOSURE_PLACE.sub(" ", outside[verb.end() :])
    return bool(_NARROW_OBJECT.search(text) or _TEXT_OBJECT.search(outside))


def _only_text(text: str) -> bool:
    """True for a sentence about written text, such as comments on a pull request, and not code."""
    outside = _PRODUCT_NAME.sub(" ", _PARENTHETICAL.sub(" ", text))
    without_places = _TEXT_AT_PLACE.sub(lambda m: m.group(1) or m.group(2), outside)
    return bool(_TEXT_OBJECT.search(outside)) and not _CODE_OBJECT.search(without_places)


_NEXT_STATEMENT = re.compile(
    r"\s*[:–—]\s+(?=(?:they|it|this|these|those|you|your|we|please|such)\b)", re.IGNORECASE
)


# "Work that copies from external sources without attribution" credits people and not a tool.
_COPIED = re.compile(
    r"\b(?:cop(?:y|ies|ied|ying)\b(?!\s+(?:and|\W)\s*past)[^.;]{0,40}?\bfrom|taken\s+from|borrow\w*"
    r"|external\s+sources?|third[- ]part(?:y|ies)|original\s+(?:authors?|sources?)|copyright\w*"
    r"|licen[cs]\w*"
    r"|plagiari\w*)\b",
    re.IGNORECASE,
)


def _ban_or_conditional(
    text: str, anchor: int | None = None, span: tuple[int, int] | None = None
) -> str:
    """The category of a sentence that matched a ban rule.

    It stays a ban unless it covers one narrow thing or written text only
    (narrow), its condition is disclosure or what it forbids is hidden AI use
    (disclosure), or it is qualified by missing human involvement (conditional).

    ``anchor`` is where the AI term that the rule matched begins. Without it the
    first AI term of the sentence is used. ``span`` is the text the rule matched:
    "undisclosed" counts in it or before it, so that "we do not accept AI code,
    and do not hide AI use" stays a ban.
    """
    missing = _missing(text)
    # "AI code without attribution" is about the code, and "AI co-authors" about the credit.
    if _is_narrow(
        _MISSING.sub(" ", text) if missing == DISCLOSURE and not _COPIED.search(text) else text
    ):
        return NARROW
    near = text if span is None else text[: span[1]]
    if missing == DISCLOSURE or _UNDISCLOSED.search(near):
        return DISCLOSURE
    if _about_ai_text(text):
        return NARROW
    if (
        missing == REVIEW
        or _CLAUSE_QUALIFIER.search(text)
        or _SCOPE_FOLLOWS.search(text)
        or _LIST_LEAD.search(text)
        or _REVIEW_MISSING.search(text)
        or _NOT_JUST.search(near)
    ):
        return CONDITIONAL
    if _OTHER_CONDITION.search(text):
        return NARROW
    first = _AI_RE.search(text, anchor or 0)
    if first is not None and _LISTED.search(text, 0, first.start()):
        first = _AI_RE.search(text, 0, first.start()) or first
    if first is not None:
        if _VIBE.match(first.group(0)):
            return CONDITIONAL
        before = text[max(0, first.start() - _QUALIFIER_BEFORE) : first.end()]
        after = text[first.end() : first.end() + _QUALIFIER_AFTER]
        after = _ENUMERATION.split(after, maxsplit=1)[0]
        after = _NEXT_IN_LIST.split(after, maxsplit=1)[0]
        if _NEAR_QUALIFIER.search(before + after):
            return CONDITIONAL
        # Strictly before the term, so "large language models" is not a quantity.
        ahead = text[max(0, first.start() - _QUALIFIER_BEFORE) : first.start()]
        if _MOSTLY_BY_AI.search(ahead):
            return CONDITIONAL
        mostly = _QUANTITY_BEFORE.search(ahead)
        if mostly is not None and not _RULE_COMES_NEXT.match(ahead, mostly.end()):
            return NARROW
        if _SIZE_BEFORE.search(ahead):
            return NARROW
    penalty = _PERSON_PENALTY.search(text)
    if penalty and not _PLAIN_USE.search(text) and (span is None or penalty.start() < span[1]):
        # A penalty for something else: "Accounts that use AI to spam us will be blocked".
        # Not "AI code is not accepted, and people who send it will be blocked".
        return NARROW
    # A ban on AI-written text, such as comments or bug reports, says nothing
    # about AI-written code, so it is a narrow restriction.
    if _SPEECH.search(text) or (_OWN_WORDS.search(text) and not _CODE_OBJECT.search(text)):
        return NARROW
    # "AI-written descriptions are not allowed: they must show that you understand the code"
    first_statement = _NEXT_STATEMENT.split(text, maxsplit=1)[0]
    return NARROW if _only_text(first_statement) else BAN


def _about_ai_text(text: str) -> bool:
    """True for "AI-generated comments", and not for "AI-generated text or code"."""
    outside = _PRODUCT_NAME.sub(" ", _PARENTHETICAL.sub(" ", text))
    marker = _AI_TEXT.search(outside)
    if marker is None:
        return False
    tail = outside[marker.end() : marker.end() + 30]
    return not (_AND_MORE.match(tail) and _CODE_OBJECT.search(tail))


# What limits a ban to some AI work: "... that skip the template", "... if the template is
# missing", "... in the core module".
_WHICH_ONES = re.compile(
    r"(?<![,(])\s(?P<those>(?:that|which|who|whose)\s[^.;]{1,120})"
    r"|(?<!\beven)(?<!\bregardless)[\s,]\s*(?P<when>(?:if|unless|until|when(?:ever)?|where)\s"
    r"[^.;]{1,120})",
    re.IGNORECASE,
)
# Between the AI term and "that": "AI-generated pull requests that", not "AI agents are not
# permitted to commit here, and do not conceal that".
_NOT_A_VERB = r"(?!(?:is|are|was|were|be|will|not|do|does|and|or|means?|implies|imply)\b)"
_SAME_NOUN = re.compile(
    rf"\W{{0,2}}(?:{_NOT_A_VERB}[\w/'’-]+\s+){{0,4}}(?:{_NOT_A_VERB}[\w/'’-]+)?\s*", re.IGNORECASE
)
_NEW_STATEMENT = re.compile(
    r",?\s+(?:and|so|because|since)\s+|,\s+or\s+"
    # "..., as the licence is unclear", not "..., as an exception"
    r"|,\s+as\s+(?!(?:long|soon)\s+as\b)(?=(?:it|they|we|you|I|this|that|these|those|there|most|many|such)\b"
    r"|[^.;,]{1,60}?\b(?:is|are|was|were|has|have|had|do|does|can|cannot|could|may|might|will|would|must|should"
    r"|makes?|takes?|costs?|needs?|creates?|raises?|leads?|tends?|comes?|carr(?:y|ies)|contains?)\b|n't\b)",
    re.IGNORECASE,
)
# "Until the copyright question is settled" is for now and not for some of the work.
_OPEN_QUESTION = (
    r"[^.;,]{0,60}?\b(?:legal\w*|copyright\w*|licen[cs]\w*|courts?|laws?|lawyers?|situation|status|questions?"
    r"|matter|debate)\b"
)
# "... if we notice them", "... that were written by Copilot": no limit.
_NO_LIMIT = re.compile(
    r"^(?:(?:if|when(?:ever)?|where)\s+(?:(?:we|I|it\s+is|they\s+are|one\s+is|you\s+are)\s+)?"
    r"(?:\w+ly\s+)?(?:see|find|found|notic\w+|spot\w*|detect\w*|suspect\w*|recogni[sz]\w+"
    r"|discover\w*|encounter\w*|com\w+\s+across|possible|contributing)\b"
    rf"|(?:if|when)\s+(?:it\s+comes\s+to|you\s+ask|in\s+doubt)\b|until\s+(?:further\s+notice\b|{_OPEN_QUESTION})"
    r"|if\s+you\s+are\s+an?\s+(?:\w+\s+)?(?:contributor|developer|author|human|person)\s*$"
    r"|(?:that|which)\s+(?:is|are|was|were|has\s+been|have\s+been|you)\s+(?:\w+\s+)?(?:written"
    r"|generated|produced|created|made|authored|wrote|made)\s+(?:\w+\s+){0,2}?(?:by|with|using)\b)",
    re.IGNORECASE,
)
_LEFT_OUT = re.compile(
    r"\b(?:not|never|no|nobody|without|unless|until|cannot|unable|fail\w*|forg[eo]t\w*|hid\w*|un(?:disclosed"
    r"|declared|label+ed|marked|reviewed|tested|read|checked|verified))\b|n['’]t\b",
    re.IGNORECASE,
)
# "Do not submit AI code before you have read it", not "AI code is not accepted, please read
# this before you start".
_NOT_BEFORE = re.compile(
    r"(?:-[\w-]+)?(?:\s+(?!(?:please|read|see|check|ask|note|think|remember|and|or|so|but|as)\b)[\w/'’-]+){0,5}?"
    r"\s+(?:before|prior\s+to)\s+(?P<what>[^.;]{1,120})",
    re.IGNORECASE,
)
# "AI patches are closed before anyone reads them" is a ban.
_TURNED_AWAY = re.compile(
    r"\b(?:clos|reject|declin|delet|remov|discard|ignor|block|lock|revert|refus|dismiss|turn)(?:e|es|ed|ing|s)?\b",
    re.IGNORECASE,
)
_ALL_WORK = (
    r"(?:code(?:base)?|contributions?|PRs?|MRs?|pull|merge|patch(?:es)?|commits?|changes?|anything"
    r"|everything|any|every|this|projects?|repo\w*)"
)
_PART = (
    # "Some parts" and "parts of the code", not "in whole or in part".
    r"(?:modules?|packages?|components?|director(?:y|ies)|folders?|subsystems?"
    r"|(?:(?<=some )|(?<=certain )|(?<=core )|(?<=critical )|(?<=sensitive ))(?:parts|areas)"
    r"|parts?\s+of\s+(?:the|our|this)|layers?|crates?|drivers?|parsers?|core(?=\s*(?:$|[.,;:!)]|and\b|or\b))|tests?|docs|documentation|docstrings?|examples?"
    r"|tutorials?|algorithms?|headers?|schemas?|migrations?|(?:[\w-]+[- ])?(?:related|sensitive"
    r"|critical)\s+(?:code|parts?|changes?|work))"
)
_AND_ALL = rf"(?!\s*(?:,|/|and\b|or\b|&)\s*(?:(?:and|or|the|other)\s+)*{_ALL_WORK}\b)"
# "in this folder", "there": not the whole project.
_ONE_PLACE = (
    r"\b(?:in|inside|within|under|to|for|on)\s+(?:this|that|these|those)\s+(?:\w+\s+)?"
    r"(?:director(?:y|ies)|folders?|files?|sub\w+|parts?|areas?|sections?\s+of\s+the\s+code)\b"
    r"|\b(?:in|inside|within|under|to|for|on)\s+(?:that|these|those)\s+(?:\w+\s+)?"
    r"(?:modules?|packages?|components?|crates?)\b|(?<!\bout )(?<!\bup )(?<!\bover )\bthere\s*(?:$"
    r"|[.,;!)]|either\b|because\b)"
)
_ONE_PART = re.compile(
    rf"{_ONE_PLACE}|"
    r"(?:\b(?:in|inside|within|for|on|touching|affecting)|\b(?:changes?|contributions?|commits?"
    r"|patch(?:es)?|PRs?|pull\s+requests?|code|fixes|edits|additions|improvements|updates)\s+to)\s+"
    r"(?:(?:the|some|certain|new|its|all)\s+)?"
    rf"(?:(?!{_ALL_WORK}\b|our\b)[\w/.-]+\s+){{0,3}}?{_PART}\b{_AND_ALL}"
    rf"|{_AI}[- ]?(?:generated|written|authored|produced|created|made)\s+(?:unit\s+)?(?:tests?|docs"
    rf"|documentation|docstrings?|examples?|tutorials?|release\s+notes|changelogs?)\b{_AND_ALL}"
    rf"|\bto\s+(?:write|create|generate|produce|make)\s+(?:the\s+|your\s+|any\s+)?(?:unit\s+)?"
    rf"(?:tests?|docs|documentation|docstrings?|examples?|tutorials?|changelogs?)\b{_AND_ALL}",
    re.IGNORECASE,
)


# "... not even for tests" adds weight and no limit.
_NOT_EVEN = re.compile(r",?\s*\b(?:not\s+even|including)\b", re.IGNORECASE)


# A condition that is AI use itself: "If you used AI", "when a patch is AI-generated".
_USES_AI = re.compile(
    r"\b(?:use[sd]?|using|rel(?:y|ies|ied|ying)\s+on|employ\w*|turn(?:ed)?\s+to|work(?:ed)?\s+with|ask(?:ed)?"
    r"|let|prompt(?:ed)?|submit\w*|send\w*|sent|open\w*|contribut\w*|includ\w*|contain\w*|paste[ds]?|copy"
    r"|copied|post(?:ed)?|involv\w*|comes?|came|find|see|notice|detect|suspect|spot|writ(?:e|ten)|wrote"
    r"|generate[ds]?|produced?|created?|made|make|authored|have|has|had|got|looks?|seems?|appears?|sounds?)"
    rf"\s+(?:[\w'-]+\s+){{0,6}}?{_AI}"
    rf"|\b(?:is|are|was|were|been|being)\s+(?:(?:\w+ly|all|also|just|an?|the|in\s+part)\s+){{0,2}}{_AI}"
    rf"|{_AI}[^.;,]{{0,40}}?(?<!-)\b(?:wrote|written|writes|generated|produced|made|created|helped|used"
    r"|involved|assisted|did|contributed|touched|came|authored|submitted|included|found|detected|sent"
    r"|spotted|noticed|present)\b(?!\s+(?:code|content|PRs?|pull|patch\w*|changes?|contributions?|text))"
    r"|\b(?:written|drafted|generated|produced|created|made|prepared|coded)\s+(?:\w+\s+)?(?:by|with|using)\s+"
    r"(?:an?\s+|your\s+)?(?:assistant|agent|model|bot|chatbot|generator)\b",
    re.IGNORECASE,
)
_DOUBT = re.compile(
    r"\b(?:unsure|uncertain|unclear|unknown|doubt\w*|questions?|concerns?|breaks?|fails?)\b"
    r"|\b(?:not|n't)\s+(?:\w+\s+)?(?:sure|certain|clear|confident|comfortable|know)\b",
    re.IGNORECASE,
)


def _condition(which: str) -> str | None:
    """What a condition makes of a ban, or None when the ban stays a general one.

    "If you did not tell us" makes it a disclosure rule, "that you have not reviewed"
    a review rule, and "if the licence is unclear" a rule for some cases only.
    """
    which = which.strip(" ,")
    if _NO_LIMIT.match(which) or _NOT_A_CONDITION.match(which):
        return None
    if _ISSUE_LABEL.search(which):
        return NARROW
    missing = _LEFT_OUT.search(which)
    about = _about(which[missing.start() :]) if missing else None
    if about is not None:
        return DISCLOSURE if about == DISCLOSURE else CONDITIONAL
    if _USES_AI.search(which) and not _DOUBT.search(which):
        return None
    return NARROW


# "If the licence is unclear, AI-generated code is not accepted". Not "Even if it works, ...",
# "While we like new tools, ..." or "If you are new here, please note that ...".
_LEADING = re.compile(
    r"^\W*(?:(?:please|note|also|and|but|so|however|then|that)\W+){0,3}"
    r"(?P<when>(?:if|unless|until|when(?:ever)?|where|once|in\s+case|as\s+soon\s+as|after|during)\s"
    r"(?:[^.;:]|\.(?=\d)){1,160}?),\s*(?:then\s+)?(?P<rest>(?:[\w'-]+\s+){0,5})$",
    re.IGNORECASE,
)
_KEEP_IN_MIND = re.compile(r"\b(?:note|mind|aware|remember|know|understand)\b", re.IGNORECASE)


def _condition_before(clause: str, begin: int) -> str | None:
    """What the condition in front of a ban that starts at ``begin`` makes of it."""
    lead = _LEADING.match(clause, 0, begin)
    if lead is None or _KEEP_IN_MIND.search(lead["rest"]):
        return None
    if lead["when"].lower().startswith(("after", "during")):
        return NARROW if _limit_in_front(clause, begin, begin)[0] else None
    return _condition(lead["when"])


def _limited(clause: str, term_end: int, rule_end: int) -> str | None:
    """The category of a ban that names only some AI work, or None for a general ban."""
    after = _NEW_STATEMENT.search(clause, max(term_end, rule_end))
    stated = clause[: after.start()] if after else clause
    for limit in _WHICH_ONES.finditer(stated, term_end):
        if _ENUMERATION.search(stated, term_end, limit.start()):
            # "..., including contributions made by agents that ..." gives examples.
            break
        if limit["those"] and not _SAME_NOUN.fullmatch(stated, term_end, limit.start()):
            continue
        category = _condition(limit["those"] or limit["when"])
        if category is not None:
            return category
    wait = _NOT_BEFORE.match(stated, max(term_end, rule_end))
    closed = wait and _TURNED_AWAY.search(stated, 0, wait.start("what"))
    if wait and not (closed and _ANY_LOOK.match(wait["what"])):
        about = _about(wait["what"])
        return DISCLOSURE if about == DISCLOSURE else CONDITIONAL if about else NARROW
    stated = _NOT_EVEN.split(_PARENTHETICAL.sub(" ", stated), maxsplit=1)[0]
    return PARTIAL if _ONE_PART.search(stated) else None


# ------------------------------------------------------------ rules with a limit
# People who are only some of those who read the file.
_GROUP = (
    r"(?:(?:the|our|all|any|some|GSoC|other|fellow|core|current|new)\s+){0,3}"
    r"(?:students?|interns?|beginners?|newcomers?|newbies|novices?|juniors?|mentees?|applicants?"
    r"|candidates?|trainees?|participants|maintainers?|committers?|reviewers?|mentors?|employees?|staff"
    r"|(?<!community )members?|core\s+(?:team|developers?|contributors?)|team"
    r"|(?:new|first[- ]time|experienced|trusted|established|regular|returning|long[- ](?:time"
    r"|standing)"
    r"|frequent|senior|junior|inexperienced|unknown|anonymous|unvetted|paid|approved|verified"
    r"|occasional|casual)\s+(?:\w+\s+)?(?:contributors?|developers?|authors?|users?|people|accounts?))"
)
# "Students must not use AI tools", "Experienced contributors may use Copilot": says nothing
# about everyone else. Not "Maintainers will not accept AI code", which is for everyone, and
# not "Contributors and maintainers must not use AI tools".
_FOR_SOME = re.compile(
    rf"(?<!and )(?<!or )(?<!nor )(?<!including )\b{_GROUP}(?:\s*(?:,|,?\s*and"
    rf"|,?\s*or)\s+{_GROUP}){{0,3}}"
    r"(?:\s+(?:of|at|from|in|with|who|that)\s+[^.;,]{1,40}?)?\s+(?:(?:also|still|only|now)\s+)?"
    r"(?:must|may|can|cannot|should|shall|(?:is|are)\s+(?:[\w'’]+\s+){0,2}?(?:allowed|permitted|free|welcome"
    r"|asked|encouraged|expected|supposed|forbidden|prohibited|barred|banned)|ha(?:s|ve)\s+to|needs?\s+to)\b"
    r"[^.;,]{0,30}?\b(?:us(?:e|ing)|work\s+with|rely\s+on|submit|send|open|writ(?:e|ing)|generat(?:e|ing)"
    r"|creat(?:e|ing)|contribut(?:e|ing)|produc(?:e|ing)|post|publish|includ(?:e|ing)|paste|turn\s+to|employ)\b"
    # "Contributors who are new to the project", "contributors with commit access"
    r"|\b(?:contributors?|people|developers?|authors?|anyone|those|users?)\s+(?:(?:who|that)\s+(?:are|is)\s+"
    rf"(?:(?:still|relatively|very|brand|an?|the|our)\s+){{0,2}}(?:new\b|{_GROUP}\b)"
    r"|with(?:out)?\s+(?:\w+\s+){0,2}?(?:access|rights|permissions?|experience)\b)"
    # "If you are new here, do not use AI tools", not "If you are new here, please read this"
    rf"|\b(?:if|when|while|as\s+long\s+as|since|because)\s+you(?:\s+are|['’]re)\s+(?:(?:an?|one\s+of)\s+)?"
    rf"(?:{_GROUP}|new)\b[^.;:,]{{0,60}},\s+(?:please\s+)?(?:do\b|don['’]t|you\b|never\b|avoid\b|no\b|{_AI})"
    rf"|\bas\s+(?:an?|one\s+of)\s+{_GROUP}\b(?!,?\s+(?:I|we)\b)"
    # "For students, AI tools are not allowed", "AI tools must not be used by students"
    rf"|(?:^|[.;:]\s+)\W*for\s+{_GROUP}\s*,"
    rf"|\b(?:used|submitted|written|sent|created|opened|generated|posted)\s+by\s+{_GROUP}\b"
    # "the use of AI tools by maintainers"
    rf"|\b(?:use|usage)\s+of\s+(?:\w+\s+){{0,2}}?{_AI}(?:[- ]\w+)?\s+by\s+{_GROUP}\b"
    # "AI tools must not be used by children"
    r"|\b(?:used|employed|operated)\s+by\s+(?!(?:you|us|me|any\w*|every\w*|all|contributors?|authors?|submitters?"
    r"|people|developers?|the\s+(?:contributors?|authors?|submitters?|people|project|community)|humans?|others?)\b)\w",
    re.IGNORECASE,
)
_FROM_A_GROUP = re.compile(rf"{_GROUP}\b", re.IGNORECASE)
# "Not accepted during the freeze", "allowed for up to 50 lines", "AI-generated refactorings
# are not accepted": a rule for some times, places, people or kinds of work. It is shown and
# does not decide the verdict.
_LIMITS = re.compile(
    r"(?<!without )\b(?:outside(?:\s+of)?(?!\s+(?:contribut\w+|developers?|people|pull|PRs?|patches"
    r"|help)\b)"
    r"|except(?:ing)?|apart\s+from|aside\s+from|other\s+than"
    r"|with\s+the\s+exception\s+of|save\s+for|excluding)\s+(?!that\b)\w"
    r"|\b(?:more|larger|longer|bigger|fewer|less|greater|smaller|shorter)\s+than\s+(?:an?\b|the\b|\d|one\b"
    r"|two\b|three\b|five\b|ten\b|half\b)"
    r"|\b(?:over|above|exceeding|beyond|under|below)\s+\d|\bup\s+to\s+(?:\d|an?\s|one\b|two\b|three\b|five\b|ten\b)"
    r"|\bin\s+case\s+(?!of\s+doubt)|\bat\s+most\b|(?<!not )\blimited\s+to\b|\bper\s+(?:person"
    r"|contributor|author|user|day|week|month)\b"
    r"|\bafter\s+[^.;,]{0,40}?\b(?:freeze|release|cut-?off|deadline|beta|days?|weeks?|months?|hours?|merged"
    r"|inactivity)\b"
    r"|\b(?:your|their|the|a|for|in|on|as|with)\s+(?:very\s+)?first\s+(?:\w+\s+){0,2}?(?:pull\s+requests?|PRs?|contributions?"
    r"|patch(?:es)?|commits?|issues?)\b"
    r"|\b(?:from|by|for)\s+(?:(?:brand[- ])?new|first[- ]time|unknown|anonymous|junior"
    r"|inexperienced|unvetted)\s+"
    r"(?:\w+\s+)?(?:contributors?|accounts?|people|users?|authors?|developers?|members?|submitters?)\b"
    # "are often rejected", "ideally, do not use AI"
    rf"|\b{_SOME_OF_THE_TIME}\s+(?:to\s+)?(?:be\s+)?(?:\w+ly\s+)?"
    r"(?:closed|rejected|declined|refused|removed|ignored|reverted|turned\s+(?:away|down)|sent\s+back)\b"
    r"|\b(?:ideally|preferably)\b|\b(?:if|where|when(?:ever)?)\s+(?:at\s+all\s+)?possible\b"
    rf"|\b{_RULERS}(?:['’]ll)?\s+(?:(?:will|shall|do|does)\s+)?{_SOME_OF_THE_TIME}\s+"
    r"(?:do(?:es)?\s+not|don['’]t|doesn['’]t|cannot|can['’]t|will\s+not|won['’]t|(?:reject|refuse|decline"
    r"|close|revert|delete|remove|ban|forbid|prohibit|disallow|accept|allow|merge)s?)\b"
    rf"|^\W*{_SOME_OF_THE_TIME}\b"
    rf"|\bin\s+(?:many|some|certain|rare|few|special|exceptional|specific|selected|other)\s+{_CASES}\b"
    r"|\bin\s+(?:most|many|some|certain|rare|few|special|exceptional|specific|selected|other)\s+(?:\w+\s+)?"
    r"(?:places|areas|parts)\b"
    r"|\bwithin\s+(?:\w+\s+)?(?:limits|reason|bounds)\b|\bwithin\s+(?:a|an|one|two|three|\d+)\s"
    # "... as long as the legal situation is open" is a ban for now.
    rf"|\b(?:as|so)\s+long\s+as\b(?!{_OPEN_QUESTION})|\bprovided\s+(?:that\b|the\b|it\b|you\b|they\b|your\b|there\b|we\b|all\b)"
    r"|\bonly\s+(?:in|on|for|from|by|at|during|when|if|after|with|under|as|sometimes|to|until|while|within)\b"
    rf"|{_AI}(?:(?!\b(?:or|and)\b)[^.;,]){{0,40}}?\s(?:(?:touch|contain|exceed|affect|modify|chang|involv|introduc|remov|target|span|break"
    r"|fix|implement|lack|miss|requir|ignor|violat|duplicat|replac|rewrit|reformat|refactor)ing|copied|taken\s+from"
    r"|derived\s+from|based\s+on|(?:meant|intended)\s+(?:for|to)|aimed\s+at|not\s+(?:covered|backed|accompanied"
    r"|supported|linked)\b|covered\s+by|accompanied\s+by|(?<!no )(?<!any )longer|larger|bigger"
    r"|shorter|smaller)\b"
    r"|\b(?:stale|abandoned|inactive|outdated|duplicate|unfinished|incomplete|broken|failing|trivial|unrelated"
    rf"|off-topic|conflicting|repeated)\s+(?:\w+\s+)?{_AI}",
    re.IGNORECASE,
)
# What an "AI-generated ..." rule covers: "code" and "pull requests" are all of the work.
_THING_ENDS = (
    r"(?:is|are|was|were|be|been|being|will|would|may|might|must|can|cannot|could|should|shall|do|does|did"
    r"|has|have|had|that|which|who|in|on|for|from|to|by|with|without|and|or|at|of|unless|until|if|when"
    r"|while|as|not|because|since|into|under|no|never|gets?|go|goes|needs?|here|anywhere|now|please|than|but"
    r"|so|through|via|before|after|during|where|it|them|you|we|they|just|only|also|still|alike|generally"
    r"|currently|waste\w*|makes?|takes?|tends?|comes?|carr(?:y|ies)|defeats?)"
)
_MADE_THING = re.compile(
    rf"{_AI}[- ](?:generated|written|assisted|authored|produced|created"
    rf"|made)\s+(?P<thing>(?!{_THING_ENDS}\b)"
    rf"[a-z][\w'’/-]*(?:\s+(?!{_THING_ENDS}\b)[a-z][\w'’/-]*){{0,3}})",
    re.IGNORECASE,
)
_ANY_WORK = (
    r"(?:code|contributions?|content|PRs?|MRs?|requests?|works?|materials?|patch(?:es)?|commits?|submissions?"
    r"|changes?|outputs?|development|logic|files?|edits?|modifications?|solutions?|things?|stuff|items?|ones?"
    r"|slop|parts?|artifacts?|products?|implementations?|programs?|software|additions?|fix(?:es)?|anything"
    r"|everything)"
)
# Text, pictures and the like are told apart elsewhere.
_KNOWN_THING = re.compile(
    rf"(?:{_ANY_WORK}|texts?|prose|comments?|descriptions?|messages?|issues?|reports?|discussions?|answers?"
    r"|responses?|repl(?:y|ies)|summar(?:y|ies)|media|images?|art(?:work)?|tools?|tooling|polic(?:y|ies)|rules?"
    r"|guidelines?|label|projects?|reviews?|feedback|questions?|explanations?)",
    re.IGNORECASE,
)
_PLAIN_WORD = re.compile(
    r"(?:code|source|pull|merge|software|program|new|such|repository|project|whole|entire|full|complete|other"
    r"|own|any|all|your|our|the|this|open-source|actual|original|external|outside|upstream|community|PR|MR"
    r"|text|and/or"
    r"|\w+/\w+)",
    re.IGNORECASE,
)
_AND_WORK = re.compile(rf"\s*(?:,|/|&|\band\b|\bor\b)[^.;]{{0,60}}?\b{_ANY_WORK}\b", re.IGNORECASE)


def _some_of_the_work(stated: str) -> bool:
    """True for "AI-generated refactorings" or "AI-generated formatting changes"."""
    made = _MADE_THING.search(stated)
    if made is None:
        return False
    words = made["thing"].split()
    known = [index for index, word in enumerate(words) if _KNOWN_THING.fullmatch(word)]
    if not known:
        return not _AND_WORK.match(stated, made.end())
    return not all(
        _PLAIN_WORD.fullmatch(word) or _KNOWN_THING.fullmatch(word) for word in words[: known[-1]]
    )


# What may be added to a rule without limiting it: "in this project", "under any circumstances",
# "for legal reasons", "from anyone", "at the moment", "with immediate effect".
_WHOLE = re.compile(
    # "this project", "our Rust library", "any of our repositories"
    r"(?:(?:all|any|any\s+part|any\s+of|either|both|every\s+part|most|the\s+rest)\s+(?:of\s+)?)?"
    r"(?:this|our|these|my)\s+(?:[\w'’-]+\s+){0,3}?(?:projects?|repos?|repositor(?:y|ies)|code\s?base|codebase"
    r"|communit(?:y|ies)|organi[sz]ations?|librar(?:y|ies)|packages?|crate|tool|software|program|apps?"
    r"|applications?|framework|game|engine|compiler|kernel|team|tree|work|code|end|side|opinion|view|part"
    r"|changes?|contributions?|patch(?:es)?|PRs?|pull\s+requests?|submissions?|commits?|issues?)\b"
    # "the project", "any contribution", "pull requests", "all kinds of work"
    r"|(?:(?:the|any|all|your|every|each|its|an?|new|other|official|whole|entire|open[- ]source"
    r"|upstream|main"
    r"|kinds?|types?|sorts?|forms?|of|kind|part|place|code|source|public|external|future|individual)\s+){0,5}"
    r"(?:projects?|repos?|repositor(?:y|ies)|code\s?base|codebase|communit(?:y|ies)|organi[sz]ations?|code"
    r"|contributions?|contributing|pull\s+requests?|PRs?|MRs?|merge\s+requests?|patch(?:es)?|submissions?"
    r"|commits?|issues?|work|development|developing|coding|programming|way|form|shape"
    r"|whatever|everything|anything|now|outside|outsiders|contributors?|anyone|anybody|everyone|everybody|people"
    r"|humans?|persons?|users?|developers?|us|me|you|them|moment|time|point|present|principle|general|practice"
    r"|future|stage|large|law|default|hand|choice|design|writing|merging|inclusion|tree|maintainers?|place"
    r"|size|language|reason|all|good|review|use|it|changes?|any\s+of\s+(?:it|them|this))\b(?!\s+(?!(?:in|to|of|for"
    r"|from|by|on|and|or|at|whatsoever|as|with|that|which|who|because|since|due|here|is|are|will|we|until|even"
    r"|must|may|might|should|shall|can|cannot|could|would|do|does|has|have|was|were|be|written|generated|made"
    r"|created|produced|using|containing|you|it|they|I|please|never|not|no"
    r"|either|anymore|any\s+more|without|unless|if|when|regardless|now|today|yet|so|sent|made|of)\b)\w)"
    # "for legal reasons", "on principle", "in light of the copyright question"
    r"|[^.;,]{0,60}?\b(?:reasons?|grounds?|concerns?|sake|fear|light\s+of|view\s+of|favou?r|basis\s+of"
    r"|behalf|principle)\b"
    r"|(?:any|all|whatever|legal|copyright|licen[cs]ing|practical|such|the|our|these|those|that)\s+purposes?\b"
    r"|(?:any|no|all|these|those|the|current|present|normal)\s+circumstances\b"
    r"|(?:any|either|each|every|that|this|our)\s+case\b(?!-)|all\s+(?:likelihood|probability)\b"
    rf"|(?:most|all|almost\s+all|nearly\s+all)\s+{_CASES}\b"
    # "in line with our values", "in accordance with the policy", "in order to", "at this time"
    r"|(?:line|accord(?:ance)?|keeping|compliance|agreement)\s+with\b|order\s+to\s+\w+|an?\s+(?:effort|attempt)"
    r"|return|exchange|place|question|addition|practice|reality"
    r"|(?:this|that|any|the\s+(?:present|current|same))\s+(?:time|point|stage|moment)\b"
    r"|(?:the\s+)?(?:main|master|trunk|upstream|default)\b(?:\s+branch\b)?"
    # A name: "in NetBSD", "in kornia development"
    r"|(?:the\s+)?(?!(?:Windows|macOS|Mac|OSX|Linux|Android|iOS|Rust|Python|Java\w*|TypeScript|Go|Kotlin|Swift"
    r"|Ruby|PHP|Perl|C|CI|GPUs?|CPUs?|Mondays?|Tuesdays?|Wednesdays?|Thursdays?|Fridays?|Saturdays?|Sundays?"
    r"|Docker|Kubernetes|CUDA|WebAssembly|Markdown)\b)(?-i:[A-Z])[\w.+-]*\b"
    r"|(?:the\s+)?[\w.-]+\s+(?:development|project|repo\w*|code\s?base|contributions?)\b"
    # "It is not up to us to ...", "not accepted to keep the code clean"
    r"|(?:keep|protect|avoid|prevent|make|ensure|save|stay|respect|be|reduce|limit|date|the\s+\w+est\b)"
    # "in whole or in part", "closed on sight", "straight to the bin"
    r"|(?:its\s+|their\s+)?(?:whole|part|full|total|entirety|bulk|sight|arrival|once|random|least|first|last|turn"
    r"|fact|short|particular|now\s+on|then\s+on)\b|(?:the\s+)?(?:bin|trash|dustbin|spot|start|outset|beginning|end)\b"
    # "while you work on a change", "while contributing"
    r"|(?:you(?:['’]re|\s+are)?\s+)?(?:work|writ|cod|develop|contribut|prepar|mak|creat|submit|program)\w*\b"
    # "in the making of this change"
    r"|(?:the\s+|any\s+)?(?:making|preparation|creation|writing|production|development|course|process|stage|step)"
    r"\s+(?:of|in)\b",
    re.IGNORECASE,
)


# "to create pull requests", "for writing code", "to help you"
_ANY_PURPOSE = re.compile(
    r"(?:(?:help|assist|support|aid|use|using|be\s+used|work|contribut\w+|writ\w+|cod(?:e|ing)|develop\w*"
    r"|program\w*|creat\w+|generat\w+|produc\w+|submit\w*|author\w*|open\w*|send\w*|prepar\w+|implement\w*|mak\w+"
    r"|build\w*|do|doing|get|getting|improv\w+|participat\w+)\b)"
    r"(?!\s+(?:(?:the|your|any|an?|all|our|new)\s+)?(?:\w+\s+)?(?:tests?|docs|documentation|docstrings?|examples?"
    r"|tutorials?|translations?|boilerplate|scripts?|prototypes?|benchmarks?|diagrams?|images?)\b)",
    re.IGNORECASE,
)


# The words that add a phrase to a rule.
_ADDING_WORD = re.compile(
    r"(?<![\w'’-])(?P<link>in|inside|within|on|onto|for|from|by|at|during|while|to|into|with|under"
    r"|(?<!such )as|via|through"
    r"|against|between|beyond|above|below|upon|pending|(?<!the )following|given|per|alongside"
    r"|along\s+with"
    r"|together\s+with|among(?:st)?|before|prior\s+to|after|till|across|subject\s+to|excluding|barring)"
    r"(?![\w-])\s*",
    re.IGNORECASE,
)
_RULES = (
    r"(?:polic(?:y|ies)|rules?|guidelines?|guidance|principles?|values|spirit|terms|code\s+of\s+conduct"
    r"|licen[cs]es?|licensing|law|DCO|CLA|governance|charter|bylaws|agreements?|standards?|wishes|will)"
)
_OWNED = (
    r"(?:(?:our|the|this|these|its|their|your|my|project|current|existing|same|usual|normal"
    r"|new)\s+){1,3}"
)
_TALKS = (
    r"(?:discussions?|consideration|thought|debates?|deliberation|reflection|incidents?|experiences?|votes?"
    r"|polls?|decisions?|time|years|months|weeks|problems|abuse|spam|wave|flood|all)"
)
# What each of these words may add and leave a rule a general one. The others go by _WHOLE.
_HARMLESS = {
    "with": re.compile(
        r"or\s+without\b|(?:immediate|retroactive|full|instant)\s+effect\b|effect\b"
        r"|(?:no|zero)\s+(?:[\w-]+\s+){0,3}?(?:exceptions?|requirements?|restrictions?|conditions?|limit\w*"
        r"|strings|questions?|reservations?|problems?|issues?|objections?|hesitation|penalty|stigma|obligations?"
        r"|rules?|appeal|warning|notice|discussion|explanation|comments?|review|reply|response|disclosure)\b"
        r"|(?:(?:great|much|real|deep|some|open|many|sincere|all|due)\s+)?(?:pleasure|joy|regret|thanks"
        r"|gratitude|appreciation|enthusiasm|arms|sadness|love|hearts?|respect)\b"
        r"|(?:any|whatever|whichever|us|it|them|you|me)\b|the\s+same\b|(?:that|this)\s+in\s+mind\b"
        r"|(?:respect|regards?)\s+to\b|the\s+(?:aim|goal|intent(?:ion)?|hope)\b"
        rf"|(?:(?:the\s+)?(?:help|use|aid|assistance|support)\s+of\s+)?(?:[\w-]+\s+){{0,2}}?{_AI}"
        r"|(?:this|our|the|your|my|their|its)\s+(?:[\w-]+\s+){0,2}?(?:projects?|repos?|repositor(?:y|ies)"
        r"|code\s?base|code|editors?|IDEs?|tools?|setup|workflow|work|contributions?|pull\s+requests?|PRs?"
        rf"|patch(?:es)?|development|mission|goals?|philosophy|views?|position|{_RULES})\b"
        # "closed with a link to this page"
        r"|(?:an?|the|this)\s+(?:[\w-]+\s+)?(?:comment|link|note|reference|message|pointer|reply|explanation"
        r"|template|warning|ban)\b",
        re.IGNORECASE,
    ),
    "under": re.compile(
        r"(?:any|no)\s+(?:\w+\s+)?(?:circumstances?|conditions?|pretext|guise)\b"
        rf"|{_OWNED}(?:[\w-]+\s+){{0,2}}?(?:{_RULES}|organi[sz]ations?|projects?|umbrella|name|repo\w*)\b"
        r"|(?:\w+\s+)?law\b"
        r"|(?:review|discussion|consideration|development|way)\b",
        re.IGNORECASE,
    ),
    "as": re.compile(
        # "as long as the legal situation is open" is for now and not for some of the work
        rf"long\s+as\b(?={_OPEN_QUESTION})|(?:of|from)\s+(?:now|today|this|the|\w+\s+\d+|\d+|(?-i:[A-Z])\w+)\b"
        r"|(?:an?\s+)?(?:matter|question|point)\s+of\b|(?:an?\s+)?(?:general\s+|strict\s+)?(?:rule|policy"
        r"|principle)\b|(?:well|such|usual|always|before|ever|per|far\s+as|much|many|normal)\b"
        r"|(?:it|they|we|you|I|this|that|these|there|any|every|anyone|everyone|everything|anything)\b"
        r"|(?:an?\s+|the\s+|your\s+)?(?:(?:normal|regular|valid|legitimate|useful|helpful|another|additional|coding"
        r"|development|programming|productivity|productive|powerful|writing|everyday|standard|ordinary|good"
        r"|great|AI)\s+){0,3}(?:tools?|aids?|help(?:ers?)?|assistants?|assistance|enhancers?|support|ways?"
        r"|means|options?|companions?|pair\s+programmers?)\b|(?:an?\s+|the\s+|your\s+)?(?:[\w-]+\s+)?part\s+of\b"
        r"|(?:an?\s+)?(?:contributions?|submissions?|patch(?:es)?|PRs?|pull\s+requests?|commits?|input|work"
        r"|code|content|changes?|result|consequence)\b"
        r"|(?:an?\s+|the\s+|our\s+)?(?:[\w-]+\s+){0,3}?(?:teams?|projects?|communit(?:y|ies)|maintainers?"
        r"|volunteers?|organi[sz]ations?|groups?|contributors?|authors?|submitters?|copyright\w*|licen[cs]\w*)\b",
        re.IGNORECASE,
    ),
    "through": re.compile(
        r"(?:(?:an?|the|your|our|this|any|normal|usual|regular|standard)\s+){0,3}(?:pull\s+requests?|PRs?"
        rf"|GitHub|issues?|process|channels?|repo\w*|project)\b|{_AI}",
        re.IGNORECASE,
    ),
    "against": re.compile(
        rf"{_OWNED}(?:[\w-]+\s+){{0,2}}?{_RULES}\b|(?:it|them|that|this|us)\b", re.IGNORECASE
    ),
    "following": re.compile(
        rf"(?:an?|the|our|long|recent|this|these|much|several)\s+(?:[\w-]+\s+){{0,3}}?(?:{_TALKS}|{_RULES})\b",
        re.IGNORECASE,
    ),
    "given": re.compile(
        r"(?:that|the|our|its|how|current|recent|these|this|all|what|where|such)\b", re.IGNORECASE
    ),
    "per": re.compile(r"(?:our|the|this|these|project|its)\b", re.IGNORECASE),
    "alongside": re.compile(
        r"(?:other|any|all|your|our|the\s+(?:usual|rest|other)|hand|human|each\s+other|them|it)\b",
        re.IGNORECASE,
    ),
    "before": re.compile(r"(?:long|now|anything)\b", re.IGNORECASE),
    "after": re.compile(
        r"(?:an?\s+)?(?:(?:the|some|much|many|several|our|long|careful|lengthy|thorough|extensive|recent|internal"
        rf"|heated|this|that|these|those|all|repeated)\s+){{1,4}}(?:[\w-]+\s+){{0,2}}?{_TALKS}\b|all\b"
        r"|(?:considering|discussing|seeing|reading|talking)\b",
        re.IGNORECASE,
    ),
    "across": re.compile(r"(?:all|our|the|every|any|this|both)\b", re.IGNORECASE),
    "by": re.compile(
        r"(?!(?:e-?mail|exception|invitation|request|appointment)\b)\S", re.IGNORECASE
    ),
}
_HARMLESS |= {
    "via": _HARMLESS["through"],
    "along with": _HARMLESS["alongside"],
    "together with": _HARMLESS["alongside"],
    "among": _HARMLESS["alongside"],
    "amongst": _HARMLESS["alongside"],
    "prior to": _HARMLESS["before"],
}
# Nothing is harmless after these.
_ALWAYS_A_LIMIT = frozenset(
    (
        "between",
        "beyond",
        "above",
        "below",
        "upon",
        "pending",
        "till",
        "subject to",
        "excluding",
        "barring",
    )
)
# Where the description of the AI work ends and the verb begins.
_VERB = re.compile(
    r"(?<!\bas )\b(?:is|are|was|were|be|been|will|would|may|might|can|could|must|should|shall|do"
    r"|does|did|has|have|had|gets?"
    r"|leads?|results?|ends?|go|goes|lands?|cannot|means?|makes?|takes?|belongs?)\b|n't\b",
    re.IGNORECASE,
)
# "ChatGPT, Copilot or Claude for tests" goes on after the comma. "Not accepted, please write
# your own" does not, and after "in this project or" comes more of the same.
_STATEMENT_ENDS = re.compile(
    r"[,:;\u2013\u2014](?!\s*(?:(?:and|or|nor)\s+)?"
    rf"(?:(?:(?:any|other|similar|some|an?|the)\s+){{0,2}}{_AI}|{_ADDS}\b))"
    r"|,?\s+(?:and|or|nor|so|because|since|which)\b"
    rf"(?!\s+(?:(?:any|other|similar|some|an?|the)\s+){{0,2}}{_AI})",
    re.IGNORECASE,
)


# Not "..., mainly for legal reasons".
_NOT_A_REASON = (
    r"(?!\s+(?:because|due|since|as|so|for|to|out\s+of|on|over|by|with|thanks"
    r"|in\s+(?:order|line|view|light))\b)"
)
# "Closed now and then", "is sometimes not accepted".
_HEDGE = re.compile(rf"\b{_SOME_OF_THE_TIME}\b{_NOT_A_REASON}", re.IGNORECASE)
# What stays when "usually", "most of the time" and the like are taken out of a ban.
_A_RULE_ALL_THE_SAME = re.compile(rf",\s*{_AS_A_RULE}\s*,|\b{_AS_A_RULE}\b", re.IGNORECASE)
# "Usually allowed", "probably fine". "Generally allowed" is a permission.
_HEDGES_A_PERMIT = rf"(?!(?:generally|in\s+general|as\s+a)\b)(?:{_AS_A_RULE}|{_SOME_OF_THE_TIME})\b"
_HEDGED_PERMIT = re.compile(rf"\b{_HEDGES_A_PERMIT}{_NOT_A_REASON}", re.IGNORECASE)


_AI_NEXT = re.compile(
    rf"(?:(?:an?|the|any|all|your|such|these|those|some|other|output|suggestions?|of|from)\s+){{0,4}}{_AI}",
    re.IGNORECASE,
)
# "We close AI patches before anyone reads them" says how they are closed.
_ANY_LOOK = re.compile(
    r"(?:any\w*|we|I|they|it|being|even|someone|somebody|humans?|an?\s+(?:human|person|maintainer|reviewer)"
    r"|(?:the\s+|our\s+)?(?:maintainers?|reviewers?|reviews?|triage|CI|team|discussion)|reading|looking|reviewing"
    r"|triaging)\b",
    re.IGNORECASE,
)


def _adds_a_limit(
    text: str,
    turned_away: bool = False,
    position: int = 0,
    ends: int | None = None,
    front: bool = False,
) -> bool:
    """True when a phrase in ``text`` names a time, a place, people or a condition.

    A phrase counts as harmless only when it is known to be: "in this project", "for legal
    reasons", "with immediate effect". Any other one limits the rule. In ``front`` of a rule
    stands its background as well: "with the rise of AI tools".
    """
    ends = len(text) if ends is None else ends
    while (link := _ADDING_WORD.search(text, position)) and link.start() < ends:
        word = " ".join(link["link"].lower().split())
        position = link.end()
        if not text[position:].strip(" ,.;:!?") or text[position] in ",.;:!?)":
            continue
        if turned_away and word in ("before", "prior to") and _ANY_LOOK.match(text, position):
            continue
        named = _AI_NEXT.match(text, position)
        if named is not None:
            # "Anything from an LLM", "written by an AI tool"
            position = named.end()
            continue
        known = _BACKGROUND.get(word) if front else None
        if known is not None and known.match(text, position):
            # The rest of the phrase tells more of the background.
            comma = text.find(",", position, ends)
            if comma < 0:
                return False
            position = comma
            continue
        if word in _ALWAYS_A_LIMIT:
            return True
        if word in ("for", "from") and _FROM_A_GROUP.match(text, position):
            # "Accepted from maintainers", not "not accepted by the maintainers"
            return True
        harmless = _HARMLESS.get(word, _WHOLE).match(text, position)
        if harmless is None and word in ("for", "to"):
            harmless = _ANY_PURPOSE.match(text, position)
        if harmless is None:
            return True
        position = max(position, harmless.end())
    return False


# "In tests, AI code is not accepted", "With approval AI tools may be used". "Even for small
# fixes, ..." adds weight, and conditions with "if" are read elsewhere.
_IN_FRONT = re.compile(
    r"^\W*(?:(?:please|note|also|and|but|so|however|then|that|finally|again|yes|no)\W+){0,3}"
    r"(?!(?:even|also|if|unless|when(?:ever)?|where|once|until|not\s+only)\b)"
    rf"(?={_ADDS}\b)",
    re.IGNORECASE,
)
_NARROWED = re.compile(r"(?:only|just|at\s+least)\b", re.IGNORECASE)
# "Code in tests must not be AI-generated", "We do not take patches from students that ..."
_WORK_WITH_PHRASE = re.compile(
    rf"\b{_SENT_WORK}\s+(?=(?:in|inside|within|on|for|from|at|during|to|into|with|under|via|through|against"
    r"|between|beyond|above|below|before|after)\b)",
    re.IGNORECASE,
)
_ANOTHER_STATEMENT = re.compile(r"[,;:]\s|\s(?:and|so|because|since)\s", re.IGNORECASE)
_SUBJECT_ENDS = re.compile(rf"{_VERB.pattern}|\b(?:that|which|who)\b", re.IGNORECASE)
# What else may stand in front: "With the rise of AI tools", "As the licence is unclear",
# "While we like new tools", "To keep the code clean", "Before you open a pull request".
_BACKGROUND = {
    "with": re.compile(
        r"(?![^,;]{0,60}\b(?:approval|permission|consent|agreement|blessing|sign-?off|go-ahead|caution|care"
        r"|caveats?|conditions?|scope|moderation|discretion)\b)"
        r"(?:so\s+(?:many|much|few|little)\b|[^.;,]{0,60}?\b(?:rise|increase|growth|advent|popularity|spread"
        r"|arrival|emergence|flood|wave|numbers?|amounts?|volumes?|surge|influx|explosion|progress|availability"
        r"|ubiquity|time|teams?|resources|capacity|maintainers|reviewers|backlog|workload|load|burden|pace|hype"
        r"|ease|becoming|being|getting|growing|improving|spreading|producing|flooding|rising|increasing)\b)",
        re.IGNORECASE,
    ),
    "as": re.compile(
        r"(?!long\b|soon\b)(?:such|with|an?\s+(?:courtesy|reminder|result|consequence|side\s+note|note|rule"
        r"|group|human|reader|friend)\b|[^.;,]{1,60}?\b(?:is|are|was|were|has|have|had|can|cannot|do|does|may|might"
        r"|will|would|become|becomes|improve|improves|evolve|evolves|gets?|grows?|makes?|takes?|costs?|needs?"
        r"|raises?|produces?|creates?|contains?|spreads?)\b)",
        re.IGNORECASE,
    ),
    "in": re.compile(
        r"(?:recent|past)\s+(?:days|weeks|months|years|times)\b|the\s+(?:past|last)\s+(?:few\s+|couple\s+of\s+"
        r"|several\s+)?(?:weeks|months|years?)\s*(?=,|$)|(?:my|our)\s+experience\b|response\s+to\b"
        r"|the\s+(?:interests?|spirit|age|era|world|name|case)\s+of\b|other\s+words\b|contrast\b|doubt\b",
        re.IGNORECASE,
    ),
    "to": re.compile(
        r"(?:comply|preserve|maintain|ease|honou?r|spare|uphold|guarantee|encourage|foster|discourage|deter|stop"
        r"|fight|cope|deal|handle|minimi[sz]e|cut|lower|clarify|repeat|summari[sz]e|answer|begin|start|support"
        r"|put|say|sum|our|my|your)\b",
        re.IGNORECASE,
    ),
    "for": re.compile(
        r"(?:example|instance|clarity|simplicity|fairness|consistency|transparency|quality|the\s+record"
        r"|the\s+avoidance\s+of|your\s+information|(?:all\s+(?:of\s+)?)?(?:this|these|that)\b"
        r"|(?:many|several|some|the\s+(?:last|past))\s+(?:\w+\s+)?(?:years|months|weeks|time))\b",
        re.IGNORECASE,
    ),
    "on": re.compile(
        r"(?:the\s+other\s+hand|top\s+of|balance|reflection|the\s+whole|our\s+side|that\s+(?:note|point))\b",
        re.IGNORECASE,
    ),
    "at": re.compile(r"(?:the\s+same\s+time|its\s+core|heart)\b", re.IGNORECASE),
    "after": re.compile(
        r"(?:receiving|reviewing|getting|having|an?\s+(?:number|flood|series|string|lot|wave)\s+of|several|many)\b",
        re.IGNORECASE,
    ),
    "before": re.compile(
        r"(?:you\s+(?:\w+ly\s+)?\w+|(?:open|submit|send|contribut|start|writ|creat|post|mak|begin|us|ask|read|click|press|hit"
        r"|fil|push|request)\w*)\b",
        re.IGNORECASE,
    ),
    "while": re.compile(
        rf"(?:we|I|it|they|these|this|some|many|most|there|others?|not|tools?|generative|{_AI}"
        r"|the\s+(?:tools?|technolog\w+|use|idea|quality|maintainers|project|team|world|output|results?))(?!\w)"
        rf"|{_OPEN_QUESTION}",
        re.IGNORECASE,
    ),
    "above": re.compile(r"all\b", re.IGNORECASE),
    "beyond": re.compile(r"(?:that|this)\b", re.IGNORECASE),
}


def _limit_in_front(
    clause: str, begin: int, term: int, permits: bool = False
) -> tuple[bool, str | None]:
    """Whether the text in front of a rule limits it, and what the rule then asks for.

    The rule starts at ``begin`` and names AI at ``term``. "With disclosure" asks for
    disclosure, "after a human review" for a review.
    """
    first = min(begin, term)
    if not permits:
        before = _A_RULE_ALL_THE_SAME.sub(lambda m: " " * len(m[0]), clause[:first])
        clause = before + clause[first:]
    front = _IN_FRONT.match(clause, 0, first)
    if front is not None:
        comma = clause.rfind(", ", front.end(), first)
        ends = comma if comma > 0 else first
        phrase = clause[front.end() : ends]
        about = _about(phrase) if _PERMIT_WITH.match(phrase) else None
        if about is not None:
            return True, about
        hedge = _HEDGED_PERMIT if permits else _HEDGE
        if _NARROWED.match(phrase) or hedge.search(phrase):
            return True, None
        if _adds_a_limit(clause, position=front.end(), ends=ends, front=True):
            return True, None
    starts = 0
    for other in _ANOTHER_STATEMENT.finditer(clause, 0, first):
        starts = other.end()
    for work in _WORK_WITH_PHRASE.finditer(clause, starts, term):
        stop = _SUBJECT_ENDS.search(clause, work.end(), term)
        if _adds_a_limit(clause, position=work.end(), ends=stop.start() if stop else term):
            return True, None
    return False, None


# "AI-generated code, copied from other projects, is not accepted" is about some of the code.
# "AI-generated code, which wastes our time, is not accepted" is about all of it.
_INSERTED = re.compile(
    r"[^.;:,()]{0,60},\s+(?P<phrase>[^.;:]{2,100}?),\s+(?=(?:is|are|was|were|will|would|may|might|must|can"
    r"|cannot|could|should|shall|do|does|has|have|gets?)\b)",
    re.IGNORECASE,
)
_ASIDE = re.compile(
    r"(?:which|who|including|included|include|such\s+as|like|e\.?g|i\.?e|and|or|nor|but|whether|regardless|whatever"
    r"|whichever|however|therefore|thus|hence|then|too|also|even|be\s+it|that\s+is|namely|meaning|aka|especially"
    r"|particularly|at\s+all|of\s+(?:any|every|whatever|all|course)|although|though|while|whilst|despite|albeit"
    r"|due\s+to|because|since|owing\s+to|thanks\s+to|nowadays|these\s+days|throughout\s+(?:the|this|our)\s+(?:project"
    r"|repo\w*|code\s?base)|instead|rather|again|here|today|now|if|when\w*|unless|once|where|\w+ly|please|not\s+only|both|either"
    rf"|all|any|{_AI}|{_KNOWN_THING.pattern}|docs|documentation|tests|videos?|audio|music|{_ADDING_WORD.pattern})"
    r"(?!\w)",
    re.IGNORECASE,
)


# "AI-generated code is not accepted, sometimes.", "allowed (normally)"
_HEDGE_LAST = re.compile(rf"[,(]\s*(?:\w+\s+)?{_SOME_OF_THE_TIME}\W*$", re.IGNORECASE)
_HEDGED_PERMIT_LAST = re.compile(rf"[,(]\s*(?:\w+\s+)?{_HEDGES_A_PERMIT}\W*$", re.IGNORECASE)
_HEDGED_PERMIT_FIRST = re.compile(rf"^\W*{_HEDGES_A_PERMIT}{_NOT_A_REASON}", re.IGNORECASE)


def _has_limit(clause: str, term_end: int, rule_end: int, permits: bool = False) -> bool:
    """True when a ban or permission covers only some times, places, people or work.

    "Usually" and "probably" leave a ban as it is, but not a permission (``permits``).
    """
    plain = _PARENTHETICAL.sub(lambda m: " " * len(m[0]), clause)
    if not permits:
        plain = _A_RULE_ALL_THE_SAME.sub(lambda m: " " * len(m[0]), plain)
    start = max(term_end, rule_end)
    after = _NEW_STATEMENT.search(plain, start)
    stated = plain[: after.start()] if after else plain
    stated = _NOT_EVEN.split(stated, maxsplit=1)[0]
    if _LIMITS.search(stated) or _FOR_SOME.search(stated) or _some_of_the_work(stated):
        return True
    if (_HEDGED_PERMIT_LAST if permits else _HEDGE_LAST).search(clause, start):
        return True
    if permits and _HEDGED_PERMIT_FIRST.match(clause):
        return True
    inserted = _INSERTED.match(stated, term_end)
    if inserted is not None and not _ASIDE.match(inserted["phrase"]):
        return True
    # Between the AI term and the rule's verb, as in "AI for research is fine".
    verb = _VERB.search(stated, term_end, start)
    subject_ends = verb.start() if verb else start
    other = _STATEMENT_ENDS.search(stated, term_end, subject_ends)
    turned_away = _TURNED_AWAY.search(stated) is not None
    if _adds_a_limit(stated[term_end : other.start() if other else subject_ends], turned_away):
        return True
    end = _STATEMENT_ENDS.search(stated, start)
    rule_ends = end.start() if end else len(stated)
    hedge = (_HEDGED_PERMIT if permits else _HEDGE).search(stated, term_end)
    # "closed now and then" goes on after the "and"
    if hedge is not None and hedge.start() < rule_ends:
        return True
    return _adds_a_limit(stated[start:rule_ends], turned_away)


# "Allowed for maintainers only", "fine in moderation", "accepted case by case", "with the
# approval of a maintainer".
_PERMIT_LIMITS = re.compile(
    r"\bonly\b|\bsolely\b|\bsparing\w*|\bin\s+(?:moderation|principle|theory)\b|\bwithin\s+(?:\w+\s+)?(?:limits|reason|bounds)\b"
    r"|\b(?:some|certain|limited)\s+(?:\w+\s+)?(?:extent|degree|cases|circumstances|situations|uses?|kinds?|types?)\b"
    r"|\bcase[- ]by[- ]case\b|\b(?:sometimes|occasionally|partly|partially|rarely|seldom)\b"
    r"|\bdepend\w*\s+on\b"
    r"|\bwith\s+(?:[\w'’-]+\s+){0,3}?(?:approval|permission|consent|agreement|blessing|sign-?off)\b"
    r"|\bafter\s+(?!(?:an?\s+|the\s+)?(?:all|that|this|careful|long|much|some|many|several)\b)\w",
    re.IGNORECASE,
)


# "I have read the AI policy" confirms a document. It does not say whether AI was used.
_CONFIRMS_A_DOCUMENT = re.compile(
    r"\b(?:read|reviewed|seen|agree\w*|accept\w*|follow\w*|understand|understood"
    r"|compl(?:y|ies|ied)|adher\w+|abid\w+|acknowledg\w+|aware\s+of|familiar\s+with)\b"
    r"[^.;!?]{0,80}?"
    r"\b(?:polic(?:y|ies)|guidelines?|guidance|rules|terms|code\s+of\s+conduct|covenant)\b",
    re.IGNORECASE,
)


_BOX_RULES = ("disclose-checkbox", "review-checkbox")
# "No AI-written commit messages, please" is a rule written as a tick box.
# "No AI was used" is an answer, not a rule.
_BOX_IS_RULE = re.compile(
    r"^\W*(?:please\s+)?(?:no\b(?!\s+(?:\w+\s+){0,3}?(?:was|were|has|have|had|is|are|used)\b)"
    r"|do\s+not|don't|never|avoid|refrain)\b",
    re.IGNORECASE,
)
# "If I used an LLM, I have checked its output": the condition does not state use.
_BOX_CONDITION = re.compile(r"^\W*(?:if|when|where|in case)\b[^,;]{0,160},", re.IGNORECASE)


# "We used to ban AI tools, but they are allowed now": after a short clause about AI,
# "they" and "it" are AI use.
_THEY = re.compile(
    r"^(?P<front>\W*(?:(?:now(?:adays)?|today|currently|since\s+(?:\w+\s+)?\w+|as\s+of\s+(?:\w+\s+)?"
    r"\w+|from\s+now\s+on|these\s+days|here|so|and|but)\s*,?\s+){0,3})(?:they|these|those|it|this"
    r"|that)(?P<be>\s+(?:is|are)|['’](?:s|re))(?=\s+(?:(?:now|not|no\s+longer|never|also|all|both"
    r"|still|\w+ly)\s+){0,3}(?:allowed|permitted|welcome|fine|ok(?:ay)?|accepted|acceptable|banned"
    r"|forbidden|prohibited|disallowed)\s*(?:(?:now|again|here|today|any\s?more|these\s+days|with\s+us"
    r"|in\s+this\s+(?:project|repo\w*))\s*)?(?:$|[.!;,]|(?:as\s+long\s+as|if|provided|unless)\b))",
    re.IGNORECASE,
)
_USE_THEM = re.compile(
    r"\b(?P<verb>use|using|accept|allow|permit|take|merge"
    rf"|(?:want|send\s+back|keep|(?:reject|close|refuse|decline|turn\s+(?:away|down)|{_RESTRICT})s?)"
    r"(?=\s+\w+(?!\s+(?:if|when|open|as)\b)))\s+(?P<what>them|it|those)\b",
    re.IGNORECASE,
)
# "This project does not discourage AI tools; it forbids them."
_IT_RULES = re.compile(
    r"^(?P<front>\W*(?:(?:instead|rather|in\s+fact|and|so|but)\s*,?\s+)?)(?:it|they)"
    rf"(?=\s+(?:\w+ly\s+|also\s+|just\s+)?(?:reject|refuse|{_RESTRICT})s?\s+(?:them|it|those)\b)",
    re.IGNORECASE,
)
_PROJECT_SPEAKS = re.compile(_SPEAKS_FOR_IT, re.IGNORECASE)
_FINITE = (
    r"(?:(?:is|are|was|were|will|would|may|might|can|could|must|should|shall|do|does|has|have|cannot"
    r"|needs?|requires?)\b|\w+n['’]t\b)"
)
# "If your patch is too big, we reject it", "spam is another matter, and we block it": the
# pronoun stands for something in its own clause, and not for the AI use named before it.
_NEARER = re.compile(
    rf"\b(?:{_SENT_WORK}|issues?|bugs?|reports?|requests?|tests?|features?|files?|comments?|questions?|ideas?|spam)\b"
    r"|(?:^|[,;:]|\b(?:if|when(?:ever)?|once|unless|or|and|but|because|since|as)\b)\W*"
    r"(?!(?:(?:the|this|our)\s+)?(?:project|team|maintainers?|polic(?:y|ies)|rules?|community|committee)\b)"
    r"(?:(?!(?:we|I|you|they|it|this|that|these|those|there|maintainers?|contributors?|people|nobody|everyone|not)\b)"
    rf"[\w'’-]+\s+){{1,6}}?{_FINITE}",
    re.IGNORECASE,
)
_THEY_CANNOT = re.compile(
    r"^(?P<front>\W*(?:(?:so|and|but|therefore|thus)\s*,?\s+)?)(?:they|these|those|it|this|that)"
    r"(?=\s+(?:therefore\s+|thus\s+|also\s+)?(?:cannot|can['’]t|must\s+not|may\s+not|will\s+not|won['’]t|do\s+not|does\s+not|don['’]t"
    r"|doesn['’]t)\s+(?:go|get|enter|belong|become|be\s+(?:\w+\s+)?(?:accepted|merged|allowed|used"
    r"|submitted|included|taken))\b)",
    re.IGNORECASE,
)
# "It therefore cannot be merged here": about a contribution, also where the sentence before
# only named a language model.
_INTO_PROJECT = re.compile(
    r"^\W*(?:(?:so|and|but|therefore|thus)\s*,?\s+)?(?:it|they|this|that|these|those)\s+(?:\w+\s+)?(?:cannot"
    r"|can['’]t|must\s+not|may\s+not|will\s+not|won['’]t)\s+(?:\w+\s+)?(?:be\s+(?:merged|accepted|submitted"
    r"|included)|go\s+in(?:to)?|enter|become\s+(?:a\s+)?part)\b",
    re.IGNORECASE,
)
# "AI tools" and "AI-generated code", not "an AI policy" or "an AI review bot"
_AI_USE = re.compile(
    rf"{_AI}(?!\s+(?:\w+\s+)?(?:review\w*|bots?|polic\w+|models?|providers?|features?|modules?"
    r"|guid\w+|rules?|chat\w*|plugins?|integrations?|backends?|APIs?|gateways?|services?)\b)",
    re.IGNORECASE,
)
_SHORT = 14


# "Choose your own tools. That includes LLMs.", "The same goes for code from ChatGPT."
_INCLUDES = re.compile(
    r"^\W*(?:and\s+)?(?:(?:this|that|it|these)\s+(?:(?:also|explicitly|equally|even)\s+)?(?:includes?|covers?"
    r"|appl(?:y|ies)\s+to|goes\s+for|holds\s+(?:true\s+)?for|extends\s+to)"
    r"|(?:the\s+)?same\s+(?:rules?\s+)?(?:goes|go|applies|apply|holds?|is\s+true)\s+(?:for|to|of))\s+",
    re.IGNORECASE,
)
# "code from ChatGPT", "AI-generated patches"
_AI_WORK = re.compile(
    rf"{_AI}[- ](?:generated|written|assisted|authored|produced|created|made)\b"
    r"|\b(?:code|patch(?:es)?|changes|contributions?|work|content|output|text|anything|everything|PRs?"
    rf"|pull\s+requests?)\s+(?:\w+\s+){{0,2}}?(?:from|by|of|with|using)\s+(?:\w+\s+){{0,2}}?{_AI}",
    re.IGNORECASE,
)


def _name_again(text: str, before: str) -> str:
    """Write "AI" for "they" or "it" when the clause before is short and names AI."""
    if not before or len(before.split()) > _SHORT or _AI_RE.search(text):
        return text
    if not _AI_USE.search(before):
        return text
    if _PROJECT_SPEAKS.search(before):
        text = _IT_RULES.sub(lambda m: f"{m['front']}we", text, count=1)
    text = _THEY.sub(lambda m: f"{m['front']}AI{m['be'].replace('’', chr(39))}", text, count=1)
    text = _THEY_CANNOT.sub(lambda m: f"{m['front']}AI", text, count=1)
    named = _USE_THEM.search(text)
    if named is None:
        return text
    verb = named["verb"].lower()
    if verb not in ("use", "using") and _NEARER.search(text, 0, named.start()):
        return text
    # "We do not reject patches because AI was used, we reject them because they are bad."
    if re.search(
        rf"(?:\b(?:not|never)|n['’]t)\s+(?:\w+\s+){{0,2}}?{verb}\b", before, re.IGNORECASE
    ):
        return text
    ai = "AI" if named["what"].lower() == "it" else "AI tools"
    return f"{text[: named.end('verb')]} {ai}{text[named.end() :]}"


# "We do not discourage AI tools", "we have nothing against big patches": the "not" reaches to
# the end of its own statement. The next one can say the opposite ("we forbid them") or turn to
# something else ("AI-generated ones are not accepted").
_SETS_NO_LIMIT = re.compile(
    rf"(?:\b(?:not|never|cannot|no\s+longer|neither)|n['’]t)\s+(?:(?:\w+\s+){{0,3}}?(?:{_RESTRICT}|{_RESTRICTED}"
    r"|mind|care|matter|reject(?:ed)?|refused?|closed?|declined?|turn(?:ed)?\s+(?:away|down)|stop(?:ped)?"
    r"|prevent(?:ed)?|keep|deter)\b|(?:\w+\s+)?(?:opposed|against|hostile|an?\s+(?:problem|issue))\b)"
    rf"|\b(?:refuse|decline)s?\s+to\s+{_RESTRICT}\b"
    r"|\bno\s+(?:\w+\s+)?(?:objections?|problems?|issues?|limits?|restrictions?|bans?|prohibitions?"
    r"|(?:rules?|polic(?:y|ies))\s+against)\b|\bnothing\s+against\b"
    r"|\b(?:nobody|no\s+one)\s+(?:\w+\s+)?(?:minds|cares)\b",
    re.IGNORECASE,
)
_STATEMENT_BEGINS = re.compile(
    r"(?:\s*[,:]\s+(?:(?:and|so(?!\s+that\b)|yet|though|although)\s+)?|\s+(?:and|so(?!\s+that\b)|yet|though|although)\s+)"
    r"(?=(?:(?:instead|rather|also|then|therefore|still|actually|indeed|in\s+fact)\s*,?\s+)?"
    # "we forbid them", "it is forbidden"
    r"(?:(?:we|I|you|they|it|this|that|these|those|there|nobody|no\s+one|everyone|anyone)\s+"
    r"(?!(?:who|that|which)\b)[\w'’]+"
    # "AI-generated pull requests are not accepted"
    r"|(?:(?!(?:that|which|who|whom|whose|if|when|whenever|unless|because|since|as|than|while|whether|where"
    r"|what|how|why|do|does|did|not|nor|neither|never)\b)[\w'’`./-]+\s+){1,9}?"
    rf"{_FINITE}"
    r"|please\s+\w+)"
    r"|(?<=[,:]\s)(?:do\s+not|don['’]t|never)\s+\w+"
    # "... and if your patch is too big, we close it"
    r"|(?:(?<=\band\s)|(?<=:\s))(?:if|when(?:ever)?|once|unless)\s+\w+)",
    re.IGNORECASE,
)
_HAS_A_VERB = re.compile(
    rf"\b(?:we|I|you|they|it)\s+\w+|{_FINITE}|\bno(?:thing|body)?\b", re.IGNORECASE
)
# "If you use AI and it helps, we do not mind", "..., but when you use it, you must say so": what
# comes after the comma belongs to the condition before it.
_OPEN_CONDITION = re.compile(
    r"(?:^|:|\b(?:and|but|so|yet)\b)\W*(?:even\s+)?(?:if|when(?:ever)?|while|although|though|because|since|as"
    r"|unless|until|whether|where|once|after|before|given)\b",
    re.IGNORECASE,
)


# What the project does not ask for: "we do not require you to name the tool", "we do not ban AI
# tools or ask you to disclose them". Disclosure rules read a clause without it. "Tools that do not
# require an account" asks nothing.
_DOES_NOT_ASK = re.compile(
    r"(?<!who )(?<!that )(?<!which )"
    r"\b(?:(?:(?:do|does|will)\s+not|don't|doesn't|won't"
    r"|(?:nor|neither)\s+(?:do|does|will)\s+(?:we|I|it|they|(?:the|this|our)\s+\w+)|(?P<joined>n?or))\s+"
    r"(?:\w+\s+)?(?:require|ask|expect|need)s?)\b"
    r"(?P<others>\s+(?:(?:the|our|your|any|for)\s+)*(?:us|me|others|reviewers?|maintainers?)\b)?",
    re.IGNORECASE,
)
# "Or" goes on with what the project does not do. "Don't hide AI use or expect ..." is said to the
# contributor, and so is "if the author does not disclose AI use or ask first".
_NOT_THE_PROJECT = (
    r"(?:(?:contribut|author|submitt|user|person|people|descri|commit(?!tee))\w*"
    r"|(?:pull|request|PR|patch|change|code|tool|agent|assistant|bot|model|issue|title|message|test)s?"
    r"|you|they|he|she|it|one|any\w+|every\w+|and|or|who|that|which|AI|LLMs?)\b"
)
_PROJECT_DOES_NOT = re.compile(
    r"\b(?:(?:we|I|(?:(?:the|our)\s+)?(?:\w+\s+)?(?:maintainers|reviewers|developers|members))\s+"
    r"(?:do\s+not|don't|never|neither)"
    rf"|(?:the|this|our)\s+(?!{_NOT_THE_PROJECT})\w+\s+(?:never|neither)"
    rf"|(?!{_NOT_THE_PROJECT})\w+\s+(?:(?:does|will)\s+not|doesn't|won't)"
    rf"|(?:(?:do|does|will)\s+not|don't|doesn't|won't|never|neither)\s+(?:\w+\s+)?{_RESTRICT})\b",
    re.IGNORECASE,
)
# What is not asked for ends at the next statement, a condition, an exception or a reason.
_ASKED_NO_FURTHER = re.compile(
    r"[;!?()–—]|[.:](?!\S)|\s-\s"
    r"|(?:,|,?\s+and)\s+(?P<told>disclose|declare|say|tell|state|mention|label|mark|name|list|describe)\b"
    r"|\s(?:and|but|(?<!say )(?<!do )so|yet|though|although|however|because|since|as|if|unless"
    r"|when(?:ever)?|while|until|must|should|shall|please|except|beyond|besides|than|only|just"
    r"|merely|simply|rather|instead)\b",
    re.IGNORECASE,
)
_LISTS = re.compile(
    r"(?:\s+(?:for|to|that|you|contributors?|authors?|any|either|all|one|of|the|these|those|following"
    r"|things?|items?))*\s*",
    re.IGNORECASE,
)
_CONNECTIVE = re.compile(
    r",?\s+(?:and|so|yet|though|although|however|then)\b,?\s+|,\s+", re.IGNORECASE
)
# "..., only that you disclose it", "nothing beyond a note": an exception says what is asked for.
_ASKED_AFTER_ALL = re.compile(
    r"(?:(?<=anything)\s+but|\W*(?:(?:and|but)\s+)?(?:except(?:\s+for)?|beyond|besides|than"
    r"|rather(?!\s+than)|only|just|merely|simply))\s+",
    re.IGNORECASE,
)
# "..., just the pull request", "only for larger changes": less of the same is asked for.
_ONLY_PART_OF_IT = re.compile(
    r"(?:if|whether|when(?:ever)?|where|once|after|in|on|at)\s"
    r"|(?:for\s+)?(?:(?:the|each|every|your)\s+(?:\w+\s+)?(?:pull\s+requests?|PRs?|descriptions?"
    r"|titles?|commits?|messages?|parts?|sections?|files?|functions?|tools?|models?)"
    r"|(?:one|an?)\s+(?:(?:short|single|brief)\s+)?(?:lines?|sentences?|words?)"
    r"|larger?|big(?:ger)?|substantial|significant|major)\b"
    r"(?!\s+(?:templates?|must|should|shall|will|can|may|needs?|has|have|is|are)\b)",
    re.IGNORECASE,
)
_UNLESS = re.compile(
    r"\W*unless\s+(?!you\s+(?:want|wish|like|prefer|choose|feel)\b)", re.IGNORECASE
)
# "Please say when you used AI", "you must name the tool". "Feel free to tell us" orders nothing.
_ORDER_BEGINS = re.compile(
    r"^\W*(?:(?:and|but|so|yet|then|please|do|always|kindly)\W+)*"
    r"|\b(?:please|must|should|shall|(?:have|has|needs?|required|expected|asked)\s+to)\s+(?:\w+ly\s+)?",
    re.IGNORECASE,
)
# "GitHub does not ask you to disclose AI use, but we do."
_BUT_ASKED = re.compile(
    r"\W*(?:we|I|you|maintainers|(?:the|this|our)\s+\w+)\s+(?:do|does|must|have\s+to)\W*$",
    re.IGNORECASE,
)
# "Document AI use", "annotate AI-generated code", "tick the box about AI use"
_AI_USE_TOLD = re.compile(
    rf"(?:document|record|report)\s+(?:{_AI}\s+(?:use|usage|assistance|involvement|help)"
    rf"|(?:the\s+)?(?:use|usage)\s+of\s+{_AI})\b"
    rf"|(?:annotate|attribute)\b[^.;:]{{0,30}}?{_AI}|(?:tick|check)\s+(?:the|this)\s+(?:\w+\s+)?box\b"
    rf"|(?:fill\s+in|complete)\s+the\s+{_AI}|sign\s+an?\s+\w+\s+(?:about|on|of)\s+{_AI}"
    rf"|write\s+down\s+(?:which|what|that|how|whether|if)\b[^.;:]{{0,30}}?{_AI}",
    re.IGNORECASE,
)
_TELLS_STEM = r"disclos|declar|acknowledg|announc|indicat|identif|specif|label|mention"
_TELLS_TOO = (
    r"sa(?:y|id)|tell|told|stat(?:es?|ed)\b|name|list|report|record|document|flag|mark|tag|credit|note"
    r"|describ|explain|inform|tick|check|fill|(?:transparent|open|honest|clear)\s+about"
)
# A disclosure, a label or a note, and "to flag it" or ", name it" but not "a feature flag".
_NAMES_A_TELLING = re.compile(
    rf"\b(?:{_TELLS_STEM}|attribut|trailer|disclaimer|statement)\w*|\b(?:notes?|answers?)\b"
    rf"|(?:\b(?:to|be|you|they)\s+(?:\w+ly\s+)?|,\s+|\bthat\s+)(?:{_TELLS_TOO})\w*",
    re.IGNORECASE,
)
# "Only that you say so", "just that the pull request says so"
_THAT_YOU_TELL = re.compile(
    r"(?:\b(?:to|be|is|are|you|they|that|contributors?|authors?|people|requests?|PRs?|descriptions?"
    rf"|commits?|messages?)\s+(?:\w+ly\s+)?|,\s+)(?:{_TELLS_STEM}|{_TELLS_TOO})\w*",
    re.IGNORECASE,
)
# "Only a label", "just a mention of the tool". The DCO statement, a statement that you wrote tests
# and a note in the changelog tell of something else.
_A_TELLING = re.compile(
    rf"(?:for\s+)?(?:{_NOTE_PLAIN}|{_NOTE_ON_AI}"
    r"|(?:(?:an?|the|any|your|one)\s+)?(?:(?:short|brief|simple|clear|explicit|honest|full|plain)\s+)?"
    r"(?:AI\s+)?(?:disclos(?:ures?|ing)|declarations?|acknowledge?ments?|attributions?|transparency"
    r"|mentions?|statements?|notes?|labels?|labell?ing|comments?|answers?|trailers?)"
    rf"(?:{_TOLD_END}|\s+(?:and|or|if|when)\b|(?<!answer)\s+{_PR_PLACE}"
    rf"|\s+that\s+you\s+(?:did|do|have){_TOLD_END}"
    r"|\s+(?:of|about|on|for)\s+(?:it|this|that|(?:the|which|what|any|your)\s+(?:tools?|models?))\b"
    rf"|\s+(?:of|about|on|for|that|saying|whether|to)\b[^.;]{{0,60}}?{_AI}))",
    re.IGNORECASE,
)
# "It is nice to mention it", and no order.
_WISH = re.compile(
    r"\b(?:nice|welcome|helps?|helpful|useful|kind|polite|free\s+to|may|can|could|might|happy|glad"
    r"|love|like)\b",
    re.IGNORECASE,
)
_OBLIGES = re.compile(
    r"\b(?:must|should|shall|please|required?|(?:have|has|needs?)\s+to)\b", re.IGNORECASE
)


# How many characters around "we do not require it" are searched for what is asked for after all
_NEARBY = 300


@dataclass(frozen=True)
class _NotAsked:
    """Where "do not require a label" stands in a clause."""

    verb: int
    begin: int
    stop: int
    # "Don't expect us to label it for you" says nothing about what contributors do.
    of_others: bool


def _what_is_not_asked(clause: str) -> list[_NotAsked]:
    parts: list[_NotAsked] = []
    project = _PROJECT_DOES_NOT.search(clause)
    for asks in _DOES_NOT_ASK.finditer(clause):
        begin = asks.end()
        if parts and begin <= parts[-1].stop:
            continue
        if asks["joined"] and not (project and project.end() <= asks.start()):
            continue
        stop = len(clause)
        for end in _ASKED_NO_FURTHER.finditer(clause, begin):
            so_far = clause[begin : end.start()]
            # "We do not ask you to label, mark or disclose it" and "we do not ask for any of these:
            # a label, a note" are lists.
            if not (end["told"] and " to " in so_far or end[0] == ":" and _LISTS.fullmatch(so_far)):
                stop = end.start()
                break
        # "We ask, but do not require, that you disclose it" goes on after the comma.
        aside = len(", ") if clause.startswith(", that ", begin) else 0
        # A statement is known by its first ten words.
        begins = _STATEMENT_BEGINS.search(clause, begin + aside, stop + 200)
        if begins and begins.start() < stop:
            stop = begins.start()
        if asks["others"]:
            begin = asks.start("others")
        if begin < stop:
            parts.append(_NotAsked(asks.start(), begin, stop, bool(asks["others"])))
    return parts


def _blanked(clause: str, parts: list[_NotAsked]) -> str:
    """The clause without "do not require a label". What is left keeps its place."""
    kept, done = [], 0
    for part in parts:
        kept += [clause[done : part.verb], " " * (part.stop - part.verb)]
        done = part.stop
    return "".join(kept) + clause[done:]


def _only_wished(text: str) -> bool:
    """True for "it is nice to mention it", said after "we do not require it"."""
    last = re.split(r"[,;:]", text)[-1]
    return bool(_WISH.search(last)) and not _OBLIGES.search(last)


def _orders_a_telling(text: str, start: int = 0) -> bool:
    """True for "so please say when you used AI" and not for "but please mention the issue"."""
    for order in _ORDER_BEGINS.finditer(text, start):
        if _AI_USE_TOLD.match(text, order.end()):
            return True
        verb = _TELLING.match(text, order.end())
        if verb:
            told = f"please {text[verb.start() :]}"
            return not _tells_something_else(told, 0, len(f"please {verb[0]}"))
    return False


def _excepts_a_telling(clause: str, begin: int) -> bool:
    """True when "you say so", "a label" or "the pull request" is still asked for."""
    rest = clause[begin : begin + _NEARBY]
    if _ONLY_PART_OF_IT.match(rest) or _A_TELLING.match(rest) or _AI_USE_TOLD.search(rest):
        return True
    front = clause[max(0, begin - _NEARBY) : begin]
    told = _THAT_YOU_TELL.search(front + rest, len(front))
    return _orders_a_telling(rest) or (
        told is not None and not _tells_something_else(front + rest, told.start(), told.end())
    )


def _asked_after_all(clause: str, part: _NotAsked) -> bool:
    """True when the clause asks for a telling beside this part.

    "You must document AI use, and" in front of it, or "only that you say so", "just the pull
    request" and "so name the tool" behind it.
    """
    if _orders_a_telling(clause[: part.verb], max(0, part.verb - _NEARBY)):
        return True
    exception = _ASKED_AFTER_ALL.match(clause, part.stop)
    if exception:
        return _excepts_a_telling(clause, exception.end())
    return _UNLESS.match(clause, part.stop) is not None or _orders_a_telling(
        clause[part.stop : part.stop + _NEARBY]
    )


def _asked_for(clause: str, parts: list[_NotAsked]) -> str:
    """The clause as a disclosure rule reads it: without what is not asked for.

    What follows is a statement of its own. "..., so say so" becomes "; say so", and "..., only that
    you disclose it" becomes "; require that you disclose it".
    """
    kept, done = [], 0
    for part in parts:
        stop, joint = part.stop, ""
        if after_all := _ASKED_AFTER_ALL.match(clause, stop):
            stop, joint = after_all.end(), "; "
            if not _TELLING.match(clause, stop) and _excepts_a_telling(clause, stop):
                joint = "; require "
        elif link := _CONNECTIVE.match(clause, stop):
            stop, joint = link.end(), "; "
        kept += [clause[done : part.verb], joint.rjust(stop - part.verb)]
        done = stop
    return "".join(kept) + clause[done:]


def _is_optional(text: str) -> bool:
    """True for a tick box or a heading such as "AI use (we do not require a label)"."""
    return bool(_NOT_REQUIRED.search(text)) or any(
        _NAMES_A_TELLING.search(text, part.begin, part.stop) and not _asked_after_all(text, part)
        for part in _what_is_not_asked(text)
        if not part.of_others
    )


def _statements(clause: str) -> list[tuple[int, str]]:
    """The statements of a clause that says what is not limited, with where each begins.

    Any other clause is returned whole.
    """
    if not _SETS_NO_LIMIT.search(clause):
        return [(0, clause)]
    statements = []
    start = 0
    for match in _STATEMENT_BEGINS.finditer(clause):
        said = clause[start : match.start()]
        if _OPEN_CONDITION.search(said.rpartition(",")[2]) or not _HAS_A_VERB.search(said):
            continue
        statements.append((start, said))
        start = match.end()
    statements.append((start, clause[start:]))
    return statements


# "We discourage AI", once the pronoun is named.
_RESTRAINS_AI = re.compile(
    r"(?<!\bnot )(?<!n't )(?<!n’t )(?<!\bnever )(?<!\bto )"
    rf"\b(?:{_RESTRICT}|reject|refuse|close|decline)s?\s+(?:(?:the|their|any)\s+)?(?:(?:use|usage)\s+of\s+)?{_AI}",
    re.IGNORECASE,
)


def _seems_to_limit_ai(clause: str) -> bool:
    """True for "we discourage AI" or "use AI only for tests", where no rule matched."""
    if not _AI_RE.search(clause):
        return False
    return bool(
        _RESTRAINS_AI.search(clause) or _SETS_LIMIT.search(_NO_RESTRICTION.sub(" ", clause))
    )


def _categories(
    sentence: Sentence,
    text: str,
    kind: str,
    has_term: bool,
    in_context: bool,
    names: frozenset[str],
    item_start: int | None = None,
) -> list[tuple[str, str]]:
    """The categories of one sentence. ``text`` is the sentence as it is matched.

    ``item_start`` is where a list item begins in ``text`` when the item is read
    after its lead-in line.
    """
    template_box = sentence.checkbox and kind == KIND_PR_TEMPLATE and has_term and in_context
    # "I did not use AI, or I disclosed it below" and "I reviewed the AI code, or I
    # did not use AI" are questions with two answers, not a "no AI" statement.
    two_answers = template_box and bool(_OR_DISCLOSED.search(text) or _OR_REVIEWED.search(text))
    if template_box and _NO_AI_BOX.search(text) and not two_answers:
        # In "written without AI assistance" the word "without" is the statement
        # itself and not a qualifier.
        category = _ban_or_conditional(_WITHOUT_AI.sub("with no ", text))
        return [(ATTEST if category == BAN else category, "ban-attest-no-ai")]
    found = _box_categories(sentence, text, kind, has_term, in_context)
    agent_disclosure = kind == KIND_AGENTS and bool(
        _AGENT_DISCLOSURE.search(text) or _AGENT_DISCLOSURE.search(sentence.heading)
    )
    before = ""
    permitted: int | None = None
    # The permissions that only say what is not limited: "we do not discourage AI tools".
    unlimited: set[tuple[str, str]] = set()
    not_asked: int | None = None
    parts = [
        (begin + offset, part, offset > 0)
        for begin, whole in _clauses(text)
        for offset, part in _statements(whole)
    ]
    for begin, part, goes_on in parts:
        clause, before = _name_again(part, before), part
        item = None
        if item_start is not None and begin < item_start < begin + len(clause):
            item = item_start - begin
        got = _clause_categories(
            clause, kind, has_term, in_context, names, two_answers, agent_disclosure, item
        )
        if unlimited and any(c == BAN or r == "permit-other-condition" for c, r in got):
            # "We do not discourage AI tools, we forbid them", "..., use them only for tests"
            found = [item for item in found if item not in unlimited]
            permitted = None
        if _SETS_NO_LIMIT.search(clause):
            unlimited.update(item for item in got if item[0] == ALLOWED)
        if not_asked is not None and (_BUT_ASKED.match(clause) or _orders_a_telling(clause)):
            # "We do not ask you to disclose AI use, but do name the tool" asks for a disclosure.
            found[not_asked] = (DISCLOSURE, found[not_asked][1])
        optional = [n for n, (category, _rule_id) in enumerate(got) if category == OPTIONAL]
        not_asked = len(found) + optional[0] if optional and _what_is_not_asked(clause) else None
        contrast = _CONTRAST.search(text, max(0, begin - 12), begin)
        if (
            permitted is not None
            and not got
            and not _NOTHING_NEEDED.search(clause)
            and (
                contrast
                or (not goes_on and _CONTRAST_LIMITS.search(clause))
                or _seems_to_limit_ai(clause)
            )
        ):
            # "AI is fine, but keep the patch small": a condition that no rule reads, so the
            # sentence is shown and does not count as a plain permission.
            found[permitted] = (MENTION, "permit-other-condition")
        permitted = next(
            (len(found) + n for n, (category, _rule_id) in enumerate(got) if category == ALLOWED),
            None,
        )
        found.extend(got)
    return found


# After a permission: "but we expect two things:", "AI is fine; don't overdo it".
_CONTRAST = re.compile(r"\b(?:but|however|whereas)\b", re.IGNORECASE)
_NOTHING_NEEDED = re.compile(
    r"\b(?:do(?:es)?\s+not|don['’]t|doesn['’]t|not|no)\s+(?:have|need|required?|matter|obliged|ask|care|mind)\b"
    r"|\bneed(?:\s+not|n['’]t)\b"
    # "... but the same standards apply as for any other patch"
    r"|\b(?:the|our|all)\s+(?:same|usual|normal|other)\s+(?:[\w-]+\s+){0,2}?(?:standards?|rules?|bar|requirements?"
    r"|process|criteria|guidelines?|checks|expectations)\b",
    re.IGNORECASE,
)
_CONTRAST_LIMITS = re.compile(
    r"\b(?:must|should|shall|need(?:s|ed)?|have\s+to|has\s+to|requir\w+|expect\w*|ask|want|please|only"
    r"|keep|make\s+sure|ensure|remember|never|not|no|cannot)\b|n['’]t\b|:\s*$",
    re.IGNORECASE,
)


# What a tick box can say about AI use: "I used Copilot", "AI-assisted", "AI helped me", "my use of
# AI is described above". "The AI module still loads" does not say how the change was made.
_BOX_TELLS_USE = re.compile(
    rf"{_AI}[- ]?(?:generated|written|assisted|authored|created|produced|made|aided|drafted|use"
    r"|usage|assistance"
    r"|involvement|help|aid|tooling|disclosure|contributions?|contributed|helped|wrote|generates|did)\b"
    rf"|{_AI}[^.;]{{0,60}}?\b(?:used|involved|helped|assisted|wrote|contributed|disclos\w+|declar\w+)\b"
    rf"|\b(?:used?|using|usage|{_MADE}|wrote|write|coded|prepared|built|worked|paired|asked|helped|help|aid"
    rf"|assistance|disclos\w+|declar\w+|describ\w+|list(?:ed)?(?!\s+of\b)|name|named|states?|stated|mark|marked|label\w*"
    rf"|mention\w*|credit\w*|attribut\w+|acknowledg\w+|note|noted|indicat\w+|specif\w+|provided?)\b"
    rf"[^.;]{{0,80}}?{_AI}"
    r"|\b(?:no|without|not|never)\s+(?:(?:an?|any|by|with|from|using|used?|involv\w+|contain\w*|includ\w+|rel(?:y|ied)"
    rf"|on|the|help|of|{_MADE})\s+){{0,4}}?{_AI}",
    re.IGNORECASE,
)
# "[ ] Copilot", "[ ] ChatGPT / Claude": under a heading or a line about the tools used.
_BOX_ONLY_NAMES = re.compile(
    rf"^\W*(?:(?:an?|the|other|another)\s+)?{_AI}(?:[^.;\w]{{1,6}}[\w-]{{1,30}}){{0,4}}\W{{0,9}}$",
    re.IGNORECASE,
)
_ASKS_FOR_TOOLS = re.compile(
    rf"{_AI}|\b(?:tools?|assist\w*|generated|disclos\w+|declar\w+|written|authored|how\s+was)\b",
    re.IGNORECASE,
)
# "AI-generated code was tested by me", "all AI output has been checked"
_BOX_AI_WORK = re.compile(
    rf"{_AI}[- ](?:generated|written|assisted|authored|produced|created|made)\b"
    rf"|{_AI}\s+(?:outputs?|code|suggestions?|content|text|changes|contributions?|parts|edits?|work|results?"
    r"|responses?|answers?|completions?)\b"
    r"|\b(?:code|lines?|parts?|patch(?:es)?|changes|contributions?|work|content|outputs?|text|suggestions?|results?"
    rf"|edits?|anything|everything|what(?:ever)?)\b[^.;,]{{0,40}}?{_AI}",
    re.IGNORECASE,
)
_WORK_WAS_REVIEWED = re.compile(
    r"\b(?:was|were|is|are|been|got)\s+(?:(?!not\b)\w+\s+){0,2}?(?:reviewed|verified|tested|checked|understood"
    r"|validated|edited|vetted|read)\b",
    re.IGNORECASE,
)
# What a person confirms to have reviewed: the change, and not "the LLM client".
_REVIEWED_THE_WORK = re.compile(
    r"\b(?:code|chang\w+|lines?|patch(?:es)?|diff|PRs?|pull\s+requests?|commits?|contributions?|submissions?|work"
    r"|everything|anything|outputs?|suggestions?|results?|what(?:ever)?|text|content|edits?|parts?|material"
    r"|generated|written|(?:review\w*|read|underst\w+|verif\w+|test\w*|(?:double-?)?check\w*|explain|responsib\w+\s+for"
    r"|vouch\s+for|answer\s+for|stand\s+behind|(?:gone|went)\s+(?:through|over)|looked\s+(?:at|over|through))\s+"
    r"(?:\w+\s+)?(?:it|them|this|these|those|that))\b",
    re.IGNORECASE,
)


# After "If AI was used," in a tick box: the words with which the contributor says so.
_BOX_TOLD = re.compile(
    r"\b(?:disclos\w+|declar\w+|describ\w+|list(?:ed)?|named?|stated?|mark(?:ed)?|label\w*|tag(?:s|ged)?"
    r"|mention\w*|credit\w*|attribut\w+|acknowledg\w+|note|noted|indicat\w+|specif\w+|said|say|told|tell"
    r"|document(?:ed)?|identif\w+|flag(?:ged)?|report(?:ed)?|which|what|how|trailers?|co-?author\w*"
    r"|(?:check|tick|mark|select)\s+(?:this|the))\b",
    re.IGNORECASE,
)


def _box_categories(
    sentence: Sentence, text: str, kind: str, has_term: bool, in_context: bool
) -> list[tuple[str, str]]:
    """The tick-box rules, which read the whole box and not one clause of it."""
    if not (sentence.checkbox and kind == KIND_PR_TEMPLATE and has_term and in_context):
        return []
    if _CONFIRMS_A_DOCUMENT.search(text) or _BOX_IS_RULE.match(text):
        return []
    # "I understand every line, including the parts written with AI" confirms
    # review. It is a disclosure only if it also states AI use, and "No AI was
    # used" in one of the answers states no use. Each clause can confirm review:
    # "I did not just paste what Copilot suggested; I read it and understand it".
    if _only_something_else(text):
        return []
    reviews = bool(
        (
            any(_REVIEW_BOX.search(clause) for _begin, clause in _clauses(text))
            and _REVIEWED_THE_WORK.search(text)
        )
        or (_BOX_AI_WORK.search(text) and _WORK_WAS_REVIEWED.search(text))
        or _OR_REVIEWED.search(text)
    )
    states_use = _BOX_STATES_USE.search(_NO_AI_BOX.sub(" ", _BOX_CONDITION.sub(" ", text)))
    condition = _BOX_CONDITION.match(text)
    if condition and _AI_RE.search(condition[0]) and text[condition.end() :].strip(" .,;:_"):
        # "If AI was used, the tests still pass" confirms the tests and tells nobody about AI.
        tells_use = _BOX_TOLD.search(text, condition.end())
    else:
        tells_use = _BOX_TELLS_USE.search(text) or (
            _BOX_ONLY_NAMES.match(text)
            and _ASKS_FOR_TOOLS.search(f"{sentence.heading} {sentence.lead}")
        )
    found: list[tuple[str, str]] = []
    if states_use or (tells_use and not reviews):
        category = OPTIONAL if _is_optional(text) else DISCLOSURE
        found.append((category, "disclose-checkbox"))
    if reviews:
        found.append((REVIEW, "review-checkbox"))
    return found


# "when contributing", "if you like": a setting or a choice, not a condition.
_NOT_A_CONDITION = re.compile(
    r"^(?:(?:when(?:ever)?|while|if|once)\s+(?:(?:you|contributors?|people)(?:'re|'d|'ve)?\s+)?"
    r"(?:(?:are|have|would|want|wish|like|love|plan|intend|decide|hope|try|going|about|ready|to)\s+){0,4}"
    r"(?:contribut\w*|writ\w+|work\w*|help(?:ing)?|participat\w+|get(?:ting)?\s+(?:started|involved)"
    r"|cod(?:e|es|ing)|develop\w*|prepar\w+|submit\w*|creat\w+|mak(?:e|ing)|open\w*|send\w*|program\w*)"
    r"(?:\s+(?:to\s+|on\s+|for\s+|in\s+|with\s+|us\s+)?(?:(?:this|the|an?|your|our|any|some|new)\s+){0,2}"
    r"(?:project|repo\w*|code(?:base)?|patch\w*|PRs?|pull requests?|changes?|contributions?"
    r"|documentation|docs|tests?|features?|it|them|us|me|here|issues?|improvements?|something|anything))*"
    r"|if\s+you\s+(?:like|want|wish|prefer|choose|need"
    r"|find\s+(?:[\w-]+\s+){1,3}?(?:useful|helpful|handy|convenient))"
    r"(?:\s+(?:to|it|them))?"
    r"|(?:if|when)\s+(?:it|that|this|they)\s+(?:suits?|helps?|works?\s+for)(?:\s+you)?"
    r"|if\s+(?:a|the|your)\s+(?:user|person|human|contributor|maintainer|developer)\s+(?:\w+\s+)?(?:asks?|wants?"
    r"|tells?|requests?|instructs?|prompts?)\b[^.;,]{0,120}|until\s+further\s+notice"
    r"|but\s+you\s+(?:do\s+not|don['’]t|need\s+not)\b.*)\s*[,.!]?$",
    re.IGNORECASE,
)


# "AI code that you have reviewed is welcome": the relative clause is the condition.
_REVIEWED_RELATIVE = re.compile(
    r"\bonly\s+(?:\w+(?:ly)?[- ])?(?:reviewed|tested|verified|checked|edited|vetted)\s"
    r"|\b(?:that|which|who)\s+(?:you\s+(?:have\s+|can\s+)?(?:\w+ly\s+)?(?:reviewed|understand|understood"
    rf"|tested|verified|checked|read|explain|{_WENT_OVER})|(?:is|are|has\s+been|have\s+been|was|were)\s+(?:\w+\s+)?"
    r"(?:reviewed|understood|tested|verified|checked|edited|vetted))\b",
    re.IGNORECASE,
)
_DISCLOSED_RELATIVE = re.compile(
    # "Only disclosed AI-generated code is accepted", "AI code that you have disclosed"
    r"\bonly\s+(?:\w+ly\s+)?(?:disclosed|declared|label+ed|marked|flagged)\s"
    r"|\b(?:that|which)\s+(?:you\s+(?:have\s+)?(?:\w+ly\s+)?(?:disclose[ds]?|declared?|label+ed|marked)"
    r"|(?:is|are|has\s+been|have\s+been|was|were)\s+(?:\w+\s+)?(?:disclosed|declared|label+ed"
    r"|marked|flagged|attributed))\b",
    re.IGNORECASE,
)


# "If the issue is labelled ai-ok" is not about a label on the contributor's work.
_ISSUE_LABEL = re.compile(
    r"\b(?:issues?|tickets?|tasks?)\s+(?:[\w'`-]+\s+){0,3}?(?:label|tag|mark|flag)\w*",
    re.IGNORECASE,
)


def _framed(hit: re.Match[str]) -> bool:
    """True for "if an assistant helps, great": the "if" frames the permission."""
    return "frame" in hit.re.groupindex and hit.group("frame") is not None


# "AI tools are welcome where they make sense", "we accept AI-generated code that touches the
# docs". Not "use any AI tool that helps you".
_PERMIT_SOME = re.compile(
    r"\bwhere\s+(?!(?:you|it|they)\s+(?:like|want|wish|prefer|helps?|fits?|suits?)\b)\w"
    r"|(?<![,(])(?<!\bso)(?<!\bgiven)(?<!\bnow)(?<!\bprovided)(?<!\bsuch)(?<!\bthan)(?<!\bsay)(?<!\bmatter)(?<!\bof)(?<!\bin)(?<!\bto)(?<!\bfor)"
    r"(?<!\bwith)\s(?:that|which|who)\s+"
    r"(?!(?:you|they|contributors?|people|we|one|someone|anyone)\b"
    r"|(?:(?:is|are|was|were|has\s+been|have\s+been|be)\s+)?(?:\w+ly\s+)?(?:generated|written|created|produced"
    r"|made|authored|used|available|helpful|useful|based)\b"
    r"|(?:(?:can|may|might|could|will|would)\s+)?(?:help|assist|support|writ|generat|produc|creat|suggest|complet"
    r"|us|includ)(?:e|es|s|ed)?\b)\w",
    re.IGNORECASE,
)


def _permit_limit(clause: str, hit: re.Match[str]) -> tuple[str, str] | None:
    """A permission for some of the work, people or time is shown and allows nothing in general."""
    term = _AI_RE.search(clause, hit.start(), hit.end())
    stated = _PARENTHETICAL.sub(" ", clause)
    if (
        _PERMIT_LIMITS.search(stated)
        or _PERMIT_SOME.search(clause, term.end() if term else hit.end())
        or (term is not None and _has_limit(clause, term.end(), hit.end(), permits=True))
    ):
        # A project that bans AI code can still allow "AI for research".
        aside = _SIDE_USE.search(clause) or _NARROW_USE.search(clause) or _only_text(clause)
        return MENTION, "mentions-ai" if aside else "permit-other-condition"
    return None


# "Allowed with disclosure", "welcome after human review", "fine under human supervision".
_PERMIT_WITH = re.compile(
    r"(?<![\w-])(?:with|under|after|upon|given|pending|following|subject\s+to|through|by)\s+(?!no\b|or\s+without\b)"
    r"(?P<what>(?:(?!(?:and|but|because|so|since|if|when|unless)\b)[\w'’`-]+[\s,]*){1,7})",
    re.IGNORECASE,
)


def _permit_with(clause: str, begin: int) -> tuple[str, str] | None:
    """The condition in "allowed with disclosure" or "welcome after human review"."""
    for phrase in _PERMIT_WITH.finditer(clause, begin):
        about = _about(phrase[0])
        if about is not None:
            rule_id = "permit-if-disclosed" if about == DISCLOSURE else "permit-if-reviewed"
            return about, rule_id
    return None


def _permit_condition(clause: str, hit: re.Match[str]) -> tuple[str, str] | None:
    """What a permission depends on, when the clause names a condition or a limit."""
    begin = hit.end() if _framed(hit) else 0
    # "AI tools are allowed, but don't expect us to label anything" is no condition.
    written, clause = clause, _blanked(clause, _what_is_not_asked(clause))
    marker = condition = None
    for marker in _PERMIT_CONDITION.finditer(clause, begin):
        condition = clause[marker.start() :]
        # "If you like, ...", "When you contribute, ...": the condition ends at the comma.
        first = condition.split(",", 1)[0] if marker.start() < 20 else condition
        if not _NOT_A_CONDITION.match(first.strip()):
            break
        condition = None
    if marker is None:
        if _DISCLOSED_RELATIVE.search(clause):
            return DISCLOSURE, "permit-if-disclosed"
        if _REVIEWED_RELATIVE.search(clause):
            return REVIEW, "permit-if-reviewed"
    if marker is None or condition is None:
        term = _AI_RE.search(clause, hit.start(), hit.end())
        begin = term.end() if term else hit.end()
        limited, about = _limit_in_front(
            clause, hit.start(), term.start() if term else hit.start(), permits=True
        )
        if about is not None:
            rule_id = "permit-if-disclosed" if about == DISCLOSURE else "permit-if-reviewed"
            return about, rule_id
        if limited:
            return MENTION, "permit-other-condition"
        return _permit_with(clause, begin) or _permit_limit(clause, hit)
    about = _about(condition)
    if about == DISCLOSURE and not _NOT_REQUIRED.search(written, marker.start()):
        return DISCLOSURE, "permit-if-disclosed"
    if about == REVIEW:
        return REVIEW, "permit-if-reviewed"
    # "as long as it is digestible": a condition that is neither, so the
    # sentence is shown and does not count as a plain permission.
    return MENTION, "permit-other-condition"


# "Do I have to disclose AI use?" is asked by the contributor and not of them.
_ASKED_BY_READER = re.compile(
    r"^\W*(?:do|can|may|must|should|could|will|am)\s+(?:I|we)\b|^\W*is\s+it\b", re.IGNORECASE
)


# "We welcome [contributions made with] AI tools" permits AI work. "We welcome discussion about AI
# tools", "we accept that AI is here to stay" and "we take more time to review AI patches" do not:
# only these words may stand between the verb and the AI term.
_PERMITTED_WORK = re.compile(
    r"\b(?:code|contributions?|patch(?:es)?|PRs?|pull\s+requests?|merge\s+requests?|MRs?|submissions?|commits?"
    r"|changes|work|content|documentation|docs|tests?|fix(?:es)?|features?|issues?|reports?|improvements?"
    r"|translations?|files?|everything|anything|something|it|them|those|these|snippets?|scripts?|modules?|parts?)\b",
    re.IGNORECASE,
)
_TO_THE_TOOL = re.compile(
    r"(?:\W|\b(?:that|which|you|who|they|it|is|are|was|were|has|have|had|been|be|being|may|can|could|also|even|still"
    r"|\w+ly|made|written|generated|created|produced|developed|authored|drafted|assisted|prepared|built|coded"
    r"|composed|helped|done|came|come|coming|by|with|using|via|from|through|in|of|for|on|at|the|an?|any|some|all|both"
    r"|each|every|such|your|their|our|this|these|those|them|help|use|uses|usage|used|aid|assistance|support|power"
    r"|benefits?|tools?|like|as|involv\w+|includ\w+|contain\w*|to|write|create|generate|produce|develop|prepare"
    r"|open|submit|send|people|contributors?|developers?|authors?|users?|anyone|everyone|humans?|modern|generative"
    r"|popular|other|others|different|various|more|new|good|great|useful|helpful|responsible|thoughtful|careful"
    r"|quality|kinds?|types?|forms?|sorts?|whether|if|when|or|and|not|no|without|either|matter|regardless|project"
    r"|repo\w*|codebase|assist|workflows?|coding|code|programming|today['’]s|current|latest|smart|an)\b)*",
    re.IGNORECASE,
)
# "We do not limit the size of pull requests written with AI", "... the discussion of AI tools":
# no word about whether AI may be used.
_A_MEASURE_OF = re.compile(
    r"\b(?!(?:use|usage|uses|using|kinds?|types?|forms?|sorts?|submissions?|inclusion|contributions?|any|all|some|most|none"
    r"|many|each|either|both|parts?|pieces?|means|help|outputs?|instead|because|out|inside|outside|made|composed)\b)"
    r"[\w'’-]+\s+of\b",
    re.IGNORECASE,
)
_NEXT_OBJECT = re.compile(
    r",|;|\b(?:and|or|including|like|such\s+as|as\s+well\s+as|e\.g\.)", re.IGNORECASE
)
_NOT_TAKEN = re.compile(
    r"\btakes?\b[^.;]{0,100}?\b(?:seriously|into\s+account|into\s+consideration|lightly|personally"
    r"|for\s+granted)\b",
    re.IGNORECASE,
)


def _permits_ai_work(clause: str, hit: re.Match[str], restriction: bool) -> bool:
    """False when the verb of a permission is about something else than AI work.

    ``restriction`` is true for "we do not limit ...", which permits only what it names.
    """
    kind = next((k for k in ("what", "taken", "used") if hit.groupdict().get(k) is not None), None)
    if kind is None:
        return True
    if _NOT_TAKEN.search(clause, hit.start()):
        return False
    gap = hit[kind]
    if gap.strip().lower() == "that":
        return False
    objects = _NEXT_OBJECT.split(gap)
    if restriction and _A_MEASURE_OF.search(objects[-1]):
        return False
    checked = objects[-1:] if restriction or kind == "used" else [objects[0], objects[-1]]
    for words in checked:
        ends = [work.end() for work in _PERMITTED_WORK.finditer(words)]
        if not _TO_THE_TOOL.fullmatch(words, ends[-1] if ends else 0):
            return False
    return True


# "Have you read our AI policy?", "Are you aware of our rules on AI tools?"
_ASKS_ABOUT_A_TEXT = re.compile(
    r"\b(?:did|do|does|have|has|are|were|is|was)\s+(?:you|we|I|this|it|(?:the|your)\s+(?:\w+\s+){1,2}?)\s*"
    r"(?:(?:already|also|ever|carefully|fully|now|yet|all)\s+){0,2}"
    r"(?:read|seen?|saw|know|known|aware|familiar|check(?:ed)?|follow(?:ed)?|agreed?|accept(?:ed)?|review(?:ed)?"
    r"|understand|understood|compl(?:y|ied|iant)|visit(?:ed)?|consult(?:ed)?|look(?:ed)?|updated?|chang(?:e|ed)"
    r"|found|find|have|got|add(?:ed)?|link(?:ed)?)\b[^?]{0,80}?"
    r"\b(?:polic(?:y|ies)|guidelines?|guidance|guides?|rules?|terms|pages?|docs?|documents?|documentation"
    r"|sections?|statements?|instructions?|covenant|questions?)\b",
    re.IGNORECASE,
)
_DATA_LABEL = re.compile(
    rf"{_AI}(?:[- ]\w+)?\s+(?:samples?|records?|rows?|data\s?points?|examples\s+in\s+the\s+data)\b",
    re.IGNORECASE,
)
_NOT_THE_USE = re.compile(
    r"\b(?:tell\s+(?:us|me)|let\s+(?:us|me)\s+know|state|mention|share|describe|list|name|note|say|report|explain"
    r"|indicate|include|specify)\s+(?:(?:your|an?|any|the|some)\s+){0,2}(?:(?:own|personal|honest)\s+)?"
    r"(?:opinions?|views?|thoughts?|experiences?|positions?|preferences?|ideas?|feedback|questions?|interests?"
    r"|feelings?|concerns?|favou?rites?)\b"
    r"|\bwhat\s+(?:you|people|they)\s+think\b|\bhow\s+(?:you\s+feel|(?:the|our|this)\b"
    rf"(?!\s+(?:\w+\s+)?(?:{_AI}|tools?|models?|assistants?|code|patch|change|work)\s+(?:was|were|has\s+been|helped|contributed)\b))"
    rf"|\b(?:which|what)\s+(?:\w+\s+)?{_AI}[^.;]{{0,40}}?\byou\s+(?:would|want|like|prefer|recommend|wish|need|miss"
    r"|expect)\b"
    rf"|{_AI}(?:\s+(?!if\b|when\b)\w+)?\s+(?:that\s+)?you\s+(?:would\s+like|want|wish|recommend|prefer)\b"
    rf"|\b(?:if|whether|when|that)\s+(?:our|the|this|these)\s+(?:\w+\s+)?{_AI}[- ]?(?:polic(?:y"
    r"|ies)|rules?"
    r"|guidelines?|guidance|section|page|docs|documentation|statement|FAQ)\b",
    re.IGNORECASE,
)
# "AI companies", "the AI roadmap", "your AI subscription", "AI crawlers".
_OTHER_NOUN_AFTER = re.compile(
    r"[- ](?!(?:generated|written|assisted|authored|produced|created|made|powered|based|driven"
    r"|aided)\b)"
    r"(?:\w+\s+)?(?:compan(?:y|ies)|startups?|vendors?|crawlers?|scrapers?|spiders?|costs?|bills?"
    r"|subscriptions?|accounts?|roadmaps?|hype|news|articles?|papers?|talks?|events?|conferences?|jobs?"
    r"|training|integrations?|backends?|modules?|SDKs?|keys?|APIs?|research(?:ers?)?|experts?"
    r"|products?(?!\s+(?:listed|named|credited))"
    r"|sales\w*|topics?|discussions?|debates?|trends?|players?|opponents?|engines?)\b",
    re.IGNORECASE,
)
# "Pull requests about AI tools", "features for the AI assistant", "to train an LLM", "the idea that
# AI ...", "insults against people who use AI".
_TOPIC_BEFORE = re.compile(
    r"(?:\b(?:about|regarding|concerning|on\s+the\s+(?:topic|subject)\s+of|train(?:s|ed|ing)?"
    r"|fine-?tun(?:e|es|ed|ing)|(?:features?|requests?|support|plug-?ins?|integrations?|fix(?:es)?|docs"
    r"|documentation|tests?|patch(?:es)?|PRs?)\s+for|(?:sections?|chapters?|parts?|pages?|rules?"
    r"|(?<!tolerance )polic(?:y|ies)"
    r"|documents?|notes?|guides?|paragraphs?|positions?|stance|guidance|guidelines?|views?)\s+(?:on|for|to))\s+(?:(?:an?|the|our|your|its|any|other|new)\s+)?"
    r"(?:(?!(?:code|patch(?:es)?|changes?|work|parts?|lines?|what|it|them)\b)[\w-]+\s+){0,2}?"
    r"|\b(?:idea|notion|claim|view|belief|assumption|argument|myth|fact)\s+that\s+(?:\w+\s+)?"
    r"|\b(?:touch\w*|affect\w*|refactor\w*|break(?:s|ing)?)\s+(?:the|our|any)\s+"
    r"|\bagainst\s+(?:people|those|anyone|contributors?|users?)\s+who\s+(?:\w+\s+){1,2})$",
    re.IGNORECASE,
)


# "Using AI tools", "submitting AI-generated code", "the use of AI" and "parts of AI-generated
# code" are ways to make work with AI. A permission or a ban on anything else done with AI, such
# as "reporting", "discussing" or "disclosure of", rules on that and not on AI use.
_MAKES_USE = (
    r"(?:using|employing|utili[sz]ing|applying|leveraging|submitting|sending|contributing|opening|creating"
    r"|generating|writing|producing|posting|pushing|committing|including|adding|merging|accepting|allowing"
    r"|permitting|relying|depending|working|coding|programming|developing|building|making|copying|pasting|passing"
    r"|running|letting|having|asking|prompting|consulting|getting|adopting|proposing|offering|providing|uploading"
    r"|bringing|involving|introducing|taking|incorporating|integrating|attaching|entering|filing|drafting|authoring"
    r"|copy-?pasting|preparing|sneaking|presenting|being|trying|experimenting|playing|turning|outsourcing|delegating|leaving"
    r"|handing|containing|consisting|originating|stemming|resulting|coming|featuring|comprising|deriving|embedding"
    r"|implementing|refactoring|fixing|translating|completing|seeking|engaging|cooperating|collaborating|pairing"
    r"|dumping|throwing|dropping|doing|publishing|delivering|supplying|maintaining|designing|composing|assisting"
    r"|pretending|claiming|hiding|concealing|denying|lying|misrepresenting|obscuring|omitting|withholding|failing"
    r"|forgetting|steering|staying|keeping|helping|inserting|putting|shipping|checking\s+in|opting|going|receiving|seeing|wanting|welcoming"
    # no verbs at all
    r"|anything|everything|something|nothing|during|regarding|concerning|following|existing|emerging|leading"
    r"|according|upcoming|missing|remaining|interesting|reasoning|ongoing|accompanying|owing|considering|pending"
    r"|excluding|barring|providing|assuming|non-[a-z]+ing)"
)
_USE_OF = (
    r"(?:use|uses|usage|utili[sz]ation|help|aid|assistance|support|means|way|outputs?|results?|products?|work|works"
    r"|parts?|portions?|pieces?|blocks?|chunks?|snippets?|walls?|piles?|heaps?|sections?|lines?|bits?|kinds?|types?|forms?|sorts?|any|all|most|some|none|each|much|many"
    r"|few|half|clear|free|rid|lots?|plenty|amounts?|numbers?|volumes?|majority|bulk|rest|inclusion|submissions?|introduction|additions?"
    r"|involvement|presence|adoption|contributions?|code|patch(?:es)?|PRs?|requests?|content|text|suggestions?"
    r"|responses?|answers?|copy|copies|consists?|made|composed|because|out|outside|inside|regardless|instead"
    r"|irrespective|spite|favou?r|fans?|case|choice|combination|mix|mixture|application|employment|integration"
    r"|incorporation|exception|level|degree|extent|accuracy|quality|creation|generation|production|acceptance"
    r"|thanks|think|thought|one|two|capable|wary|tired|aware|sceptical|skeptical|supportive|flood|wave|influx|rise"
    r"|increase|growth|advent|popularity|age|era|time|times|world|speed|power|benefits?|advantages?|risks?|dangers?"
    r"|problems?|issues?|limits?|limitations?|abilit(?:y|ies)|capabilit(?:y|ies)|nature|state|status|future|impact"
    r"|effects?|tide|deluge|surge|slew|spread|avalanche|tsunami|burden|cost|costs|load|stream|ban|prohibition)"
)
_WITH_WORDS = (
    r"(?:(?:the|an?|any|all|some|such|your|our|their|its|this|that|these|those|more|other|new|latest|modern|external"
    r"|commercial|popular|generative|so-called|purely|fully|entirely|partly|partially|mostly|mainly|completely|largely"
    r"|heavily|raw|unreviewed|unedited|unverified|unchecked|undisclosed|low-quality|your\s+own)\s+){0,3}"
)
_DONE_WITH_AI = re.compile(
    rf"(?:(?<![\w-])(?!{_MAKES_USE}\b)[a-z][a-z-]+ing\s+(?:(?:on|with|about|against|to|of|from|by|over|in|into|at|for|down|out|up"
    rf"|off|away)\s+)?|(?<![\w-])(?!{_USE_OF}\b)[a-z][\w'’-]*\s+of\s+"
    r"|\b(?:feedback|documentation|docs|opinions?|views?|comments?|discussions?|questions?|articles?|talks?|research"
    r"|debates?|reports?|thoughts?|tutorials?|guides?|information|posts?|papers?|complaints?|notes?|advice|tips)\s+on\s+)"
    rf"{_WITH_WORDS}(?:(?:use|usage)\s+of\s+{_WITH_WORDS})?$",
    re.IGNORECASE,
)


# "Reviewing AI-generated code does not make it acceptable"
_NO_HELP = re.compile(
    r"\b(?:does|do|will)\s+not\s+(?:make|turn|change|help|suffice|count)\b|\bis\s+not\s+(?:enough|sufficient|an?\s+excuse)\b",
    re.IGNORECASE,
)


def _done_with_ai(clause: str, term: re.Match[str]) -> bool:
    """True when the words before an AI term do something other than use it or work with it."""
    if _NO_HELP.search(clause):
        return False
    return bool(_DONE_WITH_AI.search(clause, max(0, term.start() - 80), term.start()))


def _something_else(clause: str, term: re.Match[str]) -> bool:
    """True when an AI term names a document, a product or a topic, and not the tool in use."""
    return bool(
        _DOCUMENT_AFTER.match(clause, term.end())
        or _OTHER_NOUN_AFTER.match(clause, term.end())
        or _TOPIC_BEFORE.search(clause, max(0, term.start() - 60), term.start())
    )


def _only_something_else(clause: str, begin: int = 0) -> bool:
    """True when every AI term from ``begin`` on names something else: "our AI policy"."""
    terms = list(_AI_RE.finditer(clause, begin))
    return bool(terms) and all(_something_else(clause, term) for term in terms)


def _closed_unless(clause: str, end: int) -> str:
    """The category of "AI patches will be closed", by what follows at ``end``.

    "... unless disclosed" and "... without a label" ask for disclosure, and "... if you have
    not tested them" for a review. "... without review" says that nobody will look at them.
    """
    follows = _CONDITION_FOLLOWS.match(clause, end) or _WITHOUT_FOLLOWS.match(clause, end)
    missing = _missing(clause, end) if follows else None
    if missing == DISCLOSURE:
        return DISCLOSURE
    if missing == REVIEW and not _REFUSES_TO_REVIEW.match(clause, end):
        return CONDITIONAL
    return BAN


_ABOUT_A_REPORT = re.compile(
    r"\b(?:about|explain|defend|for|behind|of|understand)\s+(?:your|the|an?|their)\s+(?:\w+\s+)?"
    r"(?:(?:bug|issue|security|vulnerability)\s+reports?|issues?|(?:feature\s+)?requests?|comments?|questions?|translations?)\b",
    re.IGNORECASE,
)
# "We do not accept AI-generated code or AI-generated tests" is about more than tests.
_AND_OTHER_WORK = re.compile(
    rf"(?P<work>{_AI}[- ]{_MADE}\s+(?:code|contributions?|patch(?:es)?|PRs?|pull\s+requests?"
    r"|commits?|submissions?|changes))"
    rf"(?:,?\s+(?:or|and|nor)|,|/)\s+(?:any\s+|no\s+)?{_AI}[- ]{_MADE}\s+\w+\b",
    re.IGNORECASE,
)


_TELLING_RULES = frozenset(
    {
        "disclose-must",
        "disclose-must-state",
        "disclose-required",
        "disclose-imperative",
        "disclose-label",
        "disclose-if-used",
        "disclose-describe-use",
        "disclose-statement",
    }
)
# The verb of the pronoun rule: "say so", "mention it", "tell us about it".
_PRONOUN_VERB = re.compile(
    r"\b(?:disclos|declar|say|be\b|label|flag|mention|acknowledg|mark|tag|identif|state|note|tick|check|select|tell"
    r"|let\s+us\s+know)\w*",
    re.IGNORECASE,
)


def _clause_categories(
    clause: str,
    kind: str,
    has_term: bool,
    in_context: bool,
    names: frozenset[str],
    two_answers: bool,
    agent_disclosure: bool,
    item: int | None = None,
) -> list[tuple[str, str]]:
    question = clause.rstrip().endswith("?")
    if question and (kind != KIND_PR_TEMPLATE or _ASKED_BY_READER.match(clause)):
        # "Should AI-written code require disclosure?" asks and does not rule. A
        # question in a pull request template is what the contributor answers.
        return []
    found: list[tuple[str, str]] = []
    if item is None:
        clause = _AND_OTHER_WORK.sub(r"\g<work>", clause)
    # "Never add a Co-authored-by line for Claude" is neither a ban nor a disclosure rule. What else
    # the clause says is read without it.
    rest = _without_refusals(clause)
    if rest != clause:
        if has_term and in_context:
            found.append((NARROW, "ban-ai-credit"))
        clause = rest
    # What a disclosure rule reads. In "you must disclose AI use, and we do not require a special
    # label" the rule is still there, and in "we do not require you to label it" it is not.
    left_out = _what_is_not_asked(clause)
    asked = _asked_for(clause, left_out)
    not_asked: list[tuple[str, str]] = []
    for rule in RULES:
        if rule.id in _BOX_RULES or (rule.only_kind and rule.only_kind != kind):
            continue
        agent_rule = kind == KIND_AGENTS and (
            rule.id in _AGENT_FILE_RULES or (agent_disclosure and rule.category == DISCLOSURE)
        )
        if rule.needs == "term" and not (has_term and (in_context or agent_rule)):
            continue
        if rule.needs == "context" and not (in_context or agent_rule):
            continue
        if rule.id == "ban-attest-no-ai" and two_answers:
            continue
        read = _OUR_WORK.sub("we", clause) if rule.id == "review-understand" else clause
        hit = rule.pattern.search(asked if rule.category == DISCLOSURE else read)
        was_left_out = hit is None and rule.category == DISCLOSURE and asked != clause
        if was_left_out:
            hit = rule.pattern.search(clause)
        if hit is None:
            continue
        inside = [part for part in left_out if part.verb < hit.end() and hit.start() < part.stop]
        after_all = any(_asked_after_all(clause, part) for part in inside)
        before = [part for part in left_out if part.stop <= hit.start()]
        category = rule.category
        rule_id = rule.id
        if _not_our_rule(read, hit.start(), hit.end(), names, rule.category == ALLOWED):
            continue
        if category in (BAN, ALLOWED):
            term = _AI_RE.search(clause, hit.start(), hit.end())
            some = term is not None and _ONLY_SOME.search(clause, 0, term.start())
            # "Accounts that post many AI-generated issues may be banned" is a rule.
            if some and not _PERSON_PENALTY.search(clause):
                continue
        # "We do not ask how you used AI, only that you say so"
        if category == OPTIONAL and after_all:
            continue
        # "We welcome feedback on our AI policy"
        if category in (ALLOWED, REVIEW) and _only_something_else(clause, item or 0):
            continue
        # "Tell us if you want to work on the AI engine"
        if category != BAN and kind != KIND_AGENTS and _IN_PRODUCT.search(clause):
            continue
        # "You must read the contributing guide", "make sure that the tests pass"
        if rule.id in ("review-understand", "review-first") and not _IS_REVIEWED_BY_AUTHOR.search(
            clause
        ):
            continue
        # "You are responsible for the API costs", "we take no responsibility for AI output"
        if rule.id == "review-responsible" and _answers_for_something_else(clause, hit.start()):
            continue
        # "All contributions are reviewed by a human" says what the project does.
        if (
            rule.id == "review-human-in-loop"
            and _IS_REVIEWED.search(clause)
            and not _AI_RE.search(clause)
        ):
            continue
        if category == BAN:
            if rule.id == "ban-forbids" and _NEGATED_BAN.search(clause):
                continue
            # "We do not accept sponsorship from AI vendors."
            if _MONEY.search(clause) and not _NAMES_CODE.search(clause):
                continue
            # "This section must be human-written": a field of a form.
            if (
                rule.id == "ban-human-only"
                and _FORM_FIELD.search(clause)
                and not _NAMES_CODE.search(clause)
            ):
                continue
            if rule.id == "ban-project-forbids" and hit.group("subject").lower() not in names:
                continue
            # "I confirm that I wrote it myself and that no AI tool was used" is the rule.
            stated = _NOT_A_RULE.search(clause)
            if stated and rule.id == "ban-attest-no-ai" and hit.start() < stated.start():
                stated = None
            if (
                question
                or _A_WISH.search(clause, 0, hit.end())
                or stated
                or _AI_OR_NOT.search(clause)
                or _EXCUSE.search(clause)
                or _IN_PRODUCT.search(clause)
            ):
                continue
            terms = list(_AI_RE.finditer(clause, hit.start(), hit.end()))
            # "our AI policy" names a document, but "a no-AI policy" is the rule.
            if terms and all(
                (
                    _something_else(clause, term)
                    # "If you cannot vouch for the safety of AI-generated code, do not submit it"
                    or (rule.id != "ban-if-then" and _done_with_ai(clause, term))
                )
                and not _NO_HYPHEN.search(clause, 0, term.start())
                for term in terms
            ):
                continue
            # "If you did not use AI, delete this section" states no rule, and "the commit
            # metadata does not contain Codex" is about credit.
            if rule.id == "ban-attest-no-ai" and (
                _IF_BEFORE.search(clause, 0, hit.start()) or _CREDIT_PLACE.search(clause)
            ):
                continue
            if rule.id == "ban-closed":
                # "Read [AI-assisted work], otherwise your PR will be closed" is a
                # penalty for not reading a section, not a ban on AI.
                if _PENALTY_FOR_ANOTHER_RULE.search(clause, hit.start(), hit.end()):
                    continue
                if _NAMES_A_SECTION.search(clause[max(0, hit.start() - 80) : hit.start()]):
                    continue
                # "Generative AI, including autonomous agents, will be rejected": the second
                # AI term is an example of the first.
                anchor = hit.start()
                earlier = _AI_RE.search(clause, 0, anchor)
                if earlier and _ENUMERATION.search(clause, earlier.end(), anchor):
                    anchor = earlier.start()
                category = _ban_or_conditional(clause[: hit.end()], anchor, hit.span())
                # "AI-assisted PRs that skip the template will be closed" closes them
                # for another reason. "... that nobody has reviewed" is a review rule.
                if category == DISCLOSURE and _missing(clause, 0, hit.end()) != DISCLOSURE:
                    rule_id = "disclose-not-hidden"
                if category == BAN:
                    category = _closed_unless(clause, hit.end())
            else:
                # Qualifiers are looked for around the AI term of this rule, which
                # need not be the first one: a list item is read after its lead-in.
                term = _AI_RE.search(clause, hit.start(), hit.end())
                anchor = term.start() if term else None
                judged = clause
                if "unread" in rule.pattern.groupindex and hit["unread"]:
                    # "AI patches are not reviewed": the maintainers refuse to look at them.
                    begin, end = hit.span("unread")
                    judged = clause[:begin].ljust(end) + clause[end:]
                if "without" in rule.pattern.groupindex and hit["without"]:
                    judged = _WITHOUT_AI.sub("with no ", clause)
                category = _ban_or_conditional(judged, anchor, hit.span())
                if category == CONDITIONAL and _AGENTS_ACT.match(clause):
                    category = NARROW
                if category == DISCLOSURE and _missing(clause) != DISCLOSURE:
                    rule_id = "disclose-not-hidden"
                # "If you cannot explain the AI code, do not submit it" bans only
                # some AI use. "If you used AI, do not submit" bans all.
                if rule.id == "ban-if-then" and category in (BAN, CONDITIONAL):
                    which = clause[hit.start() : hit.start("rule")]
                    if _condition(which) == DISCLOSURE:
                        category, rule_id = DISCLOSURE, "disclose-not-hidden"
                    elif category == BAN and _IF_QUALIFIED.search(which):
                        category = CONDITIONAL
                    elif category == BAN:
                        category = _condition(which) or BAN
            if (
                category in (DISCLOSURE, CONDITIONAL)
                and terms
                and _condition_before(clause, min(terms[0].start(), hit.start())) == NARROW
            ):
                category, rule_id = NARROW, rule.id
            if (
                category == BAN
                and rule.id in ("ban-if-then", "ban-closed")
                and _SECOND_CONDITION.search(clause, 0, hit.end())
            ):
                category = NARROW
            if category == BAN and rule.id != "ban-if-then":
                # "All code must be written by humans" names no AI term: the rule stands for it.
                named, after = terms[0].span() if terms else (hit.end(), hit.end())
                if rule.id == "ban-switch-off":
                    after = hit.end()
                # "We do not accept AI-generated pull requests that skip the template."
                category = (
                    _limited(clause, after, hit.end())
                    or _condition_before(clause, min(named, hit.start()))
                    or BAN
                )
                if category == DISCLOSURE:
                    rule_id = "disclose-not-hidden"
                elif category == BAN:
                    limited, about = _limit_in_front(clause, hit.start(), named)
                    if about == REVIEW:
                        category = CONDITIONAL
                    elif limited or _has_limit(clause, after, hit.end()):
                        category = NARROW
            if category == BAN and item is not None:
                # "It is not acceptable to use AI tools to:" and the item "submit
                # code you have not reviewed": the item says how far the ban goes.
                category = _ban_or_conditional(clause[item:])
                # When the lead-in names AI and the item names a use or a place,
                # the ban covers only that, unless the item is writing code itself.
                names_ai_first = hit.start() < item and (not terms or terms[0].start() < item)
                if category == BAN and names_ai_first and not _GENERAL_PURPOSE.match(clause, item):
                    category = CONDITIONAL
            # A general ban that also names a narrow use ("except translation") or
            # an exception is only shown: the clause bans and permits at once.
            if category in (BAN, NARROW) and _NARROW_USE.search(clause):
                continue
            if category == BAN and _EXCEPTION.search(clause, hit.start()):
                continue
        elif category == DISCLOSURE:
            if rule.id == "disclose-label" and _MAINTAINERS_ACT.search(clause):
                continue
            if rule.id == "disclose-pronoun" and _WE_WANT_TO.search(clause, 0, hit.start()):
                continue
            # "Have you read our AI policy?" asks about a document and not about AI use.
            if rule.id == "disclose-question" and _ASKS_ABOUT_A_TEXT.search(clause):
                continue
            # "Tell us what you think about AI tools", "label AI-generated samples with 1"
            if _NOT_THE_USE.search(clause) or _DATA_LABEL.search(clause):
                continue
            # "Pull requests written with AI must mention the issue they fix"
            if rule.id in _TELLING_RULES and _tells_something_else(clause, hit.start(), hit.end()):
                continue
            # "If a test is flaky, mention it": the pronoun stands for the test.
            if rule.id == "disclose-pronoun":
                verb = _PRONOUN_VERB.search(clause, hit.start(), hit.end())
                if verb and _stands_for_another(clause, verb):
                    continue
            # "If the issue is not labelled, AI pull requests are closed" is about the issue.
            if rule.id == "disclose-not-hidden" and _ISSUE_LABEL.search(clause):
                continue
            if _NOT_A_RULE.search(clause):
                continue
            if _NOT_REQUIRED.search(clause):
                category = OPTIONAL
            elif was_left_out and not after_all:
                # "Don't expect an answer if you do not disclose it": the telling comes after it.
                behind = max((part.stop for part in inside), default=0)
                if not all(part.of_others for part in inside) and not _NAMES_A_TELLING.search(
                    clause, behind, hit.end()
                ):
                    not_asked.append((OPTIONAL, rule_id))
                continue
            elif before and _only_wished(asked[before[-1].stop : hit.end()]):
                category = OPTIONAL
            else:
                refused = (
                    not after_all
                    and _TURNED_DOWN.search(clause, max(0, hit.start() - 40), hit.start())
                    and not _IN_A_CONDITION.search(clause, 0, hit.start())
                )
                copied = "attribution" in hit[0].lower() and _COPIED.search(clause)
                if refused or copied or _narrow_disclosure(asked):
                    category = NARROW
        elif category == REVIEW:
            # "The code has not yet been reviewed by a human" is a statement to
            # paste, not a rule.
            if (
                rule.id == "review-human-in-loop"
                and _NO_REVIEW_YET.search(clause)
                and not _RULE_WORD.search(clause)
            ):
                continue
            if _REVIEW_NOT_NEEDED.search(clause):
                continue
            # "Unreviewed AI code is not accepted" has matched as a ban on unreviewed work.
            if rule.id == "review-not-skipped" and any(c == CONDITIONAL for c, _rule_id in found):
                continue
            # "AI-generated comments must be reviewed" says nothing about code, and "you must be
            # able to answer questions about your bug report" neither.
            if (
                _about_ai_text(clause) or _ABOUT_A_REPORT.search(clause)
            ) and not _CODE_OBJECT.search(clause):
                category = NARROW
        elif category == ALLOWED:
            if question or _NARROW_USE.search(clause) or _ONE_PART.search(clause):
                continue
            # "You can use AI privately", "to debug your code"
            if _SIDE_USE.search(clause) and not _MAKES_CODE.search(clause):
                continue
            if _ELSEWHERE.search(clause) or _ONLY_FOR_TEXT.search(clause):
                continue
            if not _permits_ai_work(clause, hit, rule.id == "permit-not-banned"):
                continue
            named = [
                term for term in _AI_RE.finditer(clause, item or 0) if term.end() > hit.start()
            ]
            if named and all(_done_with_ai(clause, term) for term in named):
                continue
            condition = _permit_condition(clause, hit)
            negated = rule.id not in _PERMITS_WITH_A_NO and _NEGATION.search(
                clause, _negation_start(clause, hit.start()), hit.end()
            )
            # "No AI code is accepted here, only human work" permits nothing.
            if negated and (condition is None or condition[0] == MENTION):
                continue
            if condition is not None:
                category, rule_id = condition
        found.append((category, rule_id))
    # "We do not ask you to label it, but you must disclose it" asks for something after all.
    if not any(category == DISCLOSURE for category, _rule_id in found):
        found.extend(not_asked)
    return found


# "X is not something we ask about, and you may use AI": a "not" before a
# coordinated clause does not negate the permission after it.
_COORDINATION = re.compile(r",\s+(?:and|but|so|yet)\s+", re.IGNORECASE)


def _negation_start(clause: str, start: int) -> int:
    """Where to look for a negation of a permission that begins at ``start``."""
    window = max(0, start - 40)
    for coordination in _COORDINATION.finditer(clause, window, start):
        window = coordination.end()
    return window


# A file path or file name: ".claude/skills/x.md", "CLAUDE.md", "docs/AI_POLICY.md".
_PATH = re.compile(
    r"(?<!\S)\.[\w-]+/[\w./-]*|(?<!\S)[\w~-]+(?:/[\w.~-]+){2,}/?"
    r"|\b[\w./-]*[\w-]\.(?:md|markdown|txt|rst|json|ya?ml|toml|py|js|ts|sh|cfg|ini)\b",
    re.IGNORECASE,
)


# "under src/crypto/", "to Cargo.lock": one place in the code, so the rules read "that folder".
_PLACE_IN_CODE = re.compile(
    r"\b(?P<where>(?:in|inside|within|under|to|on|for|of|touch(?:es|ing)?|edit(?:s|ing)?)\s+(?:the\s+)?"
    r"(?:(?:files?|code|anything|everything|changes?)\s+(?:in|under|inside|within|of)\s+)?)"
    r"(?P<path>(?:[\w.-]+/)+(?=[\s.,;:)]|$)|[\w./-]*[\w-]\.(?:py|rs|go|js|ts|c|h|cc|cpp|java|lock|toml"
    r"|ya?ml|json|cfg|ini|sh|md|markdown|rst|txt)\b)",
    re.IGNORECASE,
)
# "as explained in AI_POLICY.md" names a document and not a place in the code.
_CITES = re.compile(
    r"\b(?:see|read|seen|explain\w*|describ\w+|stat(?:e|ed|es)|details?|cover(?:ed|s)|document\w*"
    r"|list(?:ed|s)?|defin\w+|outlin\w+|found|rules?|polic(?:y|ies)|guidelines?|guidance|section|says?"
    r"|said|per|follow\w*|according|refer\w*|link\w*|set\s+out|written|noted?|laid\s+out|more|add"
    r"|include|put|mention\w*|disclos\w+|record\w*|your\s+\w+|yourself)\s*$",
    re.IGNORECASE,
)


def _place_named(match: re.Match[str]) -> str:
    if _CITES.search(match.string, max(0, match.start() - 40), match.start()):
        return match[0]
    return f"{match['where']}that {'folder' if match['path'].endswith('/') else 'file'}"


def _tool_named(match: re.Match[str]) -> str:
    """What the rules read for the name of a tool that is also an ordinary word."""
    if "Devin" in match[0] and not _CODE_OBJECT.search(match.string):
        # "The logo was made by Devin."
        return match[0]
    return f"{match['front']}an AI tool" if match["front"] else "AI"


# "Will be automatically closed", "auto-closed": how it is closed, not how the work was made.
_CLOSED_BY_A_BOT = re.compile(
    r"(?<!not )(?<!n't )(?<!never )(?<!not be )(?<!never be )\b(?:automatically\s+|auto-?)"
    r"(?=(?:clos|reject|declin|refus|revert|remov|delet|block|bann|discard|ignor|lock)(?:e|ed|es|ing)?\b)",
    re.IGNORECASE,
)
# Hedges with "and" or "so" in them, which would otherwise start another statement.
_NOW_AND_THEN = re.compile(
    r"\b(?:(?:every\s+)?now\s+and\s+(?:then|again)|once\s+in\s+a\s+while|every\s+so\s+often"
    r"|here\s+and\s+there)\b",
    re.IGNORECASE,
)
_BY_AND_LARGE = re.compile(r"\b(?:by\s+and\s+large|more\s+often\s+than\s+not)\b", re.IGNORECASE)
# "They are in general allowed", and not "AI tools are in general use".
_IN_GENERAL = re.compile(
    r"\b(is|are|be)\s+(?:in\s+general|generally\s+speaking|as\s+a\s+(?:general\s+)?rule)"
    r"(?=\s+(?:(?:not|never|very|quite|perfectly)\s+)?"
    r"(?:\w+ed|(?:un)?welcome|forbidden|fine|ok(?:ay)?|(?:un)?acceptable)\b)",
    re.IGNORECASE,
)
_IN_PART = r"(?:partly|partially|in\s+part)"
_IN_FULL = r"(?:fully|wholly|entirely|completely|in\s+(?:whole|full|its\s+entirety))"
# "Partly or fully" is all of it, and "partly because" gives a reason for all of it.
_ALL_OF_IT = re.compile(
    rf"\b(?:{_IN_PART}\s+or\s+{_IN_FULL}|{_IN_FULL}\s+or\s+{_IN_PART})\b"
    rf"|\b(?:{_IN_PART}|mainly|mostly|largely|chiefly|primarily|probably)\s+(?=(?:because|due\s+to|since|owing\s+to)\b)",
    re.IGNORECASE,
)
# "They are, as a rule, closed" is "they are as a rule closed".
_SET_OFF = re.compile(
    r"\b(is|are|was|were|be|will|would|do|does|not|can|may|must|should)\s*,\s*"
    rf"({_AS_A_RULE}|{_SOME_OF_THE_TIME})\s*,(?=\s*\w)",
    re.IGNORECASE,
)
# "AI pull requests are closed without review" says how they are closed. It is no rule about
# a review that the contributor left out, unlike "rejected without human review".
_CLOSED_WITHOUT = re.compile(
    r"\b(?P<closed>(?:clos|reject|remov|declin|delet|refus|ignor|discard|lock|revert|block|bann?)(?:e|es|ed|ing|s)?"
    r"(?:\s+(?:it|them|immediately|outright|quickly|promptly|on\s+sight|right\s+away|(?:the|your|such)\s+\w+))?)"
    r"\s*,?\s+without\s+(?:(?:any|an?|further|prior|much|detailed|extensive|additional|more|giving|even|asking|us"
    r"|full|proper)\s+){0,3}(?:review(?:ing)?|reading|look(?:ing)?|comments?|commenting|discussion|explanation"
    r"|warning|notice|feedback|response|reply|merging|questions?|reasons?)\b(?:\s+(?:at\s+)?(?:it|them)\b)?"
    # "We close AI pull requests without reading them", not "code sent without reading it"
    r"|(?P<we>\b(?:we|I|maintainers)\s+(?:(?:will|may|just|simply|always|often)\s+){0,2}(?:close|reject|delete"
    r"|remove|decline|discard"
    r"|ignore)\s+(?:[\w'’/-]+\s+){1,7}?)(?<!ed )(?<!sent )(?<!written )(?<!made )without\s+"
    r"(?:even\s+)?(?:review|read|look)ing(?:\s+(?:at|through))?\s+(?:it|them)\b",
    re.IGNORECASE,
)


_NO_APOSTROPHE = re.compile(
    r"\b(do|does|did|is|are|was|were|should|would|could|have|has|wo|ca)nt\b", re.IGNORECASE
)


# "No matter which tool you use" denies nothing. It is read as "regardless of the tool you use".
_NO_MATTER = re.compile(
    r"\bno\s+matter\s+(?:(?:which|what)\b(?:(?P<thing>\s+(?=\w))|(?P<all>))|(?=(?:how|who|whether|where|if)\b))",
    re.IGNORECASE,
)


# "Under no circumstances may you submit AI code", "in no case do we accept it", "at no time may AI
# code be submitted". They are read as "you must not submit", "we do not accept", "must not be".
_NO_CIRCUMSTANCE = re.compile(
    r"\b(?:under\s+no\s+(?:circumstances?|conditions?)|at\s+no\s+(?:time|point)|in\s+no\s+(?:case|event)"
    r"|on\s+no\s+account)\s+(?:(?P<aux>may|can|should|must|will|shall|do|does)\s+(?P<who>you|we|I|they|anyone"
    r"|contributors?|authors?|(?:the\s+)?maintainers?)\b"
    r"|(?:may|can|should|must|will|shall|is|are)\s+(?P<thing>[^.;,!?]{1,80}?)\s+be\b)",
    re.IGNORECASE,
)


# "Contrary to what you may have read, we do not ban AI": what counts comes after the comma.
_CONTRARY_TO = re.compile(
    r"^\W*(?:but\s+)?contrary\s+to\s+[^.;,]{1,100},\s+(?=(?:we|I|the|this|our|you|there|AI)\b)",
    re.IGNORECASE,
)
# "We take neither AI-generated nor AI-assisted work" says "no AI-generated or AI-assisted work".
_NEITHER_NOR = re.compile(
    r"(?<!encourage )(?<!recommend )(?<!require )(?<!support )(?<!endorse )(?<!promote )"
    rf"\bneither\s+(?=(?:(?!nor\b)[\w'’-]+\s+){{0,3}}?{_AI})(?P<one>[^.;:,]{{1,80}}?),?\s+nor\s+"
    # "we neither ban AI tools nor require disclosure" joins two verbs
    r"(?!(?:\w+ly\s+)?(?:require|ask|expect|need|demand|insist|mandate)s?\b)",
    re.IGNORECASE,
)


def _uninverted(match: re.Match[str]) -> str:
    if match["thing"] is not None:
        return f"{match['thing']} must not be"
    ruler = match["who"].lower().split()[-1] in ("we", "i", "maintainer", "maintainers")
    return f"{match['who']} {'do' if ruler else 'must'} not"


def _regardless(match: re.Match[str]) -> str:
    if match["all"] is not None:
        return "regardless"
    return "regardless of the " if match["thing"] else "regardless of "


# "You do not have to stay away from AI tools", "there is no need to avoid them": a duty that does
# not exist limits nothing.
_ANYONE = (
    r"(?:you|anyone|anybody|people|them|everyone"
    r"|(?:(?:our|the|all|any|every|other|outside|external)\s+){0,2}(?:contributors?|authors?|submitters?))"
)
_NO_DUTY = (
    rf"(?:\b(?P<who>{_ANYONE}|we|I|they)\s+(?:(?:really|certainly|also|still)\s+)?"
    r"|\b(?:there|it)(?:\s+(?:\w+ly\s+)?is|['’]s)\s+(?:\w+ly\s+)?)?"
    r"(?:(?:(?:do|does|will|did)\s+not|(?:do|does|wo|did)n['’]t|never)\s+(?:\w+ly\s+)?"
    rf"(?:(?:have|need)\s+to|(?:ask|require|expect|want|tell|force|oblige|need)\s+{_ANYONE}\s+to)"
    r"|\bneed(?:\s+not|n['’]t)|\bno\s+longer\s+(?:has|have|needs?)\s+to"
    r"|(?:(?:see|have|is|are)\s+)?(?:(?:not|n['’]t)\s+any|\bno|\bunder\s+no)\s+(?:\w+\s+)?(?:need|reason|obligation|requirement"
    rf"|rule|duty|pressure)\s+(?:for\s+{_ANYONE}\s+)?to"
    r"|(?:(?:is|are|will\s+be)\s+)?(?:\bnot|\bnever|\bno\s+longer|(?:is|are)n['’]t)\s+(?:\w+ly\s+)?(?:necessary|required|needed|mandatory"
    rf"|expected|asked|obliged|obligated|told|forced|supposed)\s+(?:for\s+{_ANYONE}\s+)?to"
    r"|\b(?:nobody|no\s+one)\s+(?:here\s+)?(?:(?:has|needs|will\s+have|is\s+(?:required|asked|expected|obliged|forced|told))\s+to"
    rf"|(?:will\s+)?(?:asks?|requires?|expects?|wants?|tells?|forces?)\s+{_ANYONE}\s+to))"
)
_THE_USE = (
    r"(?:(?:using|the\s+use\s+of|use\s+of|working\s+with|an?|all|any|every|such|these|those|your|generative"
    r"|modern|other|external)\s+){0,3}"
)
_NO_DUTY_TO_AVOID = re.compile(
    rf"{_NO_DUTY}\s+(?:\w+ly\s+)?(?:(?:avoid|shun|stop|quit|(?:refrain|abstain)\s+from"
    r"|(?:stay|steer|keep)\s+(?:well\s+)?(?:clear\s+of|away\s+from))"
    rf"\s+{_THE_USE}(?={_AI})"
    rf"|(?:keep|leave)\s+(?P<what>{_THE_USE}{_AI}(?:\s+tools?)?)\s+(?:out\s+of|away\s+from)\b)",
    re.IGNORECASE,
)


# "Nobody will penalize you for using AI tools." Not being banned for it is less than that: the
# pull request can still be closed.
_NO_PENALTY = re.compile(
    rf"(?:\b(?:nobody|no\s+one)\s+(?:here\s+)?(?:will|would|is\s+going\s+to)\s+(?:penali[sz]e|punish)\s+{_ANYONE}"
    r"|\b(?:we|I|maintainers)\s+(?:(?:will|would|do)\s+not|(?:wo|do)n['’]t|never)\s+(?:ever\s+)?(?:penali[sz]e|punish)"
    rf"\s+{_ANYONE}|\b(?P<who>{_ANYONE})\s+(?:(?:(?:will|would)\s+not|won['’]t|will\s+never)\s+be|(?:are|is)\s+(?:not|never))"
    r"\s+(?:penali[sz]ed|punished)|\b(?:nobody|no\s+one)\s+(?:here\s+)?(?:will\s+be|is|gets)\s+(?:penali[sz]ed|punished))"
    rf"\s+for\s+{_THE_USE}(?={_AI})",
    re.IGNORECASE,
)


# "We do not ask you to avoid AI", "there is no need to", "nobody has to", "we see no reason to".
_DUTY_OF_ANYONE = re.compile(
    rf"\b(?:(?:ask|require|expect|want|tell|force|oblige|need)s?|for)\s+{_ANYONE}\s+to\b"
    r"|^\W*(?:there|it|nobody|no\s+one)\b|\b(?:we|I)\s+see\b|\b(?:rule|requirement)\b",
    re.IGNORECASE,
)
# "do not have to", "need not", "are not required to" follow the name of whoever has no such duty.
_FOLLOWS_A_SUBJECT = re.compile(
    r"\W*(?:do|does|did|will|wo|never|need|no\s+longer\s+(?:has|have|needs?)|see|have|is|are)(?:n['’]t)?\b",
    re.IGNORECASE,
)
# A word that picks some of the contributors: "trusted", "returning", "most".
_SOME_OF_THEM = re.compile(
    r"(?<![\w'’-])(?!(?:and|or|but|so|yet|that|also|then|now|here|\w+ly|each|both|if|when|since|because|as"
    r"|where|while|although|though|for)\b)[\w'’-]+[\"'’`*_)\]]*\s+$",
    re.IGNORECASE,
)


def _of_some(match: re.Match[str]) -> bool:
    """True for "trusted contributors" and "we", who are not everybody who contributes."""
    who = match["who"].lower()
    if who in ("we", "i", "they"):
        return True
    return who not in ("you", "anyone", "anybody", "everyone") and bool(
        _SOME_OF_THEM.search(match.string, 0, match.start())
    )


def _not_limited(match: re.Match[str]) -> str:
    """What a duty that does not exist permits, and whom.

    "Maintainers do not have to avoid AI tools" says no more than "maintainers may use AI tools".
    """
    what = match["what"] + " in" if match["what"] else ""
    if not _DUTY_OF_ANYONE.search(match[0]):
        if match["who"] is None and _FOLLOWS_A_SUBJECT.match(match[0]):
            return f"may use {what}"
        if match["who"] is not None and _of_some(match):
            return f"{match['who']} use {what}"
    return f"we do not restrict the use of {what}"


def _not_punished(match: re.Match[str]) -> str:
    if match["who"] and _of_some(match):
        return f"{match['who']} use "
    return "we do not restrict the use of "


def _plain(text: str) -> str:
    """A sentence as the rules read it.

    Links and file paths are taken out, scare quotes removed, and "AI" is written for
    the name of a tool that is also an ordinary word.
    """
    text = _PLACE_IN_CODE.sub(_place_named, _URL.sub(" ", text))
    text = _NO_APOSTROPHE.sub(r"\1n't", text)
    text = _FAQ_LABEL.sub("", _SCARE_QUOTES.sub(r"\1", _PATH.sub(" ", text)))
    text = _BY_AND_LARGE.sub("mostly", _NOW_AND_THEN.sub("occasionally", text))
    text = _SET_OFF.sub(r"\1 \2", _CLOSED_BY_A_BOT.sub("", _ALL_OF_IT.sub("", text)))
    text = _IN_GENERAL.sub(r"\1 generally", text)
    text = _CLOSED_WITHOUT.sub(lambda m: m["closed"] or m["we"].rstrip(), text)
    text = _TOOL_BY_NAME.sub(_tool_named, text)
    text = _CITATION.sub("", _NO_MATTER.sub(_regardless, text))
    text = _NO_CIRCUMSTANCE.sub(_uninverted, text)
    text = _NEITHER_NOR.sub(r"no \g<one> or ", _CONTRARY_TO.sub("", text))
    text = _NO_PENALTY.sub(_not_punished, text)
    text = _NO_DUTY_TO_AVOID.sub(_not_limited, text)
    text = _BRACKETED.sub(
        lambda m: f", {m['text']}{m['end'] if m['end'] is not None else ','}", text
    )
    text = _DASHED.sub(", ", text)
    said = _LABEL_ANSWER.match(text)
    if said is None:
        return text
    # "ChatGPT: no." says that ChatGPT is not allowed.
    return f"{said['what']} {'is not' if said['no'] else 'is'} allowed."


# "Development guide for AI agents", "Coding assistant instructions": a heading of
# an agent file that names who the file is for. It does not make each sentence
# under it a rule about AI use.
_READERS_HEADING = re.compile(
    r"\b(?:for|to)\s+(?:all\s+|the\s+)?(?:\w+\s+){0,2}?(?:(?:AI|LLM|coding|autonomous)\s+)*"
    r"(?:agents?|assistants?|models?|LLMs?|AI|bots?)\b"
    r"|\b(?:AI|LLM|coding)\s+(?:coding\s+)?(?:agents?|assistants?)\s+(?:guide\w*|instructions?|notes?"
    r"|rules|context|handbook|onboarding|readme|setup|config\w*)\b",
    re.IGNORECASE,
)
# In a file or section about AI as a writing tool, "the tool", "these models" and
# "generated code" stand for the AI tool and AI-generated code.
_TOPIC_REFERENCE = re.compile(
    r"(?:(?<=\bthe )|(?<=\bthis )|(?<=\bthese )|(?<=\bthose )|(?<=\bsuch )|(?<=\bthat )"
    r"|(?<=\ba )|(?<=\ban )|(?<=\bany )|(?<=\byour )|(?<=\btheir )|(?<=\bsame )|(?<=\bwhich )"
    r"|(?<=\bwhat )"
    r"|(?<=generation ))(?=(?:tools?|models?|generators?)\b)"
    r"|\b(?=tool\s+(?:use|usage|output|involvement|assistance)\b)"
    r"|(?<![\w-])(?=model\s+(?:output|outputs|suggestions?|completions?|responses?)\b)"
    r"|(?<![\w-])(?=generated\s+(?:code|content|work|output|text|patch\w*|changes?|contributions?"
    r"|snippets?|material|parts?|sections?)\b)",
    re.IGNORECASE,
)
# Elsewhere, "such tools" or "these models" right after a sentence about AI tools.
_ANAPHORA = re.compile(
    r"(?:(?<=\bsuch )|(?<=\bsuch a )|(?<=\bsuch an )|(?<=\bthese )|(?<=\bthose )|(?<=\bthis )"
    r"|(?<=\bthat )|(?<=\bsame )|(?<=\bsaid ))(?=(?:tools?|models?|systems?|services?|bots?"
    r"|programs?|generators?)\b)"
    # "For docs written with ChatGPT, disclose the tool you used."
    r"|(?<=\bthe )(?=(?:tools?|models?|assistants?|bots?)\s+(?:that\s+|which\s+)?(?:(?:you|they)"
    r"\s+(?:have\s+|had\s+)?|(?:was|were|is|are)\s+)used\b)",
    re.IGNORECASE,
)


_USED_ONE = re.compile(
    r"\b(?P<front>(?:if|when|whenever|once|in\s+case)\s+(?:you|contributors?|authors?|someone|anyone|they|people)\s+(?:(?:have|has|had"
    r"|did|do|ever|also|still|already|decide\s+to|choose\s+to|chose\s+to|plan\s+to|want\s+to)\s+){0,2}"
    r"(?:use[sd]?|tried|try|rel(?:y|ied)\s+on|employ(?:ed)?))\s+(?:one|any|them|it|these|those|some|either)"
    r"(?=\s*(?:$|[.,;:)]|(?:for|in|to|on|at|when|while|with|as|or|and)\b))",
    re.IGNORECASE,
)


def _refer(plain: str, topic: bool, after_ai: bool) -> str:
    """Write "AI" into references that stand for an AI tool, so the rules can read them."""
    if topic or after_ai:
        # "If you used one, let us know"
        plain = _USED_ONE.sub(r"\g<front> AI", plain)
    pattern = _TOPIC_REFERENCE if topic else _ANAPHORA if after_ai else None
    if pattern is None:
        # "Whether a person or an assistant wrote it, you may use such tools": the
        # reference comes after the AI term in the same sentence.
        term = _AI_RE.search(plain)
        if term is None:
            return plain
        return _ANAPHORA.sub(lambda m: "AI " if m.start() >= term.end() else "", plain)
    return pattern.sub(
        lambda m: "AI-" if m.string[m.start() : m.start() + 9].lower() == "generated" else "AI ",
        plain,
    )


# "Put [AI] at the start of the title", "add the `ai-assisted` label": a tag that names AI,
# for the title or a label of a contribution.
_AI_TAG = (
    rf"[\[`'\"“‘](?:{_AI})"
    r"(?:[- ](?:assisted|generated|written|made|authored|used|aided|help(?:ed)?))?[\]`'\"”’]"
)
_AI_TAG_ON_WORK = re.compile(
    rf"{_AI_TAG}[^.;]{{0,60}}?\b(?:titles?|subject\s+lines?|labels?|prefix(?:es)?)\b"
    rf"|\b(?:titles?|subject\s+lines?|labels?|prefix(?:es)?)\b[^.;]{{0,60}}?{_AI_TAG}",
    re.IGNORECASE,
)


# Work made with AI or the use of AI. The bare word also names a part of a program.
_AI_IN_USE = re.compile(
    rf"{_AI}[- ](?:generated|written|assisted|authored|produced|created|made|tools?|tooling"
    r"|assistants?|assistance|usage|use|coding|output|slop)\b"
    rf"|\b(?:(?:use|usage|help)\s+of|using)\s+(?:any\s+|an?\s+)?{_AI}",
    re.IGNORECASE,
)
_THE_WORD_AI = re.compile(r"A\.?I\.?s?", re.IGNORECASE)


def _speaks_of_ai_work(sentences: list[Sentence]) -> bool:
    """Whether a file called only "AI.md" is about contributions that are made with AI.

    It is when it names an AI tool or work made with AI, and speaks of contributing.
    """
    texts = [_plain(sentence.text) for sentence in sentences]
    return any(_CONTRIBUTING_TALK.search(text) for text in texts) and any(
        not (_PRODUCT_TALK.search(text) or _IN_PRODUCT.search(text))
        and (
            _AI_IN_USE.search(text)
            or any(not _THE_WORD_AI.fullmatch(term.group()) for term in _AI_RE.finditer(text))
        )
        for text in texts
    )


# A heading about playing a game. Below it "No AI" may be about the computer player.
_GAME_HEADING = re.compile(
    r"\b(?:game\s*(?:play|modes?|rules?|settings?|types?|options?|setup|balance)"
    r"|match(?:es|making|\s+(?:settings?|rules?|types?|options?|setup))"
    r"|skirmish\w*|multi-?player|single-?player|co-?op|pv[pe]|maps?|mapping|scenarios?|missions?"
    r"|campaigns?|levels?|balanc(?:e|ing)|difficulty|opponents?|enem(?:y|ies)|factions?"
    r"|units?(?!\s+test)|battles?|combat|tournaments?|ladders?|lobb(?:y|ies)|players?)\b",
    re.IGNORECASE,
)


def _maybe_a_computer_player(plain: str, heading: str, lead: str) -> bool:
    """True for a bare "No AI" or "AI: off" under a heading or a line about a game."""
    here = f"{heading.rsplit(' > ', 1)[-1]} {lead}"
    return (
        bool(_GAME_HEADING.search(here))
        and not (_AUTHORING.search(f"{heading} {lead}") or _AUTHORING.search(plain))
        and not _CONTRIBUTING_TALK.search(plain)
        and all(_THE_WORD_AI.fullmatch(term.group()) for term in _AI_RE.finditer(plain))
    )


def _in_context(plain: str, heading: str, dedicated: bool, kind: str) -> bool:
    """True when the sentence, its heading or its file is about AI as a writing tool."""
    return (
        dedicated
        or bool(_AI_TAG_ON_WORK.search(plain) and _contribution_place(plain))
        or bool(_AUTHORING.search(plain))
        or bool(_AUTHORING.search(heading))
        or _bare_rule(plain)
        or bool(_UNDISCLOSED.search(plain) and _AI_RE.search(plain))
        or bool(_POLICY_TALK.search(plain))
        or bool(_AI_ITSELF.search(plain) and _WHO_OR_WHAT.search(plain))
        or (kind != KIND_AGENTS and _contribution_talk(plain))
    )


# In a pull request template, a section about AI use is a form field: "AI usage",
# "Use of AI", "Did you use AI to write this?".
_TEMPLATE_AI_HEADING = re.compile(
    rf"{_AI}\s+(?:usage|use|used|assistance|involvement|tools?\s+used)\b"
    rf"|\b(?:which|what)\s+(?:\w+\s+)?{_AI}[^?]{{0,60}}?\bused?\b[^?]{{0,40}}\?"
    rf"|\b(?:use|usage)\s+of\s+(?:\w+\s+)?{_AI}"
    rf"|\b(?:did|have|has|were|was)\s+(?:you|any|an?|the|this)\b[^?]{{0,40}}?{_AI}[^?]{{0,80}}\?",
    re.IGNORECASE,
)
# What a pull request template or agent file asks for in a section headed "AI
# disclosure": "describe the tools", "REQUIRED", "fill in this section".
_SECTION_ASK = re.compile(
    r"\b(?:required|must|mandatory|describe|list|explain|specify|document|detail|mention|state"
    r"|tell us|let us know|fill\s+(?:in|out)|complete|provide|include|add|disclose|declare"
    r"|indicate|answer"
    # How to fill in the section: "keep the lines that apply", not "check our policy".
    r"|(?:keep|delete|remove|edit|select|choose|pick|tick|check|mark|enter)\b[^.;]{0,60}?"
    r"\b(?:lines?|items?|options?|lists?|box(?:es)?|appl(?:y|ies|icable)|below|one|entr(?:y|ies)"
    r"|levels?))\b",
    re.IGNORECASE,
)


def _section_categories(
    sentence: Sentence, plain: str, kind: str, found: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """A request in a template or agent-file section headed "AI disclosure".

    The section is the disclosure rule: whatever it asks for, the answer
    discloses AI use. A section marked optional is an optional disclosure.
    """
    if kind not in (KIND_PR_TEMPLATE, KIND_AGENTS):
        return []
    if any(category in (DISCLOSURE, OPTIONAL) for category, _rule_id in found):
        return []
    if not (
        _DISCLOSURE_HEADING.search(sentence.heading)
        or (kind == KIND_PR_TEMPLATE and _TEMPLATE_AI_HEADING.search(sentence.heading))
    ):
        return []
    if not (_SECTION_ASK.search(plain) or _SECTION_ASK.search(sentence.heading)):
        return []
    optional = _is_optional(plain) or _is_optional(sentence.heading)
    return [(OPTIONAL if optional else DISCLOSURE, "disclose-section")]


# ------------------------------------------------------- questions and answers

# A short answer to a question about AI use is read as the statement it makes:
# "Can I use Copilot? Yes, if you review the output." says "you can use Copilot,
# if you review the output", and "AI-written patches? Not here." says
# "AI-written patches are not allowed". "Q:" and "A:" labels are dropped.
_FAQ_LABEL = re.compile(r"^\W*(?:Q|A|Question|Answer)\s*[:.)]\s+", re.IGNORECASE)
_SHORT_END = r"(?=\s*(?:[,.!:;—–-]|$))"
_YES = re.compile(
    r"^(?:(?:(?:yes,?\s+)?(?:you|we|they|it|that)\s+(?:can|may|do|does|should|must|will|is|are|have\s+to)"
    r"|yes|yeah|yep|yup|sure|ok(?:ay)?|fine|absolutely|certainly|definitely|of\s+course"
    r"|no\s+(?:problem|worries|objections?)"
    rf"|generally,?\s+yes|always|gladly|with\s+pleasure){_SHORT_END}"
    r"|by\s+all\s+means|go\s+(?:right\s+)?ahead|go\s+for\s+it|why\s+not|please\s+do(?!\s+not)|feel\s+free"
    r"|(?:that|it)(?:'s|’s|\s+is)\s+fine)[\s,.!:;—–-]*",
    re.IGNORECASE,
)
_NO = re.compile(
    r"^(?:(?:(?:no,?\s+)?(?:you|we|they|it|that)\s+(?:(?:can|do|does|is|are|should|must|may|will|need)\s*"
    r"(?:not|n['’]t)|cannot|can['’]t|won['’]t)"
    r"|no(?:,?\s+(?:thanks|thank\s+you))?|nope|nah|never|absolutely\s+not|definitely\s+not"
    r"|certainly\s+not|not\s+at\s+all|not\s+really"
    rf"|sorry,?\s+no|please\s+(?:don't|do\s+not)){_SHORT_END}"
    r"|not\s+(?:here|in\s+this\s+(?:project|repo\w*|codebase)))[\s,.!:;—–-]*",
    re.IGNORECASE,
)
# "Only if you disclose it": a yes with a condition.
_ONLY_IF = re.compile(
    r"^(?:only\s+(?:if|when|after|with)|as\s+long\s+as|so\s+long\s+as|provided)\b", re.IGNORECASE
)
# "Did you use AI? Describe how." A question about the change, then a request.
_ASKS_IF_USED = re.compile(
    r"^(?:[\w ]{1,20}[:,]\s+)?(?:did|have|has|had|were|was)\s+"
    rf"(?:you|your|any|an?|the|this|some|there|parts?|all|{_AI})(?!\w)[^?]{{0,80}}?"
    r"\b(?:use[sd]?|using|involved|help\w*|assist\w*|generat\w*|writ\w*|wrote|produc\w*"
    r"|creat\w*)\b",
    re.IGNORECASE,
)
_IF_SO = re.compile(
    r"^(?:(?:if\s+(?:so|yes|you\s+did|it\s+did|they\s+(?:were|did)|it\s+was|one\s+was)|in\s+that\s+case"
    r"|then)\b[\s,:]*)+",
    re.IGNORECASE,
)
_AUXILIARY = (
    r"can|could|may|might|must|should|shall|will|would|do|does|did|is|are|am|was|were|has|have|had"
)
# A yes-no question: its auxiliary, its subject and the rest.
_INVERTED = re.compile(
    r"^(?P<aux>can|could|may|might|must|should|shall|will|would|do|does|is|are|am)\s+"
    r"(?P<subject>(?:I|we|you|one|it|they|contributors?|people|anyone|maintainers)(?=\s)"
    r"|(?:the|this|our)\s+(?:project|maintainers|repo\w*|team)(?=\s)"
    r"|[^?]{1,80}?(?=\s+(?:be|get|need|use|have|go|count|require|open|submit|send|write"
    r"|contribute|generate|create|make|produce|file|post|help|assist|allowed|accepted|welcome[d]?"
    r"|permitted|okay|ok|fine|acceptable|banned|forbidden|prohibited|required|needed|necessary"
    r"|mandatory|closed|rejected|merged)\b))\s+(?P<rest>[^?]{1,400})$",
    re.IGNORECASE,
)
_STARTS_WITH_AUXILIARY = re.compile(rf"^(?:{_AUXILIARY})\b", re.IGNORECASE)
_WH_QUESTION = re.compile(r"^(?:why|how|what|which|where|when|who|whom|whose)\b", re.IGNORECASE)
_WHAT_ABOUT = re.compile(r"^(?:(?:and|so|but)\s+)?(?:what|how)\s+about\s+", re.IGNORECASE)
# "What if I used AI? Then say so." says "if you used AI, say so".
_WHAT_IF = re.compile(
    r"^(?:(?:and|so|but)\s+)?what\s+(?:happens\s+)?(?P<if>(?:if|when)\s+[^?]{1,200})$",
    re.IGNORECASE,
)
_FIRST_PERSON = ((r"\b(?:I'm|I\s+am)\b", "you are"), (r"\bI\b", "you"), (r"\bmy\b", "your"))
# "Do you accept AI-written PRs?" asks the project, so the answer is "we ...".
_PROJECT_VERB = re.compile(
    r"(?:accept|allow|merge|take|welcome|want|permit|review|consider)\b", re.IGNORECASE
)
# "Do I need to disclose it? No." The answer says that disclosure is not needed.
_DISCLOSE_ASK = re.compile(
    r"^(?:(?:need|have)\s+to\s+)?(?:disclos|declar|label|mark|flag|mention|tell|state|note"
    r"|credit|attribut)\w*\b",
    re.IGNORECASE,
)
_NOT_AUXILIARY = {
    "can": "cannot",
    "could": "could not",
    "may": "may not",
    "might": "might not",
    "must": "must not",
    "should": "should not",
    "shall": "shall not",
    "will": "will not",
    "would": "would not",
    "do": "do not",
    "does": "does not",
    "is": "is not",
    "are": "are not",
}


# The question is the contributor's and the statement is the project's.
_OTHER_SIDE = {
    "you": "us",
    "your": "our",
    "i": "you",
    "me": "you",
    "my": "your",
    "myself": "yourself",
}
_WHO_IS_WHO = re.compile(r"\b(?:you|your|I|me|my|myself)\b", re.IGNORECASE)


def _answer(question: str, answer: str) -> str | None:
    """The statement that a short answer to a question about AI use makes, if any."""
    asked = _FAQ_LABEL.sub("", question).strip().rstrip("?").strip()
    said = _FAQ_LABEL.sub("", answer).strip()
    if _ASKS_IF_USED.match(asked) and _AI_RE.search(asked):
        if _YES.match(said) or _NO.match(said):
            return None
        said = _IF_SO.sub("", said)
        return f"If you used AI, {said[:1].lower()}{said[1:]}"
    supposed = _WHAT_IF.match(asked)
    if supposed:
        if _YES.match(said) or _NO.match(said):
            return None
        condition = supposed["if"]
        for mine, yours in _FIRST_PERSON:
            condition = re.sub(mine, yours, condition)
        said = _IF_SO.sub("", said)
        return f"{condition}, {said[:1].lower()}{said[1:]}"
    yes, no = _YES.match(said), _NO.match(said)
    if yes or no:
        rest = said[(yes or no).end() :].strip()
    elif _ONLY_IF.match(said):
        rest = said
    else:
        return None
    asked = _WHAT_ABOUT.sub("", asked)
    if _WH_QUESTION.match(asked):
        return None
    inverted = _INVERTED.match(asked)
    if inverted:
        aux, subject, predicate = inverted["aux"].lower(), inverted["subject"], inverted["rest"]
        if subject.lower() in ("i", "one"):
            # "Do I have to tell you about it?" says "you have to tell us about it".
            subject, aux = "you", "are" if aux == "am" else aux
            predicate = _WHO_IS_WHO.sub(lambda m: _OTHER_SIDE[m[0].lower()], predicate)
        elif subject.lower() == "you" and _PROJECT_VERB.match(predicate):
            subject = "we"
        if (
            no
            and aux in ("should", "must", "shall", "do", "does")
            and _DISCLOSE_ASK.match(predicate)
        ):
            predicate = re.sub(r"^(?:need|have)\s+to\s+", "", predicate, flags=re.IGNORECASE)
            statement = f"{subject} do not need to {predicate}"
        else:
            verb = _NOT_AUXILIARY[aux] if no else "" if aux == "do" else aux
            statement = " ".join(f"{subject} {verb} {predicate}".split())
    elif _STARTS_WITH_AUXILIARY.match(asked):
        return None
    else:
        # "Generative tools? Sure." The question is the subject.
        statement = f"{asked} {'are not' if no else 'are'} allowed"
    return f"{statement}, {rest}" if rest else f"{statement}."


# "Say in the pull request that an agent wrote the change", "name the model you ran on": in a file
# for coding agents, "an agent" and "the model" are the AI tool where the sentence asks to tell.
_AGENT_TELLS = re.compile(
    r"\b(?:say|says|state[sd]?|mention\w*|name|indicate\w*|note|disclos\w+|declar\w+|mark|label|identify)\b"
    r"[^.;]{0,100}?\b(?:agent|model)\b",
    re.IGNORECASE,
)
_AGENT_AS_AUTHOR = re.compile(
    r"\b(?:(?:an?|the)\s+(?:coding\s+)?agent\b(?=\s+(?:wrote|made|created|generated|opened|authored|produced|prepared|did"
    r"|helped)\b)|(?<=\bby )(?:an?|the)\s+(?:coding\s+)?agent\b)",
    re.IGNORECASE,
)
_MODEL_YOU_ARE = re.compile(
    r"\b(?P<which>the|which|what)\s+model\s+(?:that\s+)?(?:you|it)\s+(?:ran|runs?|are|is|used?|uses)(?:\s+(?:on|with))?\b",
    re.IGNORECASE,
)


# "Maintainers: Claude Martin": in a file that names a person called Claude, a
# bare "Claude" ("ask Claude if the release is stuck") is that person.
_CLAUDE_PERSON = re.compile(rf"\bClaude\s+(?!{_CLAUDE_PRODUCT})[A-Z][a-z]+\b")
_BARE_CLAUDE = re.compile(rf"\bClaude\b(?!\s+{_CLAUDE_PRODUCT})")


# "AI (analog input)", "Adobe Illustrator (AI)": in this file the letters stand for something
# else. "AI-generated" and "AI tools" keep their meaning.
_SMALL_WORD = r"(?:a|an|all|also|and|any|are|as|at|about|in|into|is|it|its|if)\b"
_OTHER_AI = re.compile(
    rf"\bAI\s*\(\s*(?![Aa]rtificial\s+[Ii]ntel)(?!{_SMALL_WORD})[Aa]\w+[\s-]+(?!{_SMALL_WORD})[Ii]\w+\s*\)"
    rf"|\b(?![Aa]rtificial\s+[Ii]ntel)(?!{_SMALL_WORD})[Aa]\w+[\s-]+(?!{_SMALL_WORD})[Ii]\w+\s*\(\s*AIs?\s*\)"
)
_BARE_AI = re.compile(
    r"\bAIs?\b(?![- ](?:generated|written|assisted|authored|tools?|policy|usage))"
)


def _in_section(headings: list[str], section: str) -> bool:
    """True when one of the heading paths is the section or lies under it."""
    return any(h == section or h.startswith(f"{section} > ") for h in headings)


# "Do I have to mention it?", "Is that a problem?": after a question about AI use, "it" and
# "that" are AI use.
_REFERS = re.compile(
    r"\b(?:it|that|this|them|they|those|so|one|the\s+(?:results?|outputs?|outcome|code|tools?|prompts?))\b",
    re.IGNORECASE,
)
_STANDS_FOR_AI = re.compile(r"\b(?:it|that|this|them|they|those)\b", re.IGNORECASE)

# "This text is a draft", "Nothing below is in force yet", "AI policy (proposal)".
_TEXT = (
    r"(?:text|document|polic(?:y|ies)|section|page|rules?|guidelines?|statement|following|below)"
)
_NOT_IN_FORCE = re.compile(
    rf"\b(?:this|the|these|our)\s+(?:\w+\s+){{0,2}}?{_TEXT}\b[^.;]{{0,30}}?\bnot\s+(?:yet\s+)?"
    r"(?:been\s+)?(?:in\s+(?:force|effect)|adopted|approved|ratified|official|final(?:i[sz]ed)?)\b"
    rf"|\bnothing\s+(?:\w+\s+)?{_TEXT}\s+is\s+(?:\w+\s+)?(?:in\s+(?:force|effect)|final|official)\b",
    re.IGNORECASE,
)
# A whole contributing guide can be called a draft and still state its rules, so this counts
# only in a file or section about AI use.
_IS_A_DRAFT = re.compile(
    rf"\b(?:this|the|these|our|everything)\s+(?:\w+\s+){{0,2}}?{_TEXT}\b[^.;]{{0,30}}?\b(?:is|are)\s+"
    r"(?:(?:only|still|just|currently)\s+)*(?:an?\s+)?(?:\w+\s+)?(?:drafts?|proposals?|RFC)\b"
    r"(?!\s+(?:PR|pull))",
    re.IGNORECASE,
)
_DRAFT_HEADING = re.compile(
    r"[(\[](?:draft|proposal|proposed|rfc|wip|not\s+in\s+force)[)\]]"
    r"|\b(?:draft|proposed)\s+(?:\w+\s+)?(?:polic(?:y|ies)|rules|guidelines?)\b"
    r"|\b(?:polic(?:y|ies)|rules|guidelines?)\s*[:,–—-]\s*(?:draft|proposal)\b",
    re.IGNORECASE,
)
# "Options we are considering:", "Under discussion:": what follows is no rule yet.
_OPEN_OPTIONS = re.compile(
    r"\b(?:options?|ideas|proposals?|suggestions|alternatives)\b[^.;]{0,30}?\b(?:we\s+(?:are|have|were)|under"
    r"|on\s+the\s+table|so\s+far|for\s+discussion|being|that\s+(?:were|came))\b"
    r"|\b(?:we|maintainers|team)\s+(?:are|were|have\s+been)\s+(?:\w+\s+)?(?:consider|discuss|debat|weigh)ing\b"
    r"|\bunder\s+(?:discussion|consideration)\b",
    re.IGNORECASE,
)
# A heading that names a subject or asks, and one that states a rule: "No AI, please".
_HEADING_NAMES = re.compile(
    r"^\W*(?:when|how|what|where|why|which|who|whether|if|reasons?|examples?)\b"
    r"|\b(?:that|which|who)\b|[?:]\s*$",
    re.IGNORECASE,
)

# A sentence about AI use that no rule reads, but that clearly limits something or permits
# something. Beside a permission or a ban it makes the verdict unclear.
_SETS_LIMIT = re.compile(
    r"\b(?:must|should|shall|need(?:s|ed)?\s+to|have\s+to|has\s+to|requir\w+|expect\w*|please|only"
    r"|unless|until|never|nobody\s+else|make\s+sure|ensure|responsib\w+|reject\w*|clos(?:e|es|ed|ing)"
    r"|ban\w*|forbid\w*|prohibit\w*|refus\w*|declin\w*"
    r"|(?:do|does|will|may|must|can)\s+not|(?:don|won|can|doesn)['’]t|cannot"
    r"|not\s+(?:\w+\s+)?(?:allow|accept|permit|welcome|want|merge|tolerat)\w*)\b",
    re.IGNORECASE,
)
_PERMITS = re.compile(
    r"(?<!not )(?<!n['’]t )(?<!never )\b(?:(?:you|contributors?|authors?|everyone"
    r"|anyone)\s+(?:(?:may|can)\s+"
    r"(?:also\s+|still\s+)?(?:use|submit|send|open|contribute|work|rely|ask|let|paste|include)"
    r"|are\s+free)|(?:is|are|be|it['’]s|that['’]s|you['’]re)\s+(?:\w+\s+){0,2}?(?:welcome|fine|ok(?:ay)?|allowed"
    r"|permitted|encouraged|no\s+problem)|we\s+(?:\w+\s+)?(?:welcome|encourage|allow|permit)"
    r"|feel\s+free|no\s+problem|go\s+ahead)\b"
    # "Let Copilot write the boring parts", "Ask ChatGPT for help", "It writes tests, so use it"
    r"|(?:^|[.:;!]\s+|,\s+(?:so|and|then)\s+)(?:(?:please|just|simply|also|then|instead|so|you\s+can|maybe)\s+){0,2}"
    rf"(?:(?:let|have|ask|use|try|get\s+(?:help|support)\s+from|work\s+with|prompt|consult)\s+(?:\w+\s+){{0,3}}?{_AI}"
    rf"|(?:paste|put|feed|throw)\s+[^.;,]{{1,60}}?\binto\s+(?:\w+\s+)?{_AI}|use\s+it\b)",
    re.IGNORECASE,
)
# "Copilot is set up for you, and you are welcome to use its suggestions."
_ITS_OUTPUT = re.compile(
    r"\b(?:(?:its|their|the)\s+(?:\w+\s+)?(?:suggestions?|output|results?|completions?|answers?|code|help)"
    r"|(?:use|using|with|accept\w*|merge)\s+(?:it|them))\b",
    re.IGNORECASE,
)
_MAKES_CODE = re.compile(
    r"\b(?:writ(?:e|es|ing|ten)|generat\w+|creat\w+|produc\w+|submit\w*|contribut\w+)\b",
    re.IGNORECASE,
)
# What projects with a ban still allow: "You may use AI to review your own code."
_SIDE_USE = re.compile(
    r"\b(?:review(?:ing)?\s+your\s+(?:own\s+)?\w+|summari[sz]\w+|research\w*|debug\w*|(?:ask|answer)\w*\s+"
    r"(?:\w+\s+)?questions?|find(?:ing)?\s+(?:\w+\s+)?bugs?|locally|privately|read(?:ing)?\s+the\s+(?:code|docs))\b",
    re.IGNORECASE,
)


# Tools whose name can be the name of a project too, as in openai/codex.
_PRODUCT = re.compile(
    r"Chat-?GPT|Co-?pilot|Gemini|Codex|Claude|GPT-?\d[\w.]*|Tabnine|CodeWhisperer|Codeium|DeepSeek",
    re.IGNORECASE,
)
# A name of such words alone ("ai-tools", "coding-agent") reads like the thing itself.
_COMMON_WORD = re.compile(
    r"A\.?I\.?|LLMs?|gen(?:erative|ai)|artificial|intelligence|large|language|models?|agent(?:s|ic)?"
    r"|assistants?|(?:chat)?bots?|cod(?:e|er|ing)|tool(?:s|ing)?|use|usage|help(?:er)?|polic(?:y|ies)"
    r"|reviews?|content|output|slop|rules?|guid(?:e|elines?)|contributions?|commits?|patch(?:es)?|pull|requests?"
    r"|PRs?|written|generated|assisted|authored|made|free|no|not|non|anti|without|with|by|for|of|the|and",
    re.IGNORECASE,
)
_NAME_PART = re.compile(r"[-_.\s]+")


def _named_like_ai(name: str) -> bool:
    """True for "Copilot", "AI-assisted" and "LLM" in the title of a file."""
    return any(_AI_RE.fullmatch(part) for part in (name, *_NAME_PART.split(name)))


def _the_project(names: Iterable[str]) -> re.Pattern[str] | None:
    """Where the project has the name of a tool, or a word for AI in its name.

    In openai/codex, "Codex" is the project. "Written with Codex" still names the tool.
    In langchain-ai/langchain, "LangChain AI" is the project and "AI" is AI.
    """
    alone: set[str] = set()
    whole: set[str] = set()
    for name in names:
        words = [word for word in _NAME_PART.split(name) if word]
        alone.update(word for word in words if _PRODUCT.fullmatch(word))
        if not _named_like_ai(name):
            continue
        if not all(_COMMON_WORD.fullmatch(word) for word in words):
            whole.add(r"[-_.\s]".join(re.escape(word) for word in words))
        elif len(words) == 1 and len(name) > 2:
            # simonw/llm: "LLM has plugins", and not "an LLM" or "LLM tools".
            whole.add(
                rf"(?<!\ban )(?<!\ba )(?<!\bany )(?<!\bthe ){re.escape(name)}"
                r"(?!\s+(?:tools?|tooling|agents?|assistants?|models?|usage|use|output|code|content"
                r"|contributions?|policy|policies|help|assistance)\b)"
            )
    if not (alone or whole):
        return None
    either = "|".join((*sorted(whole, key=len, reverse=True), *sorted(alone)))
    return re.compile(
        r"(?<!\bby )(?<!\bwith )(?<!\busing )(?<!\bvia )(?<!\bfrom )"
        rf"\b(?:{either})\b(?![- ](?:generated|written|assisted|authored|produced)\b)",
        re.IGNORECASE,
    )


def match_file(
    path: str, text: str, kind: str = KIND_CONTRIBUTING, names: tuple[str, ...] = ()
) -> list[PolicyMatch]:
    """Apply every rule to one file and return the sentences that matched.

    ``names`` are the repository's own names (owner and repository). They let a
    sentence such as "Foo disallows AI-generated code" count when Foo is this
    project and not another one it mentions.
    """
    sentences = split_sentences(text)
    by_name = kind == KIND_AI_POLICY or is_dedicated_policy_path(path)
    dedicated = by_name and (not _BARE_NAME.search(path) or _speaks_of_ai_work(sentences))
    matches: list[PolicyMatch] = []
    leads: dict[str, list[tuple[str, str]]] = {}
    # "# Contributing to Firefox" names the project too. "# Copilot policy" does not, unless the
    # repository has that name, and "# Rules for LLM use" never does.
    title = next((s.text for s in sentences if s.is_heading), "")
    titled = [hit[1] or hit[2] for hit in _TITLE_NAME.finditer(title)]
    repository = " ".join(names).lower()
    titled = [
        t
        for t in titled
        if not _named_like_ai(t) or (t.lower() in repository and not _COMMON_WORD.fullmatch(t))
    ]
    own = frozenset(name.lower() for name in (*names, *titled) if name)
    block = -1
    # True once a sentence of the current paragraph was about AI use. A file for
    # coding agents is about AI throughout, so there it stays False.
    block_topic = False
    person = any(_CLAUDE_PERSON.search(s.text) for s in sentences if not s.is_heading)
    itself = _the_project(own)
    other_ai = _OTHER_AI.search(text) is not None
    # The section and category of every match, the section of every other sentence.
    matched_in: list[tuple[str, str]] = []
    written_in: list[str] = []
    # The section that a sentence such as "this text is a draft" stands in.
    draft: str | None = None
    # True after a question about AI use, so that "Must I say so?" is about it too.
    faq = False

    # The sentence before this one, when it is in the same paragraph, and its permission when it
    # only says what is not restricted.
    last = ""
    before: Sentence | None = None
    unrestricted: PolicyMatch | None = None

    def read(raw: str, topic: bool, after_ai: bool) -> str:
        plain = _plain(raw)
        if person:
            plain = _BARE_CLAUDE.sub("someone", plain)
        if other_ai:
            plain = _BARE_AI.sub("it", plain)
        if itself is not None:
            plain = itself.sub("it", plain)
        if kind == KIND_AGENTS and _AGENT_TELLS.search(plain):
            plain = _AGENT_AS_AUTHOR.sub("an AI", plain)
            plain = _MODEL_YOU_ARE.sub(r"\g<which> AI model you used", plain)
        plain = _refer(plain, topic, after_ai)
        if not after_ai and not (kind != KIND_AGENTS and _INTO_PROJECT.search(plain)):
            return plain
        return _name_again(plain, last)

    for place, sentence in enumerate(sentences):
        if sentence.block != block:
            block, block_topic, last, unrestricted = sentence.block, False, "", None
        if sentence.is_heading or _ONLY_A_PATH.match(sentence.text.strip()):
            asks = sentence.text.rstrip().endswith("?")
            faq = bool(_AI_RE.search(sentence.text)) or (
                asks and faq and bool(_REFERS.search(sentence.text))
            )
            continue
        written_in.append(sentence.heading)
        heading = sentence.heading
        if kind == KIND_AGENTS:
            heading = _READERS_HEADING.sub(" ", heading)
        topic = dedicated or bool(_AUTHORING.search(heading))
        said = sentence.says or sentence.text
        if sentence.column:
            # "Gemini, Works?: no" and not "Gemini: no", which says that Gemini is not allowed
            said = said.replace(": ", f", {sentence.column}: ", 1)
        plain = read(said, topic, block_topic)
        included = _INCLUDES.match(plain)
        joined = None
        if (
            included
            and last
            and not _AI_RE.search(last)
            and _AI_RE.search(re.split(r"[:;,.]\s", plain[included.end() :])[0])
        ):
            joined = before
            plain = f"{last.rstrip(' .!:;')}, including {plain[included.end() :]}"
        last, before = plain, sentence
        has_term = bool(_AI_RE.search(plain))
        context = (
            _in_context(plain, heading, dedicated, kind)
            or (has_term and sentence.checkbox and kind == KIND_PR_TEMPLATE)
            # A paragraph about AI use stays on that subject: "Using Copilot is
            # fine. Just tick the box below if you did."
            or block_topic
        )
        asked = (
            bool(sentence.lead) and not sentence.checkbox and sentence.lead.rstrip().endswith("?")
        )
        answered: str | None = None
        if sentence.lead and not sentence.checkbox:
            # A list item is read together with the line that introduces it:
            # "When you use AI tools, make sure that:" and "- you can explain
            # every change". What the lead-in line says on its own is shown on
            # that line and not again on each item.
            # Whether the item is about AI is read from the whole lead-in. The
            # rules read only its last clause, so that "Our AI policy, in
            # short:" does not lend its words to every item.
            lead = read(sentence.lead, topic, False)
            tail = _LEAD_CLAUSE.split(lead)[-1]
            joined_term = has_term or bool(_AI_RE.search(lead))
            joined_context = (
                context
                or _in_context(lead, heading, dedicated, kind)
                # "You may use:" and "Copilot"
                or (
                    has_term
                    and _in_context(f"{tail.rstrip(' :')} {plain}", heading, dedicated, kind)
                )
            )
            statement = _answer(lead, plain) if asked else None
            if asked:
                # The answer to a question about AI use is about AI use.
                has_term, context = joined_term, joined_context
                if not _AI_RE.search(lead) and (faq or block_topic) and _REFERS.search(lead):
                    context = True
                    if statement is not None:
                        # "Is that a problem? Not at all." says that AI is not a problem.
                        statement = _STANDS_FOR_AI.sub("AI", statement, count=1)
                        has_term = bool(_AI_RE.search(statement))
            if statement is not None:
                answered = statement
                context = context or _in_context(statement, heading, dedicated, kind)
                found = _categories(sentence, statement, kind, has_term, context, own)
            elif asked:
                # Any other answer is read on its own. The question says only what
                # the answer is about: in "Should we accept ChatGPT patches?
                # Opinions welcome." the words "we accept ChatGPT patches" rule
                # nothing.
                found = _categories(sentence, plain, kind, has_term, context, own)
            else:
                if tail not in leads:
                    leads[tail] = _categories(
                        replace(sentence, written=tail, lead=""),
                        tail,
                        kind,
                        joined_term,
                        joined_context,
                        own,
                    )
                already = {category for category, _rule_id in leads[tail]}
                found = [
                    item
                    for item in _categories(
                        sentence,
                        f"{tail} {plain}",
                        kind,
                        joined_term,
                        joined_context,
                        own,
                        item_start=len(tail) + 1,
                    )
                    if item[0] not in already
                ]
        elif sentence.stance and not sentence.checkbox:
            # An item under "Not allowed" is read as "<item> is not allowed."
            stated = plain.rstrip(" .;:!") + sentence.stance
            found = _categories(sentence, stated, kind, has_term, context, own)
        else:
            found = _categories(sentence, plain, kind, has_term, context, own)
        found.extend(_section_categories(sentence, plain, kind, found))
        if sentence.titles or (sentence.column and _CELL_SAYS_NO.search(plain)):
            # "Human review required?" with "No" asks for nothing, and a title alone neither.
            found = [(MENTION, "mentions-ai") for _ in found[:1]]
        elif sentence.column:
            # "Can open pull requests?" with "Yes" is about the tool.
            found = [(MENTION, "mentions-ai") if c == ALLOWED else (c, r) for c, r in found]
        follows = sentences[place + 1] if place + 1 < len(sentences) else None
        if follows is not None and follows.block == block and _IF_SO.match(follows.text):
            # "Did an LLM write it? Then read it first." asks for what comes after it.
            found = [item for item in found if item[1] != "disclose-question"]
        if plain.rstrip().endswith("?"):
            faq = has_term or (faq and bool(_REFERS.search(plain)))
        if kind != KIND_PR_TEMPLATE and (
            _NOT_IN_FORCE.search(plain) or (topic and _IS_A_DRAFT.search(plain))
        ):
            draft = sentence.heading
        if (
            (draft is not None and (not draft or _in_section([sentence.heading], draft)))
            or _DRAFT_HEADING.search(sentence.heading)
            or _OPEN_OPTIONS.search(sentence.lead)
            or _OPEN_OPTIONS.search(sentence.heading.rsplit(" > ", 1)[-1])
        ):
            # Not a rule yet: shown, and the verdict is at most unclear.
            found = [(MENTION, "not-in-force") for _ in found[:1]]
        if not dedicated and _maybe_a_computer_player(plain, sentence.heading, sentence.lead):
            found = [(MENTION, "mentions-ai") for _ in found[:1]]
        about_file = (
            _AUDIENCE.search(plain)
            or _ABOUT_FILE.search(plain)
            or _PRODUCT_TALK.search(plain)
            or _IN_PRODUCT.search(plain)
        )
        if not found and not about_file:
            if has_term and context:
                # "Do I have to attach the prompts? Yes." asks for something that no rule reads.
                found.append((MENTION, _unexplained(answered or plain, kind)))
            elif (
                _AI_IMPLIED.search(plain)
                or (has_term and _NO_AI_BOX.search(plain))
                or (kind == KIND_AGENTS and _AGENT_CREDIT.search(plain))
            ):
                found.append((MENTION, "implies-ai"))
            elif block_topic and _ITS_OUTPUT.search(plain):
                rule_id = _unexplained(plain, kind)
                if rule_id != "mentions-ai":
                    found.append((MENTION, rule_id))
        if has_term and context and not about_file and kind != KIND_AGENTS:
            block_topic = True
        first_line, shown = sentence.line, sentence.written
        if asked and sentence.lead_line:
            # The answer is shown with its question: "Can I use Copilot? Yes."
            question = next(
                (s.written for s in reversed(sentences[:place]) if s.text == sentence.lead),
                sentence.lead,
            )
            first_line, shown = sentence.lead_line, f"{question} {sentence.written}"
        elif joined is not None:
            first_line, shown = joined.line, f"{joined.written} {sentence.written}"
            if not _AI_WORK.search(plain):
                # "Do not paste secrets in public. That includes ChatGPT." bans no AI use.
                found = [(MENTION if c == BAN else c, rule_id) for c, rule_id in found]
        if unrestricted is not None and has_term and not _AI_RE.search(said):
            # "We do not discourage AI tools. We forbid them."
            forbids = any(category == BAN for category, _rule_id in found)
            only_shown = all(category == MENTION for category, _rule_id in found)
            if forbids or (only_shown and _seems_to_limit_ai(plain)):
                matches.remove(unrestricted)
                matched_in.remove((sentence.heading, ALLOWED))
                if not forbids:
                    shown_only = replace(
                        unrestricted, category=MENTION, rule="permit-other-condition"
                    )
                    matches.append(shown_only)
                    matched_in.append((sentence.heading, MENTION))
        unrestricted = None
        seen: set[str] = set()
        for category, rule_id in found:
            if category in seen:
                continue
            seen.add(category)
            match = PolicyMatch(
                category,
                rule_id,
                path,
                first_line,
                sentence.end_line,
                _quote(shown),
                kind,
            )
            matched_in.append((sentence.heading, category))
            # Two cells of one table row can say the same thing about it.
            if not (sentence.says and match in matches):
                matches.append(match)
                if category == ALLOWED and _SETS_NO_LIMIT.search(plain):
                    unrestricted = match
    for title in sentences:
        if not title.is_heading:
            continue
        section = [c for h, c in matched_in if _in_section([h], title.heading)]
        found = _heading_rules(title, kind, dedicated, own, read)
        if any(category in _DECIDES for category in section):
            found = []
        answer = next(
            (
                t
                for t in sentences
                if not t.is_heading and t.heading == title.heading and t.text.strip()
            ),
            None,
        )
        stated = (
            _under_heading(title.text, answer.text)
            if answer and not section and kind != KIND_PR_TEMPLATE
            else None
        )
        if stated:
            found = [
                (category, rule_id)
                for category, rule_id in _categories(answer, stated, kind, True, True, own)
                if category in (BAN, ALLOWED)
            ][:1]
            for category, rule_id in found:
                matches.append(
                    PolicyMatch(
                        category,
                        rule_id,
                        path,
                        title.line,
                        answer.end_line,
                        _quote(f"{title.written}: {answer.written}"),
                        kind,
                    )
                )
                matched_in.append((title.heading, category))
            continue
        # "## AI tools used" in a template, with nothing but room for the answer
        if (
            not found
            and not section
            and kind == KIND_PR_TEMPLATE
            and (_TEMPLATE_AI_HEADING.search(title.text) or _DISCLOSURE_HEADING.search(title.text))
            and not _ASKS_ABOUT_A_TEXT.search(title.text)
            and not _DOCUMENT_AFTER.search(title.text.split("disclos", 1)[0])
            and not _IN_PRODUCT.search(title.text)
        ):
            optional = _is_optional(title.text)
            found = [(OPTIONAL if optional else DISCLOSURE, "disclose-section")]
        # "## AI policy" and then only "See our website." is about AI use.
        if (
            not found
            and not section
            and _AUTHORING.search(_READERS_HEADING.sub(" ", title.text))
            and (kind == KIND_PR_TEMPLATE or _in_section(written_in, title.heading))
        ):
            found = [(MENTION, "mentions-ai")]
        for category, rule_id in found:
            matches.append(
                PolicyMatch(
                    category,
                    rule_id,
                    path,
                    title.line,
                    title.end_line,
                    _quote(title.written),
                    kind,
                )
            )
            matched_in.append((title.heading, category))
    if by_name and not dedicated and all(match.category == MENTION for match in matches):
        # What a game says about its computer players is no word about the use of AI.
        matches = []
    if (dedicated or (by_name and _AT_THE_TOP.search(path))) and not matches:
        # A file whose name says it is about AI use is about AI use, even when no
        # rule in it is recognised: its title is shown and the verdict is unclear.
        first = next((s for s in sentences if s.text.strip()), None)
        if first is not None:
            matches.append(
                PolicyMatch(
                    MENTION,
                    "ai-policy-file",
                    path,
                    first.line,
                    first.end_line,
                    _quote(first.written),
                    kind,
                )
            )
    return _settle_checkboxes(matches)


# "## AI-generated code" and then only "Not accepted.": the answer is about the heading.
_ONLY_NO = re.compile(
    r"^\W*(?:(?:sorry|strictly|currently|simply|please)\W+)*(?:(?:is|are)\s+)?(?:not\s+(?:\w+ly\s+)?(?:accepted"
    r"|allowed|permitted|welcome|wanted|tolerated|acceptable|here)|forbidden|banned|prohibited|disallowed"
    r"|unwelcome|no|nope|never|none|don['’]t|do\s+not|no\s+thanks|no\s+thank\s+you)(?:\s+(?:at\s+all|here|please"
    r"|in\s+this\s+(?:project|repo\w*)))?\W*$",
    re.IGNORECASE,
)
_ONLY_YES = re.compile(
    r"^\W*(?:(?:generally|totally|perfectly|always|yes)\W+)*(?:(?:is|are)\s+)?(?:allowed|permitted|accepted"
    r"|welcome|fine|ok(?:ay)?|acceptable|no\s+problem|yes|go\s+ahead)(?:\s+(?:here|with\s+us|by\s+us"
    r"|in\s+this\s+(?:project|repo\w*)))?\W*$",
    re.IGNORECASE,
)


def _under_heading(title: str, text: str) -> str | None:
    """What a bare answer says about the heading it stands under."""
    if (
        not _AUTHORING.search(title)
        or _HEADING_NAMES.search(title)
        or _SUBJECT_IS_A_TEXT.search(title)
    ):
        return None
    about = _POLICY_NOUN.sub(" use", title).strip(" .:;!")
    if _ONLY_NO.match(text):
        return f"{about} is not allowed."
    return f"{about} is allowed." if _ONLY_YES.match(text) else None


_POLICY_NOUN = re.compile(r"\s+(?:polic(?:y|ies)|rules?|guidelines?|stance)\b", re.IGNORECASE)


_SUBJECT_IS_A_TEXT = re.compile(
    r"\b(?:disclos\w*|label\w*|declar\w*|attribut\w*|comments?|issues?|reports?|images?|art|translations?"
    r"|reviews?|bots?|features?|docs|documentation|tests?)\b",
    re.IGNORECASE,
)

# The categories with which the text of a section settles what its heading says.
_DECIDES = frozenset({BAN, PARTIAL, ATTEST, CONDITIONAL, DISCLOSURE, REVIEW})


def _heading_rules(
    title: Sentence,
    kind: str,
    dedicated: bool,
    names: frozenset[str],
    read: Callable[[str, bool, bool], str],
) -> list[tuple[str, str]]:
    """What a heading says when it is a rule by itself: "No AI-generated code, please"."""
    if _HEADING_NAMES.search(title.text) or _DRAFT_HEADING.search(title.heading):
        return []
    plain = read(title.text, dedicated, False)
    if not _AI_RE.search(plain):
        return []
    parent = title.heading.rpartition(" > ")[0]
    if not _in_context(plain, parent, dedicated, kind):
        return []
    found = _categories(title, plain, kind, True, True, names)
    return list({category: (category, rule_id) for category, rule_id in found}.values())


# "The use of Copilot is heavily discouraged": less than a ban.
_DISCOURAGED = re.compile(
    r"\b(?:is|are|be|we|I|maintainers|(?:strongly|heavily|actively|generally|highly)(?:\s+\w+)?)\s+"
    r"(?:(?:\w+ly|also|still|rather)\s+){0,2}(?:discouraged?|frown(?:ed)?\s+(?:up)?on)\b",
    re.IGNORECASE,
)


# "We do not want to ban AI tools", "we have no plans to restrict AI use": no limit.
_NO_RESTRICTION = re.compile(
    r"(?:\b(?:not|never|no\s+(?:\w+\s+)?(?:plans?|wish|intention|desire|reason|need)|nobody|nothing"
    rf"|no\s+longer|cannot)|n['’]t)\s+(?:\w+\s+){{0,3}}?{_RESTRICT}\b",
    re.IGNORECASE,
)


def _unexplained(plain: str, kind: str) -> str:
    """The rule id of a sentence about AI use that no rule reads."""
    if kind == KIND_AGENTS or _NARROW_USE.search(plain) or _SIDE_USE.search(plain):
        return "mentions-ai"
    if plain.rstrip().endswith("?") or _ELSEWHERE.search(plain) or _LIFTED.search(plain):
        return "mentions-ai"
    if _ONLY_FOR_TEXT.search(plain):
        return "mentions-ai"
    if _is_narrow(plain) or _only_text(plain):
        return "mentions-ai"
    if _DISCOURAGED.search(plain):
        return "mentions-ai-discouraged"
    if _SETS_LIMIT.search(_NO_RESTRICTION.sub(" ", plain)):
        return "mentions-ai-limit"
    return "mentions-ai-permission" if _PERMITS.search(plain) else "mentions-ai"


def _settle_checkboxes(matches: list[PolicyMatch]) -> list[PolicyMatch]:
    """A "no AI used" answer beside a request to disclose AI use is part of it.

    A pull request template that offers both is asking which one applies, so the
    "no AI" option belongs to the question and is not treated as a ban.
    """
    asks = [m.rule for m in matches if m.rule in ("disclose-checkbox", "disclose-section")]
    if not asks:
        return matches
    settled = []
    for match in matches:
        if (
            match.rule == "ban-attest-no-ai"
            and match.kind == KIND_PR_TEMPLATE
            and match.category in (ATTEST, BAN)
        ):
            match = replace(match, category=DISCLOSURE, rule=asks[0])
        settled.append(match)
    return settled


# Rules against hiding AI use, which a project that bans AI also has.
_AGREES_WITH_A_BAN = frozenset({"disclose-not-hidden", "disclose-do-not-hide"})

# Conditional bans are human-review rules when the evidence is picked.
_SAME_KIND = {CONDITIONAL: REVIEW}

_ORDER = {
    BAN: 0,
    PARTIAL: 1,
    ATTEST: 2,
    CONDITIONAL: 3,
    DISCLOSURE: 4,
    REVIEW: 5,
    ALLOWED: 6,
    OPTIONAL: 7,
    NARROW: 8,
    MENTION: 9,
}


def classify(files: list[tuple[str, str, str]], names: tuple[str, ...] = ()) -> PolicyResult:
    """Classify from ``(path, text, kind)`` triples. ``names`` is passed to ``match_file``.

    The decision, most restrictive first:

    1. a ban sentence, and no sentence that points another way: ban. A rule
       against hiding or misrepresenting AI use agrees with a ban;
    2. a ban sentence together with one that asks for disclosure, permits AI,
       seems to permit it or only discourages it, or a ban that covers one part
       of the code only: unclear;
    3. a sentence that requires disclosure, or forbids hiding AI use:
       disclosure required;
    4. a sentence that requires human review or responsibility, or that bans
       only unreviewed, automated, one-shot or vibe-coded use: allowed with
       human review;
    5. a pull request template whose only AI tick box confirms that no AI was
       used: unclear beside a sentence that permits AI, otherwise ban;
    6. a sentence that permits AI, or makes disclosure optional, and no
       condition matched: allowed. It is unclear when another sentence seems to
       limit AI use in a wording that no rule reads;
    7. AI use is discussed, or only a narrow restriction matched: unclear;
    8. otherwise: none found.

    A ban or a permission that covers only some times, people, places or kinds
    of work decides nothing. The ban is listed as a narrow restriction and the
    permission as a mention. A permission with a condition counts as a
    disclosure or review rule, or, with another condition, only as a mention.

    Every matched sentence is in the result, whatever the verdict.
    """
    matches: list[PolicyMatch] = []
    for path, text, kind in files:
        matches.extend(match_file(path, text, kind, names))
    matches.sort(key=lambda m: (_ORDER.get(m.category, 9), m.path, m.line))
    by_category: dict[str, list[PolicyMatch]] = {}
    for match in matches:
        by_category.setdefault(match.category, []).append(match)

    def result(verdict: str, reason: str, deciding: tuple[str, ...]) -> PolicyResult:
        # Every matched sentence is shown. The sentences that decided the verdict
        # come first, then one sentence of every other kind, so that a line that
        # points another way is not cut off, then the rest. A sentence that
        # matched in two categories is shown under each of them.
        rank = {category: index for index, category in enumerate(deciding)}
        ranked = sorted(
            matches,
            key=lambda m: (
                rank.get(m.category, len(deciding) + _ORDER.get(m.category, 9)),
                m.path,
                m.line,
            ),
        )
        firsts: list[PolicyMatch] = []
        others: list[PolicyMatch] = []
        kinds: set[str] = set()
        for match in ranked:
            kind = _SAME_KIND.get(match.category, match.category)
            (others if kind in kinds else firsts).append(match)
            kinds.add(kind)
        return PolicyResult(
            verdict, LABELS[verdict], reason, firsts + others, [f[0] for f in files]
        )

    bans = by_category.get(BAN, [])
    disclosures = by_category.get(DISCLOSURE, [])
    reviews = by_category.get(REVIEW, []) + by_category.get(CONDITIONAL, [])
    permits = by_category.get(ALLOWED, [])
    optional = by_category.get(OPTIONAL, [])
    # A rule against hiding or misrepresenting AI use agrees with a ban. Only a
    # rule that asks for disclosure, or one that permits AI, conflicts with it.
    asks = [m for m in disclosures if m.rule not in _AGREES_WITH_A_BAN]
    if bans and (asks or permits):
        return result(
            UNCLEAR,
            "one sentence matched a ban rule and another matched a disclosure or permission rule",
            (BAN, DISCLOSURE, ALLOWED),
        )
    if bans and any(
        m.rule in ("mentions-ai-permission", "permit-other-condition") for m in matches
    ):
        return result(
            UNCLEAR,
            "one sentence matched a ban rule and another seems to permit AI use",
            (BAN, MENTION),
        )
    if bans and any(m.rule == "mentions-ai-discouraged" for m in matches):
        return result(
            UNCLEAR,
            "one sentence matched a ban rule and another only discourages AI use",
            (BAN, MENTION),
        )
    if bans:
        return result(BAN, "a sentence matched a ban rule", (BAN,))
    if by_category.get(PARTIAL):
        return result(
            UNCLEAR,
            "a sentence bans AI use in one part of the code",
            (PARTIAL, DISCLOSURE, CONDITIONAL, REVIEW, ALLOWED),
        )
    if disclosures:
        return result(DISCLOSURE, "a sentence matched a disclosure rule", (DISCLOSURE,))
    if reviews:
        return result(
            REVIEW,
            "a sentence matched a human-review rule and none matched a ban or disclosure rule",
            (CONDITIONAL, REVIEW),
        )
    if by_category.get(ATTEST) and (permits or optional):
        return result(
            UNCLEAR,
            "a pull request template has a box that confirms no AI was used, "
            "and another sentence permits AI use",
            (ATTEST, ALLOWED, OPTIONAL),
        )
    if by_category.get(ATTEST):
        return result(
            BAN,
            "the only AI tick box in a pull request template confirms that no AI was used",
            (ATTEST,),
        )
    if permits and any(m.rule == "mentions-ai-limit" for m in matches):
        return result(
            UNCLEAR,
            "one sentence permits AI use and another seems to limit it",
            (ALLOWED, MENTION),
        )
    if permits:
        return result(ALLOWED, "a sentence permits AI use and no condition matched", (ALLOWED,))
    if optional:
        return result(
            ALLOWED,
            "a sentence makes disclosure of AI use optional and no condition matched",
            (OPTIONAL,),
        )
    if by_category.get(MENTION) or by_category.get(NARROW):
        return result(
            UNCLEAR,
            "AI use is discussed in these files and no general rule matched",
            (NARROW, MENTION),
        )
    return result(NONE_FOUND, "no sentence about AI use was found in the files read", ())
