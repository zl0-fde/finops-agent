"""Sentence-level grounding: is each sentence of an answer supported by the evidence?

The figure, citation and period checks verify the things an answer must get
exactly right. They do not see a sentence such as "Finance has agreed an
exception for this project", which quotes no figure and cites nothing, yet is
not supported by anything that was retrieved. This check scores every sentence
against the request's evidence (facts, passages, notes, rule assessments and the
resolved parameters):

- a number that appears in no evidence makes the sentence unsupported (score 0);
- otherwise the score is the share of the sentence's content words that occur
  in the evidence (word stems, so "approved" matches "approval").

A sentence below the threshold becomes an ``ungrounded_sentence`` violation, so
the existing loop applies: the answer is rewritten once with the sentences
named, and if it still fails, only the checked figures or passages are shown.

The threshold is calibrated on the golden set (``evals/calibrate_grounding.py``):
supported sentences from answers that pass every other check, against sentences
with known errors planted into them; dev picks the threshold, holdout reports it.

``LocalGroundingScorer`` is deterministic and needs no service, so it runs in
tests and in the release gate. ``BedrockGroundingScorer`` (in
``grounding_bedrock.py``) asks the Bedrock Guardrails contextual grounding check
for the same scores, for comparison.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from finops_agent.checks.evidence import DIRECTION_FROM_TO, DIRECTION_OF, Violation
from finops_agent.checks.guardrails import redact_sensitive

# Calibrated 2026-11-29 on the dev split of the scripted answers
# (python -m finops_agent.evals.calibrate_grounding): the highest dev detection
# with at most 2% of correct answers sent back, kept 0.1 below the lowest
# supported dev sentence (0.67). Dev: 38 answers, 0 false alarms, 98.6% of
# planted errors caught; holdout (scored once): 9 answers, 0 false alarms, 100%.
# Small sample, templated answers: re-run when the scorer, the prompts or the
# evidence shape change, and on real-model answers before relying on it there.
# Re-run for scorer 2 (one piece of evidence per sentence): same threshold and
# the same dev/holdout figures, with HEAD retrieval and with the internal-first
# ordering of the retrieval change under review.
GROUNDING_THRESHOLD = 0.55
GROUNDING_MODES = ("enforce", "report")

# Lines code adds after the checked answer; they are not claims.
_FOOTER_PREFIXES = (
    "Data through",
    "Amounts are in",
    "Query IDs",
    "Sources:",
    "Policy versions as of",
    "Not completed:",
    "Left out because",
    "Index:",
)
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|\n+")
# A sentence that only says something is missing, unknown or unchecked adds no
# fact, so it cannot be an unsupported claim. It is exempt, unless it carries a
# number, which still has to be in the evidence.
_ABSENCE = re.compile(
    r"\b(?:not (?:an? )?"
    r"(?:confirmed|checked|known|available|found|answered|shown|estimated|included)"
    r"|could not be (?:checked|confirmed|completed|found)|cannot be (?:checked|confirmed)"
    r"|no (?:\w+ ){0,3}(?:was|were|is|are) (?:found|returned|identified|available)"
    r"|none (?:identified|found|confirmed|established|shown|reported)|unknown|did not finish"
    r"|nothing was estimated"
    r"|(?:passages?|documents?|polic(?:y|ies)|evidence|notes?) (?:do|does) not "
    r"(?:show|state|say|give|mention|set|name|contain|include))\b",
    re.I,
)
_BRACKETED = re.compile(r"\[[^\]]*\]")
_MARKDOWN_EMPHASIS = re.compile(r"\*\*|__|`")
_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_BOLD_LINE = re.compile(r"^\s*[-*•]?\s*(\*\*|__)[^*_]{1,80}\1\s*[:：]?\s*$")
_NUMBER = re.compile(r"\d{4}-\d{2}-\d{2}|\d{4}-\d{2}|\d{1,2}:\d{2}|\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z'-]+|[一-鿿]")
# Words that carry no claim of their own, plus the fixed wording of the answers.
_STOP = frozenset(
    """
    a an the and or but if then than so of to in on at for from by with without as is are was
    were be been being it its this that these those there here which who whom what when where
    how why not no nor only also any all each every both more most less least such same other
    can could may might must should would will shall do does did done has have had having
    you your we our they their them he she his her i me my us one two per into over under
    about after before between during up down out off again further once very just own
    there's it's isn't aren't wasn't weren't don't doesn't didn't
    amount amounts figure figures gap
    answer question asked ask shown show shows reported report reads read says say said
    """.split()
)
_STEM = 5


def _stem(word: str) -> str:
    # "rates" is "rate": five letters alone would keep them apart.
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:_STEM]


def _without_checked_direction(sentence: str) -> str:
    """The sentence without "decrease of" / "fell from" where the figures prove it.

    ``evidence.py`` compares these with the sign of the cited change or with the two
    amounts and rejects the wrong direction, so the word needs no support of its own.
    Said without a figure, a direction is still a claim like any other.
    """
    for pattern in (DIRECTION_OF, DIRECTION_FROM_TO):
        sentence = pattern.sub(
            lambda match: match.group(0)[len(match.group("up") or match.group("down")) :],
            sentence,
        )
    return sentence


def _numbers(text: str) -> set[str]:
    """Numbers as written, normalised: '22,400.00' and '22400' both give '22400'."""
    found: set[str] = set()
    for token in _NUMBER.findall(text):
        if "-" in token or ":" in token:
            found.add(token)
            if "-" in token:
                # A date's parts are known numbers too: an answer writes "June 2025"
                # for 2025-06-30 (a real-model sentence scored 0 for the year).
                parts = token.split("-")
                found |= {parts[0], "-".join(parts[:2]), *parts[1:]}
                found |= {str(int(part)) for part in parts[1:]}
            continue
        plain = token.replace(",", "")
        found.add(plain)
        try:
            value = Decimal(plain)
        except InvalidOperation:
            continue
        found.add(str(value.normalize()) if value == value.to_integral() else str(value))
        if value == value.to_integral():
            found.add(str(int(value)))
    return found


def _words(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOP]


def _flatten(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [item for key, inner in value.items() for item in (str(key), *_flatten(inner))]
    if isinstance(value, list | tuple | set):
        return [item for inner in value for item in _flatten(inner)]
    if value is None:
        return []
    return [str(value)]


# Evidence a sentence may draw on one piece at a time: a passage, a note, a rule
# result. Everything else (the request, the figures, the cost breakdowns) is the
# common base every sentence may use.
_UNIT_KEYS = ("passages", "notes", "assessments", "open_items")


@dataclass(frozen=True)
class EvidenceContext:
    """The evidence split into a common base and separate pieces.

    A sentence is scored against the base plus the single piece that supports it
    best. Words gathered from different passages do not add up: "approved" from
    the approval section and "project" from the scope section do not make
    "Finance has already approved an exception for this project" supported.
    """

    base: str
    units: tuple[str, ...] = ()

    def __str__(self) -> str:
        return "\n".join((self.base, *self.units))


def evidence_context(
    evidence: dict[str, Any], params: dict[str, Any] | None = None
) -> EvidenceContext:
    base = _flatten(
        {
            key: value
            for key, value in evidence.items()
            if key != "blocking" and key not in _UNIT_KEYS
        }
    )
    base += _flatten(params or {})
    for fact in evidence.get("facts", []):
        # The figure as answers write it: "SGD 22,400.00", "95.04%".
        try:
            amount = Decimal(str(fact["value"]))
        except (InvalidOperation, KeyError):
            continue
        base.append(f"{abs(amount):,.2f}")
    units = tuple(
        "\n".join(_flatten(item)) for key in _UNIT_KEYS for item in evidence.get(key) or []
    )
    return EvidenceContext("\n".join(base), units)


def evidence_text(evidence: dict[str, Any], params: dict[str, Any] | None = None) -> str:
    """Everything a sentence may rest on, as one text (for scorers that take one source)."""
    return str(evidence_context(evidence, params))


def split_sentences(text: str) -> list[str]:
    """The claims in an answer: its sentences, without the code-written footer.

    Markdown is removed first: real models write headings as "**Likely
    causes:**" or "## Candidates", and a heading is not a claim (found with a
    real model, where such headings scored 0 and the rewrite then dropped a
    heading another check requires).
    """
    lines = [
        _MARKDOWN_EMPHASIS.sub("", line)
        for line in text.splitlines()
        if not _MARKDOWN_HEADING.match(line)  # "## Candidates"
        and not _BOLD_LINE.match(line)  # "**Candidates**" or "**Likely causes:**"
        and not line.strip().startswith(_FOOTER_PREFIXES)
    ]
    sentences = []
    for piece in _SENTENCE_END.split("\n".join(lines)):
        sentence = piece.strip().lstrip("-*• ").strip()
        if not sentence:
            continue
        if sentence.endswith((":", "：")) and len(sentence.split()) <= 6:
            continue  # a heading such as "Likely causes:"
        if not _words(_BRACKETED.sub(" ", sentence)) and not _numbers(
            _BRACKETED.sub(" ", sentence)
        ):
            continue  # only a citation or punctuation
        sentences.append(sentence)
    return sentences


@dataclass(frozen=True)
class SentenceScore:
    sentence: str
    score: float
    unsupported_numbers: tuple[str, ...]
    unsupported_words: tuple[str, ...]


Context = EvidenceContext | str


class GroundingScorer(Protocol):
    scorer_id: str

    def score(self, sentences: list[str], context: Context, query: str) -> list[float]: ...


def _vocabulary(text: str) -> set[str]:
    return {_stem(word) for word in _words(text)}


class LocalGroundingScorer:
    """Numbers must be in the evidence; content-word coverage by one piece otherwise."""

    scorer_id = "local-lexical-grounding-3"

    def details(self, sentence: str, context: Context) -> SentenceScore:
        if isinstance(context, str):
            context = EvidenceContext(context)
        body = _BRACKETED.sub(" ", _without_checked_direction(sentence))
        missing_numbers = tuple(sorted(_numbers(body) - _numbers(str(context))))
        words = _words(body)
        base = _vocabulary(context.base)
        # The base plus the one piece of evidence that covers the sentence best.
        candidates = [base | _vocabulary(unit) for unit in context.units] or [base]
        missing_words: tuple[str, ...] = tuple(words)
        for vocabulary in candidates:
            missing = tuple(word for word in words if _stem(word) not in vocabulary)
            if len(missing) < len(missing_words):
                missing_words = missing
        if missing_numbers:
            score = 0.0
        elif not words or _ABSENCE.search(body):
            score = 1.0
        else:
            score = round(1 - len(missing_words) / len(words), 4)
        return SentenceScore(sentence, score, missing_numbers, missing_words)

    def score(self, sentences: list[str], context: Context, query: str = "") -> list[float]:
        return [self.details(sentence, context).score for sentence in sentences]


# At most this share of an answer's sentences may be left out; beyond it the answer is
# not a good answer with a stray remark but a poor one.
MAX_LEFT_OUT = 1 / 3


def without_ungrounded(
    text: str,
    evidence: dict[str, Any],
    params: dict[str, Any] | None = None,
    *,
    threshold: float | None = None,
) -> tuple[str, int] | None:
    """The answer without the sentences that are only short of support, and how many.

    One remark in the model's own words used to cost the reader the whole answer:
    drafts that were right on every figure fell back to a bare list. Such a sentence is
    never shown; here it is left out and the caller checks what remains, in full.
    ``None`` if that is not possible: a sentence has a number found in no evidence (the
    draft invents figures), too much would go, or a sentence cannot be located exactly.
    """
    if threshold is None:
        threshold = float(os.environ.get("FINOPS_GROUNDING_THRESHOLD", GROUNDING_THRESHOLD))
    scorer = LocalGroundingScorer()
    context = evidence_context(evidence, params)
    sentences = split_sentences(text)
    failing = [d for d in (scorer.details(s, context) for s in sentences) if d.score < threshold]
    if len(failing) == len(sentences):
        return None  # nothing would be left
    if not failing or any(item.unsupported_numbers for item in failing):
        return None
    if len(failing) > max(1, int(len(sentences) * MAX_LEFT_OUT)):
        return None
    for item in failing:
        if text.count(item.sentence) != 1:
            return None
        text = text.replace(item.sentence, "")
    lines = [re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line.strip() not in ("-", "*", "•")]
    kept: list[str] = []
    for index, line in enumerate(lines):
        kept.append(line)
        following = next((later for later in lines[index + 1 :] if later.strip()), "")
        if line.strip() == "Likely causes:" and (not following or following.strip().endswith(":")):
            kept.append("- None confirmed by the evidence.")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), len(failing)


def grounding_violations(
    text: str,
    evidence: dict[str, Any],
    params: dict[str, Any] | None = None,
    *,
    scorer: GroundingScorer | None = None,
    threshold: float | None = None,
    query: str = "",
) -> tuple[list[Violation], dict[str, Any]]:
    """Violations for unsupported sentences, and the scores for the validation record.

    ``FINOPS_GROUNDING_MODE``:

    - ``enforce`` (default): every sentence under the threshold is a violation;
    - ``report``: a sentence that carries a number found in no evidence is still a
      violation, but low word coverage alone is only recorded (``flagged``). For a
      deployment whose model has not been calibrated yet: the threshold here comes
      from templated answers, and real-model prose such as "Two optimization
      candidates were assessed." scores low while being true.
    """
    scorer = scorer or LocalGroundingScorer()
    if threshold is None:
        threshold = float(os.environ.get("FINOPS_GROUNDING_THRESHOLD", GROUNDING_THRESHOLD))
    mode = os.environ.get("FINOPS_GROUNDING_MODE", "enforce")
    if mode not in GROUNDING_MODES:
        raise ValueError(f"FINOPS_GROUNDING_MODE must be one of {GROUNDING_MODES}, not {mode!r}")
    sentences = split_sentences(text)
    context = evidence_context(evidence, params)
    scores = scorer.score(sentences, context, query)
    violations: list[Violation] = []
    flagged: list[dict[str, Any]] = []
    for sentence, score in zip(sentences, scores, strict=True):
        if score >= threshold:
            continue
        # The sentence is quoted so a rewrite knows what to change; it is redacted
        # first, because the validation record is stored and returned.
        quoted = redact_sensitive(sentence).text
        numbers = isinstance(scorer, LocalGroundingScorer) and bool(
            scorer.details(sentence, context).unsupported_numbers
        )
        if mode == "enforce" or numbers:
            violations.append(
                Violation(
                    "ungrounded_sentence",
                    f"Not supported by the evidence (score {score:.2f}); remove or reword "
                    f"only this sentence, from the evidence, and keep the rest of the answer "
                    f"(headings, cost basis, figures) unchanged: {quoted}",
                )
            )
        else:
            flagged.append({"sentence": quoted, "score": score})
    record = {
        "scorer": scorer.scorer_id,
        "mode": mode,
        "threshold": threshold,
        "sentences": len(sentences),
        "lowest": min(scores) if scores else None,
        "failed": len(violations),
        "flagged": flagged,
    }
    return violations, record
