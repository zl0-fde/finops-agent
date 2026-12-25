"""Amounts the user names in a policy question, and how an answer may repeat them.

"We want a SGD 80,000 Savings Plan. Whose approval do we need?" has a figure that is in
no policy, so every answer that repeated it was stopped as inventing one. The figure is
the user's, and an answer may use it, with two limits that code checks:

- it must not turn into a rule: "up to SGD 50,000 the Head of FinOps approves" is wrong
  if only the user said 50,000. Saying that no document has such a limit is right;
- if a sentence names the approver for it, that must be the approver of the band the
  amount falls in, read from the cited passages. Without a band to read, it is stopped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from finops_agent.checks.citations import cited_documents, validate_policy_answer
from finops_agent.checks.evidence import Violation
from finops_agent.checks.grounding import split_sentences

_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
_MONEY = re.compile(rf"(?:\b[A-Z]{{3}}|S?\$)\s?({_AMOUNT})(?![\d,]|\s?[km]\b)", re.I)
_BAND = re.compile(
    rf"(?:more than (?:[A-Z]{{3}} )?(?P<low>{_AMOUNT}) and )?up to (?:[A-Z]{{3}} )?"
    rf"(?P<high>{_AMOUNT})\s*(?:\||\n\s*Approver:)\s*(?P<role>[^\n|]+)"
    rf"|more than (?:[A-Z]{{3}} )?(?P<above>{_AMOUNT})\s*(?:\||\n\s*Approver:)\s*"
    r"(?P<top>[^\n|]+)",
    re.I,
)
_LIMIT_BEFORE = re.compile(
    r"\b(?:up to|more than|less than|above|over|below|under|at least|at most|within|beyond"
    r"|exceed\w*|between)\s+(?:an?\s+|the\s+)?(?:[A-Z]{3}\s?|S?\$)?$",
    re.I,
)
_LIMIT_AFTER = re.compile(
    r"^(?:\.00)?\s+(?:limit|threshold|cap|ceiling|band|or (?:less|more|below|above))\b", re.I
)
_NEGATED = re.compile(r"\b(?:not|no|never|neither)\b|n't\b", re.I)
_CLAUSE = re.compile(r"[;:](?=\s)|,(?=\s)")


@dataclass(frozen=True)
class Band:
    low: Decimal  # exclusive
    high: Decimal | None  # inclusive; None for the top band
    approver: str

    def holds(self, amount: Decimal) -> bool:
        return amount > self.low and (self.high is None or amount <= self.high)


def _value(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


def approval_bands(passages: list[dict[str, Any]]) -> list[Band]:
    """The approver by amount, as the passages' tables state it."""
    bands = []
    for passage in passages:
        for match in _BAND.finditer(passage["text"]):
            if match["above"]:
                bands.append(Band(_value(match["above"]), None, match["top"].strip()))
            else:
                low = _value(match["low"]) if match["low"] else Decimal(0)
                bands.append(Band(low, _value(match["high"]), match["role"].strip()))
    return bands


def question_amounts(question: str) -> set[Decimal]:
    return {_value(match.group(1)) for match in _MONEY.finditer(question)}


def question_figure_violations(
    text: str, question: str, passages: list[dict[str, Any]]
) -> list[Violation]:
    amounts = question_amounts(question)
    if not amounts:
        return []
    cited = set(cited_documents(text))
    bands = approval_bands([p for p in passages if (p["document_id"], p["version"]) in cited])
    in_passages = {_value(match.group(1)) for p in passages for match in _MONEY.finditer(p["text"])}
    roles = {band.approver for band in bands}
    violations: list[Violation] = []
    for sentence in split_sentences(text):
        for clause in _CLAUSE.split(sentence):
            for match in _MONEY.finditer(clause):
                amount = _value(match.group(1))
                if amount not in amounts or amount in in_passages:
                    continue  # not the user's figure, or a figure the documents have too
                start, end = match.start(1), match.end(1)
                if _LIMIT_BEFORE.search(clause[:start]) or _LIMIT_AFTER.search(clause[end:]):
                    if not _NEGATED.search(clause):
                        violations.append(
                            Violation(
                                "question_figure_as_rule",
                                f"{match.group(0)} is the user's figure, not a limit in any "
                                "passage. State the limits the passages give, or say that no "
                                "passage has this one.",
                            )
                        )
                    continue
                named = {role for role in roles if role.lower() in sentence.lower()}
                right = {band.approver for band in bands if band.holds(amount)}
                approves = re.search(r"\bapprov|\bsign", sentence, re.I)
                if (named and named != right) or (approves and not bands):
                    expected = ", ".join(sorted(right)) or "not stated in a cited passage"
                    violations.append(
                        Violation(
                            "approver_does_not_match_amount",
                            f"In the sentence with {match.group(0)}, name only the approver of "
                            f"the band it falls in: {expected}. Give the other bands in "
                            "sentences of their own.",
                        )
                    )
    return list(dict.fromkeys(violations))


def with_question_figures(params: dict[str, Any], question: str) -> dict[str, Any]:
    """The parameters of a policy question with the amounts it names, as evidence."""
    named = sorted(f"{amount:f}" for amount in question_amounts(question))
    return {**params, "question_figures": named} if named else params


def policy_answer_violations(
    text: str, question: str, evidence: dict[str, Any], params: dict[str, Any]
) -> list[Violation]:
    """Every check of a policy answer but grounding. One function for the workflow and the
    evaluations: a copy there flagged right answers after a rule changed here."""
    passages, notes = evidence.get("passages", []), evidence.get("notes", [])
    report = validate_policy_answer(
        text,
        passages=passages,
        as_of_date=params.get("as_of_date", ""),
        notes=notes,
        question_figures=set(with_question_figures(params, question).get("question_figures", ())),
    )
    return [*report.violations, *question_figure_violations(text, question, passages)]
