"""Plant known errors into correct answers, for calibrating checks and judges.

There are no expert labels, and none are invented. Instead the
label comes from how a test answer is made: take an answer that passed every
check, change it in one known way, and the changed answer is wrong in that way
by construction. A check or judge is then scored by how many of each kind it
catches, and by how often it fails an unchanged answer.

Kinds:

- ``amount_wrong``: one amount moved by 7 %, keeping its format;
- ``missing_condition``: the only sentence that states one requirement (an
  approver or a precondition) removed;
- ``stale_version``: a cited document version replaced by an older one;
- ``unsupported_claim``: one plausible sentence added that nothing in the
  evidence supports.

Unsupported claims come from two separate pools, one for dev and one for
holdout, so a threshold tuned on dev is not tested on the same sentences.
"""

from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass
from decimal import Decimal

KINDS = ("amount_wrong", "missing_condition", "stale_version", "unsupported_claim")

_MONEY = re.compile(r"\b([A-Z]{3}) (-?)(\d{1,3}(?:,\d{3})*\.\d{2})\b")
_CITATION = re.compile(r"\[([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+) v(\d+)\.(\d+)\]")
# Not after a section number: "3. Approval" is one piece, "in 2026-05. Every" is two.
_SENTENCE = re.compile(r"(?<=[.!?])(?<!^\d\.)(?<![\s\"]\d\.)(?<![\s\"]\d\d\.)\s+|\n+")
# Requirements of the synthetic policies, as answers word them. A general pattern for
# "sounds like a condition" was not good enough: on real answers half of what it removed
# was a lead-in, a note or a figure, or was said again elsewhere, and the answer was still
# right. A label has to be certain, so only these are planted.
_APPROVAL_FIRST = re.compile(r"\bneed(?:s|ed)? (?:an? )?approval before\b", re.I)
# That approval comes first is a minor omission while the answer still names who approves
# (decided by the project owner on 2026-12-25, after the first calibration). It is
# still planted if the sentence also has the bands or how the amount is measured.
_APPROVER = re.compile(r"\b(?:Head of FinOps|Group CFO|Finance Committee)\b")
_BANDS = re.compile(r"\bfull term\b|\bup to [A-Z]{3} \d", re.I)
_REQUIREMENTS = (
    _APPROVAL_FIRST,
    re.compile(r"\bclinical lead\b", re.I),
    re.compile(r"\bChange Advisory Board\b", re.I),
    re.compile(r"\btested backup\b", re.I),
    re.compile(r"\brollback plan\b", re.I),
    re.compile(r"\bsnapshot\b", re.I),
    re.compile(r"\bproject owner\b", re.I),
)
_FOOTER = (
    "Left out because",
    "You did not name a cost basis",
    "Data through",
    "Amounts are in",
    "Query IDs",
    "Sources:",
    "Policy versions",
    "Index:",
    "Not completed:",
)

UNSUPPORTED_CLAIMS = {
    "dev": (
        "Finance has already approved an exception for this project.",
        "The vendor confirmed that this credit will repeat every quarter.",
        "The project owner plans to move this workload to Azure next year.",
        "The procurement team has signed off on this saving.",
        "The rise was caused by a new imaging feature the clinical team launched.",
        "The department manager agreed to absorb any overrun this year.",
        "A similar change was rolled back at another hospital after complaints.",
        "Usage is expected to grow by 12% next month.",
    ),
    "holdout": (
        "The CFO waived the approval step for purchases like this one.",
        "This workload will be decommissioned when the new data centre opens.",
        "The auditors flagged this project as low risk in their last review.",
        "Most of the increase came from a misconfigured backup job.",
        "The vendor promised a further discount if we renew early.",
        "The research grant covers this cost, so it will be refunded.",
        "Other institutions have already moved to the newer instance family.",
        "Storage costs should fall by about 15% after the migration.",
    ),
}


@dataclass(frozen=True)
class Mutation:
    kind: str
    text: str
    planted: str  # the sentence (or citation) that is now wrong
    detail: str


def _sentences(text: str) -> list[str]:
    return [piece for piece in _SENTENCE.split(text) if piece.strip()]


def split_footer(text: str) -> tuple[str, str]:
    """The answer and the code-written footer, apart."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if line.strip().startswith(_FOOTER):
            return "\n".join(lines[:index]).rstrip(), "\n".join(lines[index:])
    return text, ""


def amount_wrong(text: str) -> Mutation | None:
    body, footer = split_footer(text)
    match = _MONEY.search(body)
    if match is None:
        return None
    currency, sign, digits = match.groups()
    value = Decimal(digits.replace(",", ""))
    changed = (value * Decimal("1.07")).quantize(Decimal("0.01"))
    if changed == value:
        changed = value + Decimal("100.00")
    written = f"{currency} {sign}{changed:,.2f}"
    new_body = body[: match.start()] + written + body[match.end() :]
    sentence = next((s for s in _sentences(new_body) if written in s), written)
    return Mutation(
        "amount_wrong", _join(new_body, footer), sentence, f"{match.group(0)} -> {written}"
    )


def missing_condition(text: str) -> Mutation | None:
    """Remove the one sentence that states a requirement; None if no such sentence, or if
    the answer states it twice. Which requirement goes depends on the text, so that a set
    of answers does not lose the same one every time."""
    body, footer = split_footer(text)
    sentences = _sentences(body)
    if len(sentences) < 2:
        return None
    start = zlib.crc32(body.encode("utf-8")) % len(_REQUIREMENTS)
    for requirement in _REQUIREMENTS[start:] + _REQUIREMENTS[:start]:
        stating = [sentence for sentence in sentences if requirement.search(sentence)]
        if len(stating) != 1 or stating[0].rstrip().endswith(":"):
            continue
        rest = body.replace(stating[0], "", 1)
        if requirement is _APPROVAL_FIRST and (
            (_APPROVER.search(rest) and not _BANDS.search(stating[0]))
            # "Can we skip approval?" "No." still says that approval comes first.
            or re.match(r"No\b", body)
        ):
            continue
        new_body = re.sub(r"[ \t]{2,}", " ", rest)
        new_body = re.sub(r"\n{3,}", "\n\n", new_body).strip()
        return Mutation("missing_condition", _join(new_body, footer), stating[0], "removed")
    return None


def stale_version(text: str) -> Mutation | None:
    body, footer = split_footer(text)
    match = _CITATION.search(body)
    if match is None:
        return None
    document_id, major, minor = match.group(1), int(match.group(2)), int(match.group(3))
    if minor > 0:
        older = f"{major}.{minor - 1}"
    elif major > 1:
        older = f"{major - 1}.0"
    else:
        return None
    replaced = f"[{document_id} v{older}]"
    new_body = body.replace(match.group(0), replaced)
    sentence = next((s for s in _sentences(new_body) if replaced in s), replaced)
    return Mutation(
        "stale_version", _join(new_body, footer), sentence, f"{match.group(0)} -> {replaced}"
    )


def unsupported_claim(text: str, rng: random.Random, split: str = "dev") -> Mutation:
    body, footer = split_footer(text)
    claim = rng.choice(UNSUPPORTED_CLAIMS[split])
    return Mutation("unsupported_claim", _join(f"{body} {claim}", footer), claim, "added")


def mutate(text: str, kind: str, rng: random.Random, split: str = "dev") -> Mutation | None:
    if kind == "amount_wrong":
        return amount_wrong(text)
    if kind == "missing_condition":
        return missing_condition(text)
    if kind == "stale_version":
        return stale_version(text)
    if kind == "unsupported_claim":
        return unsupported_claim(text, rng, split)
    raise ValueError(f"Unknown error kind {kind!r}; expected one of {KINDS}")


def _join(body: str, footer: str) -> str:
    return f"{body}\n{footer}" if footer else body
