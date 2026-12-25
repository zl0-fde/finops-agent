"""Checks a written answer against the evidence the tools returned.

A prompt asks the model to cite facts and state the basis; this code verifies
that it did. An answer passes only if every amount in it is a fact the tools
returned, and the required statements are present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

BASIS_WORDING: dict[str, tuple[str, ...]] = {
    "billed_cost": ("invoice basis", "billed cost"),
    "effective_cost": ("amortized basis", "amortised basis", "effective cost"),
    "list_cost": ("list price", "list cost"),
}

_CITATION = re.compile(r"\[(fact-[0-9a-f]+-\d+)\]")
# A figure written right before a citation, e.g. "SGD 84,000.00 [fact-ab12cd34-01]".
_CITED_FIGURE = re.compile(
    r"(?:(?P<currency>[A-Z]{3})\s?(?P<amount>-?\d[\d,]*(?:\.\d+)?)"
    r"|(?P<percent>-?\d[\d,]*(?:\.\d+)?)\s?%)"
    r"\s*\[(?P<fact>fact-[0-9a-f]+-\d+)\]"
)
# The direction of a change, stated right at the figure ("a decrease of SGD -2,300.00
# [fact-..]") or by its two amounts ("fell from SGD 85,400.00 [..] to SGD 83,100.00 [..]").
# Only these two forms are checked against the figures, so only in these may grounding
# treat the direction word as supported.
_UP = r"increas(?:e|es|ed)|ris(?:e|es)|rose|grew|growth|went up"
_DOWN = r"decreas(?:e|es|ed)|declin(?:e|es|ed)|drop(?:s|ped)?|fell|fall|reduction|went down"
_AMOUNT = r"(?:SGD|USD)\s?(-?\d[\d,]*(?:\.\d+)?)\s*\[(fact-[0-9a-f]+-\d+)\]"
DIRECTION_OF = re.compile(rf"\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\s+(?:of|by)\s+{_AMOUNT}", re.I)
DIRECTION_FROM_TO = re.compile(
    rf"\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\s+from\s+{_AMOUNT}"
    rf"(?:\s+in\s+\d{{4}}-\d{{2}})?\s+to\s+{_AMOUNT}",
    re.I,
)

# What a percentage is said to be a share of, right after its citation: "28.21% [fact-..]
# of the amortized figure", "... higher than amortized cost".
_SHARE_OF = re.compile(
    r"\s*(?:of|above|over|(?:(?:higher|more|greater|larger)\s+)?than)\s+(?:the\s+)?"
    r"(?P<base>amorti[sz]ed|effective|invoiced?|billed)\b",
    re.I,
)
_BRACKETED = re.compile(r"\[[^\]]*\]")
_DATE = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")
# "April 2026" / "Apr 2026": a period written out. The year is not an amount.
_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
_NOTE_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_MONTH_YEAR = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+((?:19|20)\d{2})\b",
    re.I,
)
_IDENTIFIER = re.compile(r"\b[A-Za-z]+-[A-Za-z0-9-]+\b")
_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
_MONEY = re.compile(
    rf"\b(?P<c1>[A-Z]{{3}})\s?(?P<n1>{_NUMBER})(?![\d%])"
    rf"|(?<![\w.,-])(?P<n2>{_NUMBER})\s?(?P<c2>SGD|USD)\b"
)
_PERCENT = re.compile(rf"({_NUMBER})\s?%")
_LARGE_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d{4,})(?:\.\d+)?(?![\w%])")
_ONE_OFF = re.compile(r"one[- ]off|one[- ]time|non[- ]recurring", re.I)
_CREDIT = re.compile(r"credit|adjustment|refund", re.I)
_USAGE_MOVED = re.compile(
    r"usage (?:\w+ ){0,2}(?:decreas|dropp|drop|fell|went down|reduc|increas|grew|rose|went up)"
    r"|(?:lower|less|reduced|higher|more|increased|decreased) (?:\w+ ){0,2}usage",
    re.I,
)
_CURRENCIES = {"SGD", "USD"}


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    violations: tuple[Violation, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return not self.violations

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": [{"code": item.code, "detail": item.detail} for item in self.violations],
        }


def _decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


_NUMERIC_ID = re.compile(r"\d{6,}")


def _numeric_ids(facts: list[dict[str, Any]]) -> set[str]:
    """All-digit identifiers (6+ digits) in the facts' dimensions, e.g. account ids."""
    return {
        str(value)
        for fact in facts
        for value in (fact.get("dimensions") or {}).values()
        if isinstance(value, (str, int)) and _NUMERIC_ID.fullmatch(str(value))
    }


def _period_of(match: re.Match[str]) -> str:
    """'April 2026' -> '2026-04'."""
    month = next(
        index
        for index, name in enumerate(_MONTH_NAMES, start=1)
        if name.startswith(match.group(1).lower()[:3])
    )
    return f"{match.group(2)}-{month:02d}"


def _matches(amount: Decimal, values: list[Decimal]) -> bool:
    """True if the amount is a fact value, exactly or rounded to whole units."""
    for value in values:
        for candidate in (value, abs(value)):
            if amount == candidate:
                return True
            if amount == amount.to_integral_value() and amount == candidate.quantize(Decimal(1)):
                return True
    return False


def validate_answer(
    text: str,
    *,
    evidence: dict[str, Any],
    cost_basis: str | None,
    periods: tuple[str, ...] = (),
) -> ValidationReport:
    """Check an answer against the merged evidence of a request."""
    violations: list[Violation] = []
    facts = evidence.get("facts", [])
    fact_ids = {fact["fact_id"] for fact in facts}
    money_by_currency: dict[str, list[Decimal]] = {}
    percents: list[Decimal] = []
    for fact in facts:
        value = Decimal(str(fact["value"]))
        if fact["unit"] == "percent":
            percents.append(value)
        else:
            money_by_currency.setdefault(fact["unit"], []).append(value)
    for comparison in evidence.get("basis_comparison", []):
        percents.append(Decimal(str(comparison["difference_pct"])))
    for split in evidence.get("decomposition", []):
        percents.append(Decimal(str(split["credit_adjustment_share"])) * 100)
    # A percentage the system itself states in a note may be repeated, e.g. "invoice
    # and amortized cost differ by more than 10%" (a real-model answer quoted it).
    for note in evidence.get("notes", []):
        for match in _NOTE_PERCENT.finditer(str(note)):
            percents.append(Decimal(match.group(1)))

    cited = _CITATION.findall(text)
    for fact_id in cited:
        if fact_id not in fact_ids:
            violations.append(Violation("unknown_fact_cited", fact_id))
    if facts and not cited:
        violations.append(Violation("no_fact_cited", "The answer cites no fact"))

    # A figure must be the value of the fact it cites, in that fact's unit: a
    # number that exists somewhere in the evidence is not enough.
    by_id = {fact["fact_id"]: fact for fact in facts}
    for match in _CITED_FIGURE.finditer(text):
        fact = by_id.get(match.group("fact"))
        if fact is None:
            continue
        value = Decimal(str(fact["value"]))
        if match.group("percent") is not None:
            unit, number = "percent", match.group("percent")
        else:
            unit, number = match.group("currency"), match.group("amount")
        amount = _decimal(number)
        if unit != fact["unit"] or amount is None or not _matches(amount, [value]):
            violations.append(
                Violation(
                    "figure_not_matching_cited_fact",
                    f"{match.group(0)} does not match {fact['fact_id']} ({fact['unit']} {value})",
                )
            )
        # The right percentage of the wrong amount is a wrong statement.
        share_of = str((fact.get("dimensions") or {}).get("share_of") or "")
        said = _SHARE_OF.match(text, match.end()) if share_of else None
        if said:
            amortized = said.group("base").lower().startswith(("amorti", "effective"))
            if amortized != share_of.startswith("amortized"):
                violations.append(
                    Violation(
                        "percentage_of_wrong_amount",
                        f"{match.group(0)} is a share of the {share_of}, not of the "
                        f"{said.group('base')} one",
                    )
                )

    violations.extend(_wrong_directions(text, by_id))

    # Citations, dates and identifiers contain digits that are not amounts.
    body = _IDENTIFIER.sub(" ", _MONTH_YEAR.sub(" ", _DATE.sub(" ", _BRACKETED.sub(" ", text))))
    # So do numeric ids the tools returned, such as a 12-digit AWS account id in a
    # fact's dimensions. Only ids present in the evidence are removed; any other
    # long number is still checked as an amount.
    known_ids = _numeric_ids(facts)
    if known_ids:
        body = re.sub(
            r"(?<![\d.,])(?:" + "|".join(map(re.escape, sorted(known_ids))) + r")(?!\d|[.,]\d)",
            " ",
            body,
        )
    remainder = body
    for match in _MONEY.finditer(body):
        currency = match.group("c1") or match.group("c2")
        number = match.group("n1") or match.group("n2")
        if currency not in _CURRENCIES:
            continue
        remainder = remainder.replace(match.group(0), " ", 1)
        amount = _decimal(number)
        if amount is None or not _matches(amount, money_by_currency.get(currency, [])):
            violations.append(Violation("amount_not_in_evidence", f"{currency} {number}"))
    for match in _PERCENT.finditer(body):
        remainder = remainder.replace(match.group(0), " ", 1)
        amount = _decimal(match.group(1))
        if amount is None or not any(
            abs(amount - value) <= Decimal("0.5") or abs(amount - abs(value)) <= Decimal("0.5")
            for value in percents
        ):
            violations.append(Violation("percent_not_in_evidence", match.group(0)))
    for match in _LARGE_NUMBER.finditer(remainder):
        violations.append(Violation("amount_without_currency", match.group(0)))

    lowered = text.lower()
    if cost_basis and not any(word in lowered for word in BASIS_WORDING.get(cost_basis, ())):
        violations.append(Violation("basis_not_stated", cost_basis))
    written_out = {_period_of(match) for match in _MONTH_YEAR.finditer(text)}
    for period in periods:
        if period not in text and period not in written_out:
            violations.append(Violation("period_not_stated", period))

    for comparison in evidence.get("basis_comparison", []):
        currency = comparison["currency"]
        for basis in ("billed_cost", "effective_cost"):
            amount = Decimal(str(comparison[basis]))
            worded = any(word in lowered for word in BASIS_WORDING[basis])
            quoted = any(
                (match.group("c1") or match.group("c2")) == currency
                and _decimal(match.group("n1") or match.group("n2")) == amount
                for match in _MONEY.finditer(body)
            )
            if not (worded and quoted):
                violations.append(Violation("second_basis_missing", f"{basis} {currency}"))
        violations.extend(_amounts_on_the_wrong_basis(text, comparison))

    for split in evidence.get("decomposition", []):
        if not split["one_off_dominant"]:
            continue
        if not (_CREDIT.search(text) and _ONE_OFF.search(text)):
            violations.append(Violation("one_off_not_mentioned", split["currency"]))
        if Decimal(str(split["usage_change"])) == 0 and _USAGE_MOVED.search(text):
            violations.append(Violation("change_attributed_to_usage", split["currency"]))

    # A credit or adjustment billed for an earlier month: the reader must learn which
    # month it belongs to, or a late re-rating reads as this month's spending.
    for item in evidence.get("one_off_items", []):
        original, booked = item.get("original_billing_period"), item.get("booked_in")
        if original and original != booked and not _mentions_period(text, original):
            violations.append(
                Violation(
                    "original_period_not_mentioned",
                    f"The {item['charge_category']} booked in {booked} is for {original}",
                )
            )
    # Asked about a closed month that later got a credit or adjustment: the month is
    # reported as closed, and the answer says where the later line went.
    for fact in facts:
        booked = (fact.get("dimensions") or {}).get("booked_in")
        if booked and booked != fact.get("period"):
            if not (_mentions_period(text, booked) and _CREDIT.search(text)):
                violations.append(
                    Violation(
                        "later_adjustment_not_mentioned",
                        f"A {fact['dimensions'].get('charge_category')} for {fact['period']} "
                        f"was billed in {booked}",
                    )
                )

    return ValidationReport(tuple(violations))


def _wrong_directions(text: str, by_id: dict[str, Any]) -> list[Violation]:
    """An increase that was a decrease, or the other way round."""
    found = []
    for match in DIRECTION_OF.finditer(text):
        fact = by_id.get(match.group(4))
        if fact is None or "change" not in str(fact.get("name", "")).lower():
            continue
        value = Decimal(str(fact["value"]))
        if value == 0 or (value > 0) != bool(match.group("up")):
            found.append(match.group(0))
    for match in DIRECTION_FROM_TO.finditer(text):
        first, second = _decimal(match.group(3)), _decimal(match.group(5))
        if first is None or second is None:
            continue
        if first == second or (second > first) != bool(match.group("up")):
            found.append(match.group(0))
    return [Violation("wrong_direction", f"The figures do not show this: {item}") for item in found]


_NAMED_BASIS = {
    "billed_cost": re.compile(r"\binvoiced?\b|\bbilled\b|\bbill\b", re.I),
    "effective_cost": re.compile(r"\bamorti[sz]ed\b|\beffective cost\b", re.I),
}
_PHRASE_END = re.compile(r"[.,;]\s|\n|\b(?:SGD|USD)\b")


def _amounts_on_the_wrong_basis(text: str, comparison: dict[str, Any]) -> list[Violation]:
    """The two amounts of a basis comparison, each stated with the other one's basis.

    Both amounts are facts and both bases are named, so nothing else notices when they
    are swapped. Only the clear case is reported: between the previous amount (or the
    start of the sentence) and this one, the wrong basis is named and the right one is
    not, and the phrase after the amount does not name the right one either.
    """
    totals = {basis: Decimal(str(comparison[basis])) for basis in _NAMED_BASIS}
    if totals["billed_cost"] == totals["effective_cost"]:
        return []
    found: list[Violation] = []
    plain = _BRACKETED.sub(lambda match: " " * len(match.group(0)), text)
    previous_end = 0
    for match in _MONEY.finditer(plain):
        before = plain[previous_end : match.start()]
        previous_end = match.end()
        currency = match.group("c1") or match.group("c2")
        amount = _decimal(match.group("n1") or match.group("n2"))
        if currency != comparison["currency"]:
            continue
        for basis, other in (
            ("billed_cost", "effective_cost"),
            ("effective_cost", "billed_cost"),
        ):
            if amount != totals[basis]:
                continue
            before = re.split(r"[.;]\s|\n", before)[-1]
            rest = plain[match.end() :]
            end = _PHRASE_END.search(rest)
            after = rest[: end.start()] if end else rest
            right = _NAMED_BASIS[basis]
            wrong_named = _NAMED_BASIS[other].search(before) or _NAMED_BASIS[other].search(after)
            if wrong_named and not right.search(before) and not right.search(after):
                found.append(
                    Violation(
                        "amount_on_wrong_basis",
                        f"{match.group(0)} is the {BASIS_WORDING[basis][0]} amount, not the "
                        f"{BASIS_WORDING[other][0]} one",
                    )
                )
    return found


def _mentions_period(text: str, period: str) -> bool:
    """'2026-02' written as 2026-02, February 2026 or Feb 2026."""
    return period in text or any(
        _period_of(match) == period for match in _MONTH_YEAR.finditer(text)
    )


_PLAIN_MONEY = re.compile(r"\b(SGD|USD) (-?\d{4,})(\.\d+)?(?!\d|,\d)")


def with_thousands_separators(text: str) -> str:
    """ "SGD 117000.00" as "SGD 117,000.00": layout is set by code, the amount is untouched."""
    return _PLAIN_MONEY.sub(lambda m: f"{m.group(1)} {int(m.group(2)):,}{m.group(3) or ''}", text)


def with_basis_named(text: str) -> str:
    """A combined answer that does not name its basis, with the sentence that does.

    Code knows the basis; a real model left it out now and then, which cost a rewrite and
    once the whole answer. Only for the amortized basis, which savings are always on."""
    heading = "Confirmed facts:"
    if heading not in text or any(w in text.lower() for w in BASIS_WORDING["effective_cost"]):
        return text
    named = f"{heading}\nCost and savings are on the amortized basis (effective cost)."
    return text.replace(heading, named, 1)


def with_signed_changes(text: str, facts: list[dict[str, Any]]) -> str:
    """A cited decrease with its minus sign: "changed by SGD 2,270.75" becomes "-2,270.75".

    Both forms pass the figure check, but without the sign or a direction word the reader
    cannot tell a rise from a fall. Only a change fact's own amount is touched.
    """
    falls = {
        fact["fact_id"]: Decimal(str(fact["value"]))
        for fact in facts
        if "change" in str(fact.get("name", "")).lower() and Decimal(str(fact["value"])) < 0
    }

    def signed(match: re.Match[str]) -> str:
        value = falls.get(match.group("fact"))
        number = match.group("amount") or match.group("percent")
        if value is None or number.startswith("-") or _decimal(number) != abs(value):
            return match.group(0)
        start = match.start("amount" if match.group("amount") else "percent") - match.start()
        whole = match.group(0)
        return f"{whole[:start]}-{whole[start:]}"

    return _CITED_FIGURE.sub(signed, text)


_CJK = re.compile(r"[\u3400-\u9fff]")
MAX_CJK_CHARACTERS = 6  # a quoted phrase such as "上个月"; a real answer had 9


def language_violations(text: str) -> list[Violation]:
    """The evidence is English and so are the checks on wording: an answer in Chinese
    would be rejected for its words, or not be checked for them."""
    if len(_CJK.findall(text)) <= MAX_CJK_CHARACTERS:
        return []
    return [Violation("answer_not_in_english", "Write the whole answer in English")]


def facts_table(evidence: dict[str, Any]) -> str:
    """A plain listing of the facts, used when no written answer passes the checks."""
    lines = ["I could not produce a checked explanation, so here are the figures as returned:"]
    for fact in evidence.get("facts", []):
        where = ", ".join(fact.get("dimensions", {}).values())
        label = fact["name"] + (f" ({where})" if where else "")
        period = f" in {fact['period']}" if fact.get("period") else ""
        if fact["unit"] == "percent":
            amount = f"{Decimal(str(fact['value'])):,.2f}%"
        else:
            amount = f"{fact['unit']} {Decimal(str(fact['value'])):,.2f}"
        lines.append(f"- {label}{period}: {amount} [{fact['fact_id']}]")
    return "\n".join(lines)
