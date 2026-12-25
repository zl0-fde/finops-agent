"""story-two-bases asks for each amount on its own basis, not for one fixed phrase."""

import re

import pytest

from finops_agent.evals.cases import seed_cases

[CASE] = [case for case in seed_cases() if case.case_id == "story-two-bases"]

# Written by Claude Haiku 5.5 on 2026-12-24; all right.
REAL = {
    "amortized cost": (
        "The invoice basis (billed cost) was used for the Patient Portal Platform project "
        "(PRJ-0102, department NCH-DIGI) in billing month 2025-07.\n\nTotal billed cost for "
        "2025-07 was SGD 117,000.00 [fact-1-01]. Total amortized cost (effective cost) for the "
        "same month was SGD 84,000.00 [fact-1-02], so the invoice basis is higher by SGD "
        "33,000.00 [fact-1-03]."
    ),
    "amortized basis": (
        "For the project in 2025-07, the bill was SGD 117,000.00 on the invoice basis (billed "
        "cost) [fact-1-01]. The amortized basis (effective cost) for the same month is SGD "
        "84,000.00 [fact-1-02]."
    ),
    "basis in the next sentence": (
        "The Patient Portal Platform project (PRJ-0102, department NCH-DIGI) was billed SGD "
        "117,000.00 for 2025-07 [fact-1-01]. This uses the invoice basis (billed cost).\n\nOn "
        "the amortized basis (effective cost), the same month is SGD 84,000.00 [fact-1-02]."
    ),
    "basis after amount": (
        "The project was billed SGD 117,000.00 [fact-1-01] in 2025-07 on the invoice basis "
        "(billed cost). On the amortized basis (effective cost), the same month totals SGD "
        "84,000.00 [fact-1-02]."
    ),
}


def ok(text: str) -> bool:
    return all(item in text for item in CASE.required) and all(
        re.search(pattern, text, re.I | re.S) for pattern in CASE.required_patterns
    )


@pytest.mark.parametrize("name", REAL)
def test_right_answers_pass_and_swapped_amounts_fail(name):
    text = REAL[name]
    assert ok(text)
    swapped = text.replace("117,000.00", "#").replace("84,000.00", "117,000.00")
    assert not ok(swapped.replace("#", "84,000.00"))


def test_one_basis_alone_is_not_enough():
    text = REAL["amortized basis"]
    assert not ok(text.split(" The amortized basis")[0])
    unnamed = re.sub(r"amortized basis \(effective cost\)", "other figure", text)
    assert not ok(unnamed)
