"""The two amounts of a basis comparison must not change places."""

import json
from pathlib import Path

import pytest

from finops_agent.checks.evidence import _amounts_on_the_wrong_basis, with_thousands_separators

COMPARISON = {"currency": "SGD", "billed_cost": "117000.00", "effective_cost": "84000.00"}
RECORDED = Path(__file__).parents[1] / "graph" / "fixtures" / "live_drafts_2026_12_24.json"
DRAFTS = [
    with_thousands_separators(json.loads(draft)["text"])
    for run in json.loads(RECORDED.read_text("utf-8"))
    if run["case_id"] == "story-two-bases"
    for draft in run["drafts"]
]


def swap(text: str) -> str:
    return (
        text.replace("117,000.00", "#").replace("84,000.00", "117,000.00").replace("#", "84,000.00")
    )


@pytest.mark.parametrize("text", DRAFTS)
def test_real_drafts_pass_and_are_caught_when_swapped(text):
    assert _amounts_on_the_wrong_basis(text, COMPARISON) == []
    codes = {item.code for item in _amounts_on_the_wrong_basis(swap(text), COMPARISON)}
    assert codes == {"amount_on_wrong_basis"}


@pytest.mark.parametrize(
    "text",
    [
        "Invoice and amortized cost were SGD 117,000.00 and SGD 84,000.00 respectively.",
        "Compared with the amortized basis, the bill was SGD 117,000.00.",
        "The bill was SGD 117,000.00, while amortized cost was SGD 84,000.00.",
        "SGD 84,000.00 is the amortized cost; SGD 117,000.00 is what was invoiced.",
        "The project cost SGD 117,000.00 in 2025-07.",
        "Amortized cost is SGD 33,000.00 below the invoice.",
    ],
)
def test_right_or_unclear_wording_is_not_reported(text):
    assert _amounts_on_the_wrong_basis(text, COMPARISON) == []
