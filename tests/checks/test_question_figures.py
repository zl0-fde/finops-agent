"""An amount the user names may be repeated, but not as a rule or with the wrong approver."""

import pytest

from finops_agent.checks.citations import rests_on_revoked, with_revocations_named
from finops_agent.checks.question_figures import approval_bands, question_figure_violations

POLICY = {
    "document_id": "POL-FIN-003",
    "version": "2.0",
    "text": "The approver depends on the total commitment, converted to SGD:\n"
    "Total commitment over the term | Approver\nUp to SGD 100,000 | Head of FinOps\n"
    "More than SGD 100,000 and up to SGD 500,000 | Group CFO\n"
    "More than SGD 500,000 | Finance Committee\nThe request must state the term.",
}
MATRIX = {
    "document_id": "MTX-FIN-050",
    "version": "2026.2",
    "text": "Condition or amount band: Total commitment up to SGD 100,000\n"
    "Approver: Head of FinOps\nSource: POL-FIN-003 v2.0 section 3",
}
CITE = " [POL-FIN-003 v2.0]."
EIGHTY = "We want a SGD 80,000 Savings Plan. Whose approval do we need?"
FIFTY = "Is it still true that up to SGD 50,000 the Head of FinOps can approve a Savings Plan?"
REVOKED = "POL-FIN-003 v2.0 was revoked on 2026-12-24 and is not used (published by mistake)."


def _codes(text, question, passages=(POLICY, MATRIX)):
    return [item.code for item in question_figure_violations(text, question, list(passages))]


def test_the_bands_are_read_from_both_tables():
    bands = [(int(b.low), b.high and int(b.high), b.approver) for b in approval_bands([POLICY])]
    assert bands == [
        (0, 100000, "Head of FinOps"),
        (100000, 500000, "Group CFO"),
        (500000, None, "Finance Committee"),
    ]
    assert [b.approver for b in approval_bands([MATRIX])] == ["Head of FinOps"]


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("For a commitment of SGD 80,000, the approver is the Head of FinOps" + CITE, EIGHTY),
        ("No, the SGD 50,000 limit is not what the documents say" + CITE, FIFTY),
        ("The passages do not show a SGD 50,000 limit for the Head of FinOps" + CITE, FIFTY),
        ("Up to SGD 100,000 needs the Head of FinOps" + CITE, EIGHTY),
    ],
)
def test_right_uses_of_the_users_amount_pass(text, question):
    assert _codes(text, question) == []


@pytest.mark.parametrize(
    ("text", "question", "code"),
    [
        (
            "Yes, up to SGD 50,000 the Head of FinOps can approve" + CITE,
            FIFTY,
            "question_figure_as_rule",
        ),
        ("Yes, the SGD 50,000 limit still applies" + CITE, FIFTY, "question_figure_as_rule"),
        # A "No" that belongs to another clause does not turn the rule into a denial.
        (
            "No, up to SGD 50,000 the Head of FinOps can approve" + CITE,
            FIFTY,
            "question_figure_as_rule",
        ),
        (
            "For SGD 80,000 the approver is the Group CFO" + CITE,
            EIGHTY,
            "approver_does_not_match_amount",
        ),
        (
            "SGD 80,000 must be approved by the project owner [SOP-X v1.0].",
            EIGHTY,
            "approver_does_not_match_amount",
        ),
    ],
)
def test_wrong_uses_of_the_users_amount_are_stopped(text, question, code):
    assert _codes(text, question) == [code]


def test_a_rule_taken_from_a_revoked_version_is_recognised():
    assert rests_on_revoked(MATRIX, [REVOKED])
    assert not rests_on_revoked(MATRIX, [REVOKED.replace("v2.0", "v1.0")])
    assert not rests_on_revoked(MATRIX, [REVOKED.replace("v2.0", "v2")])
    assert not rests_on_revoked(POLICY, [REVOKED])


def test_only_a_revocation_the_answer_does_not_name_is_added():
    added = with_revocations_named("Nothing found.", [REVOKED, "Another note."])
    assert added == f"{REVOKED}\nNothing found."
    assert with_revocations_named(added, [REVOKED]) == added
