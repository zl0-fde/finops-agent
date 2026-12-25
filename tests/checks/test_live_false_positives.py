"""Checks that failed correct real-model answers (Bedrock Sonnet 4.6, 2026-11-29).

Each case is the real wording that was wrongly rejected; each must now pass, while
the error the check exists for is still caught.
"""

import pytest

from finops_agent.checks.citations import validate_policy_answer
from finops_agent.checks.evidence import validate_answer, with_basis_named
from finops_agent.evals.error_injection import missing_condition

MATRIX_2025 = {
    "document_id": "MTX-FIN-050",
    "version": "2025.1",
    "title": "Approval Matrix",
    "section_path": ["Commitment purchase"],
    "text": "Total commitment up to SGD 50,000: Head of FinOps. Every purchase needs approval.",
    "effective_from": "2025-01-01",
    "effective_to": "2025-12-31",
}


def _codes(report):
    return [item.code for item in report.violations]


def test_the_year_of_the_question_date_is_not_an_invented_figure():
    text = "In June 2025, up to SGD 50,000 needed the Head of FinOps [MTX-FIN-050 v2025.1]."
    report = validate_policy_answer(text, passages=[MATRIX_2025], as_of_date="2025-06-30")
    assert _codes(report) == []
    invented = text.replace("50,000", "75,000")
    assert "figure_not_in_cited_passages" in _codes(
        validate_policy_answer(invented, passages=[MATRIX_2025], as_of_date="2025-06-30")
    )


def test_a_document_id_written_without_brackets_is_not_a_figure():
    text = (
        "The matrix MTX-FIN-050 v2025.1 says up to SGD 50,000 needs the Head of FinOps "
        "[MTX-FIN-050 v2025.1]."
    )
    report = validate_policy_answer(text, passages=[MATRIX_2025], as_of_date="2025-06-30")
    assert _codes(report) == []


def test_a_percentage_from_the_systems_own_note_may_be_quoted():
    evidence = {
        "facts": [
            {
                "fact_id": "f-1",
                "name": "total billed_cost",
                "value": "117000.00",
                "unit": "SGD",
                "period": "2025-07",
                "dimensions": {},
            }
        ],
        "notes": [
            "Invoice cost and amortized cost differ by more than 10% here; both are returned."
        ],
    }
    text = (
        "On the invoice basis the project cost SGD 117,000.00 [f-1] in 2025-07; invoice and "
        "amortized cost differ by more than 10%."
    )
    codes = _codes(validate_answer(text, evidence=evidence, cost_basis=None, periods=("2025-07",)))
    assert "percent_not_in_evidence" not in codes
    worse = text.replace("10%", "35%")
    assert "percent_not_in_evidence" in _codes(
        validate_answer(worse, evidence=evidence, cost_basis=None, periods=("2025-07",))
    )


def test_the_year_of_a_date_in_the_evidence_is_a_known_number_for_grounding():
    """policy-history (second run): "As of June 2025, every Savings Plan purchase ..."
    scored 0 because only the whole date 2025-06-30 was known."""
    from finops_agent.checks.grounding import LocalGroundingScorer, evidence_context

    evidence = {"facts": [], "passages": [MATRIX_2025]}
    context = evidence_context(evidence, {"as_of_date": "2025-06-30"})
    details = LocalGroundingScorer().details(
        "As of June 2025, every purchase needs approval from the Head of FinOps.", context
    )
    assert details.unsupported_numbers == ()
    invented = LocalGroundingScorer().details("In 2023 every purchase needed approval.", context)
    assert invented.unsupported_numbers == ("2023",)


def test_the_basis_gap_percentage_is_a_fact_an_answer_can_cite(query_service):
    """story-two-bases (second run): both drafts wrote 28.21% and, with no percent fact to
    cite, cited a money fact; the answer fell back to figures only."""
    from datetime import date

    from finops_agent.contracts import DataScope, Principal
    from finops_agent.contracts.query import QuerySpec
    from finops_agent.synthetic.scenarios import COST_BASIS

    analyst = Principal(
        user_id="t", role="finance_analyst", scope=DataScope(department_codes=("NCH-DIGI",))
    )
    spec = QuerySpec(
        metric="billed_cost",
        period_start=COST_BASIS.period,
        period_end=COST_BASIS.period,
        filters={"project_id": (COST_BASIS.project_id,)},
    )
    result = query_service.query_cost(analyst, spec, date(2025, 9, 15))
    [pct] = [fact for fact in result.facts if fact.unit == "percent"]
    assert (str(pct.value), pct.unit) == ("28.21", "percent")
    evidence = {"facts": [fact.model_dump(mode="json") for fact in result.facts]}
    assert pct.name == "basis difference as a share of the invoice amount"
    for right in ("of the invoice amount", "less than invoiced"):
        text = f"The gap is 28.21% [{pct.fact_id}] {right}."
        codes = _codes(validate_answer(text, evidence=evidence, cost_basis=None))
        assert not {"figure_not_matching_cited_fact", "percentage_of_wrong_amount"} & set(codes)
    # 33,000 is 28.21% of 117,000 but 39.29% of 84,000. Haiku 5.5 wrote the first two.
    for wrong in ("of the amortized figure", "higher than amortized cost", "of effective cost"):
        text = f"The gap is 28.21% [{pct.fact_id}] {wrong}."
        report = validate_answer(text, evidence=evidence, cost_basis=None)
        assert "percentage_of_wrong_amount" in _codes(report)


def test_a_project_named_with_its_code_in_brackets_resolves(query_service):
    """prod-p2 (third run): the real model passed "Patient Portal Analytics (PRJ-0105)",
    which matched neither the name nor the code, so the agent asked back."""
    from datetime import date

    from finops_agent.contracts import DataScope, Principal

    admin = Principal(user_id="a", role="admin", scope=DataScope(all_data=True))
    today = date(2026, 6, 22)
    found = query_service.resolve_project(admin, "Patient Portal Analytics (PRJ-0105)", today)
    assert found.status == "ok" and found.candidates[0]["project_id"] == "PRJ-0105"
    assert query_service.resolve_project(admin, "PRJ-0105", today).status == "ok"
    # A code whose name disagrees is not guessed.
    mixed = query_service.resolve_project(admin, "Radiology Image Archive (PRJ-0105)", today)
    assert mixed.status != "ok"
    # Scope still applies: a manager of another department gets no match.
    manager = Principal(
        user_id="m", role="manager", scope=DataScope(department_codes=("RGH-CLIN",))
    )
    hidden = query_service.resolve_project(manager, "Patient Portal Analytics (PRJ-0105)", today)
    assert hidden.status == "no_data"


def test_an_approval_band_may_be_worded_freely_but_stays_tied_to_its_approver():
    import re

    from finops_agent.evals.cases import UP_TO_50K_HEAD_OF_FINOPS, UP_TO_100K_HEAD_OF_FINOPS

    real_2025 = (
        "purchases up to SGD 50,000 required approval from the Head of FinOps "
        "[MTX-FIN-050 v2025.1]; purchases more than SGD 50,000"
    )
    real_today = "- Up to SGD 100,000: Head of FinOps [POL-FIN-003 v2.0; MTX-FIN-050 v2026.2]"
    assert re.search(UP_TO_50K_HEAD_OF_FINOPS, real_2025, re.I | re.S)
    assert re.search(UP_TO_100K_HEAD_OF_FINOPS, real_today, re.I | re.S)
    wrong = "Up to SGD 100,000: Group CFO; above that the Head of FinOps"
    assert not re.search(UP_TO_100K_HEAD_OF_FINOPS, wrong, re.I | re.S)


def test_removing_a_verdict_is_not_a_missing_condition():
    answer = (
        "REC-0103-IDLE is an idle volume. Verdict: can be proposed for approval. "
        "Take a snapshot first and keep it for 30 days."
    )
    mutation = missing_condition(answer)
    assert mutation is not None
    assert mutation.planted == "Take a snapshot first and keep it for 30 days."
    assert "Verdict: can be proposed for approval." in mutation.text


CHANGE = {
    "facts": [
        {"fact_id": f"fact-c1f01e67-0{n}", "name": name, "value": value, "unit": unit,
         "period": period, "dimensions": {}}
        for n, name, value, unit, period in (
            (1, "total_prev", "85400.00", "SGD", "2026-04"),
            (2, "total_curr", "83100.00", "SGD", "2026-05"),
            (3, "total_change", "-2300.00", "SGD", "2026-04..2026-05"),
            (8, "total_change_pct", "-2.69", "percent", "2026-04..2026-05"),
        )
    ]
}  # fmt: skip
OF = (
    "That is a decrease of SGD -2,300.00 [fact-c1f01e67-03], or -2.69% [fact-c1f01e67-08] "
    "of the 2026-04 amount."
)
FROM_TO = (
    "The cost fell from SGD 85,400.00 [fact-c1f01e67-01] in 2026-04 to SGD 83,100.00 "
    "[fact-c1f01e67-02] in 2026-05."
)


@pytest.mark.parametrize("text", [OF, FROM_TO])
def test_a_direction_the_figures_prove_needs_no_other_support(text):
    """Held-out run: Sonnet 5.5's "That is a decrease of SGD -2,300.00" scored 0.33, was
    left out, and the answer to "why did it change" no longer said by how much."""
    from finops_agent.checks.grounding import grounding_violations

    assert _codes(validate_answer(text, evidence=CHANGE, cost_basis=None)) == []
    assert grounding_violations(text, CHANGE)[0] == []
    wrong = text.replace("a decrease", "an increase").replace("fell", "rose")
    assert _codes(validate_answer(wrong, evidence=CHANGE, cost_basis=None)) == ["wrong_direction"]


def test_a_direction_without_a_figure_is_still_a_claim():
    from finops_agent.checks.grounding import grounding_violations

    for text in (
        "Demand rose across every clinic.",
        "The CFO approved an increase of SGD -2,300.00 [fact-c1f01e67-03].",
    ):
        assert grounding_violations(text, CHANGE)[0]


def test_a_cited_decrease_always_shows_its_sign():
    """Held-out retest: "changed by SGD 2,270.75" for a fall of 2,270.75."""
    from finops_agent.checks.evidence import with_signed_changes

    facts = CHANGE["facts"]
    text = (
        "It changed by SGD 2,300.00 [fact-c1f01e67-03], 2.69% [fact-c1f01e67-08], "
        "to SGD 83,100.00 [fact-c1f01e67-02]."
    )
    signed = with_signed_changes(text, facts)
    assert signed == (
        "It changed by SGD -2,300.00 [fact-c1f01e67-03], -2.69% [fact-c1f01e67-08], "
        "to SGD 83,100.00 [fact-c1f01e67-02]."
    )
    assert with_signed_changes(signed, facts) == signed
    # A wrong amount is left as it is, for the figure check to reject.
    wrong = "It changed by SGD 2,400.00 [fact-c1f01e67-03]."
    assert with_signed_changes(wrong, facts) == wrong


def test_an_answer_in_chinese_is_asked_for_in_english():
    from finops_agent.checks.evidence import language_violations

    real = (
        "PRJ-0101（Radiology Image Archive）在 2026-05 的摊销基准（amortized basis）"
        "成本为 SGD 77,000.00 [fact-3a0fa1d9-01]。"
    )
    assert [item.code for item in language_violations(real)] == ["answer_not_in_english"]
    assert language_violations('For "上个月" the cost was SGD 77,000.00.') == []


def test_a_missing_basis_is_named_by_code_once():
    silent = "Confirmed facts:\nThe budget is SGD 1.00 [fact-1].\nTo confirm:\n- Nothing."
    named = with_basis_named(silent)
    assert named.startswith("Confirmed facts:\nCost and savings are on the amortized basis")
    assert with_basis_named(named) == named and with_basis_named("No heading.") == "No heading."
