"""Vendor recommendations and commitment coverage loaded from CSV into Gold."""

from __future__ import annotations

import hashlib
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest

from finops_agent.identity.seed import CLOUD_ENGINEER
from finops_agent.ingestion.__main__ import main as cli
from finops_agent.ingestion.optimization import load_coverage, load_recommendations
from finops_agent.query_service.executor import DuckDBExecutor
from finops_agent.query_service.service import QueryService
from finops_agent.runtime.local import build_local_runtime

AS_OF = date(2026, 6, 22)
REC_HEADER = (
    "recommendation_id,provider,account_id,resource_id,recommendation_type,"
    "recommended_action,estimated_monthly_savings,currency,generated_date,"
    "utilization_p95_pct,commitment_term_months,project_id"
)
COVERAGE_HEADER = (
    "billing_period,provider,commitment_id,commitment_type,scope_account_id,term_start,"
    "term_end,committed_amount,used_amount,utilization_pct,coverage_pct,currency"
)


@pytest.fixture
def gold(gold_path, tmp_path) -> Path:
    path = tmp_path / "small.duckdb"
    shutil.copy2(gold_path, path)
    return path


def csv(path: Path, header: str, *rows: str) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


IDLE = ("REC-NEW-IDLE,AWS,667739395721,vol-gen-scratch,idle_cleanup,Delete the volume,"
        "500.00,USD,2026-06-20,0.50,,")  # fmt: skip


def test_a_source_snapshot_replaces_that_source_only(gold, tmp_path, admin):
    file = csv(tmp_path / "hub.csv", REC_HEADER, IDLE)
    report = load_recommendations(gold, source="aws_cost_optimization_hub", file=file)
    assert report.errors == [] and report.applied and report.loaded == 1

    result = QueryService(DuckDBExecutor(gold)).optimization_candidates(admin, "PRJ-0103", AS_OF)
    assert [row["recommendation_id"] for row in result.rows] == ["REC-NEW-IDLE"]
    (row,) = result.rows
    assert (row["environment"], row["criticality"]) == ("dev", "normal")
    with duckdb.connect(str(gold), read_only=True) as con:
        # The project came from the cost booked to the resource; amounts are in SGD,
        # with the source amount and rate kept.
        assert con.execute(
            "SELECT project_id, source_estimated_monthly_savings, source_currency, currency, "
            "estimated_monthly_savings = ROUND(500 * fx_rate, 2) "
            "FROM gold.vendor_recommendation WHERE recommendation_id = 'REC-NEW-IDLE'"
        ).fetchone() == ("PRJ-0103", Decimal("500.00"), "USD", "SGD", True)
        # Another source is untouched.
        assert con.execute(
            "SELECT COUNT(*) FROM gold.vendor_recommendation WHERE source = 'azure_advisor'"
        ).fetchone() == (5,)


def test_the_agent_proposes_from_loaded_recommendations(gold, tmp_path):
    load_recommendations(gold, source="aws_cost_optimization_hub",
                         file=csv(tmp_path / "hub.csv", REC_HEADER, IDLE))  # fmt: skip
    with build_local_runtime(gold, as_of="2026-06-22") as runtime:
        response = runtime.service.ask(
            runtime.token_for(CLOUD_ENGINEER), "How can we save money on PRJ-0103?"
        )
    assert "REC-NEW-IDLE" in response.answer
    assert "REC-0103-SP" not in response.answer  # replaced with the source's snapshot
    assert [draft["resource_id"] for draft in response.proposals] == ["vol-gen-scratch"]


@pytest.mark.parametrize(
    ("row", "code"),
    [
        (IDLE.replace("idle_cleanup", "delete_everything"), "unknown_type"),
        (IDLE.replace("500.00", "-5"), "unreadable_amount"),
        (IDLE.replace(",0.50,", ",150,"), "unreadable_percent"),
        (IDLE.replace("idle_cleanup", "commitment"), "missing_term"),
        (IDLE.replace("2026-06-20", "20/06/2026"), "bad_date"),
        (IDLE.replace(",USD,", ",EUR,"), "no_fx_rate"),
        (IDLE.replace(",AWS,", ",GCP,"), "unknown_provider"),
        (IDLE + "PRJ-9999", "unknown_project"),
    ],
)
def test_bad_recommendations_change_nothing(gold, tmp_path, row, code):
    before = digest(gold)
    report = load_recommendations(gold, source="aws_cost_optimization_hub",
                                  file=csv(tmp_path / "bad.csv", REC_HEADER, row))  # fmt: skip
    assert code in {issue.code for issue in report.errors} and not report.applied
    assert digest(gold) == before


def test_duplicates_unknown_resources_and_unattributed_rows(gold, tmp_path):
    report = load_recommendations(gold, source="s", file=csv(
        tmp_path / "dup.csv", REC_HEADER, IDLE, IDLE))  # fmt: skip
    assert {issue.code for issue in report.errors} == {"duplicate_id"}

    stray = "REC-STRAY,AWS,667739395721,vol-nowhere,idle_cleanup,Delete,10,USD,2026-06-20,,,"
    given = "REC-GIVEN,AWS,667739395721,vol-new,idle_cleanup,Delete,10,USD,2026-06-20,,,PRJ-0102"
    report = load_recommendations(gold, source="s", file=csv(
        tmp_path / "mixed.csv", REC_HEADER, IDLE, stray, given))  # fmt: skip
    assert report.applied and report.loaded == 2
    assert {issue.code for issue in report.warnings} == {"unknown_resource", "no_project"}


def test_coverage_replaces_the_months_in_the_file(gold, tmp_path, admin):
    service = QueryService(DuckDBExecutor(gold))
    before = service.commitment_coverage(admin, "PRJ-0103", AS_OF)
    assert before.status == "ok" and before.rows
    file = csv(tmp_path / "coverage.csv", COVERAGE_HEADER,
               "2026-05,AWS,sp-new-3y,savings_plan,payer,2026-01-01,2028-12-31,"
               "50000,45000,90.00,61.50,USD")  # fmt: skip
    report = load_coverage(gold, file=file)
    assert report.errors == [] and report.applied

    after = service.commitment_coverage(admin, "PRJ-0103", AS_OF)
    assert [row["commitment_id"] for row in after.rows] == ["sp-new-3y"]
    assert {fact.value for fact in after.facts} == {Decimal("61.50")}
    with duckdb.connect(str(gold), read_only=True) as con:
        # Other months and providers keep their rows.
        assert (
            con.execute(
                "SELECT COUNT(*) FROM gold.ref_commitment_coverage WHERE billing_period = '2026-04'"
            ).fetchone()[0]
            > 0
        )


@pytest.mark.parametrize(
    ("row", "code"),
    [
        ("2026-05,AWS,sp,savings_plan,payer,2026-01-01,2028-12-31,50000,45000,70.00,61.5,USD",
         "inconsistent_utilization"),
        ("2026-05,AWS,sp,savings_plan,payer,2026-01-01,2025-12-31,50000,45000,90.00,61.5,USD",
         "bad_date"),
        ("2026-5,AWS,sp,savings_plan,payer,2026-01-01,2028-12-31,50000,45000,90.00,61.5,USD",
         "bad_period"),
        ("2026-05,AWS,sp,savings_plan,payer,2026-01-01,2028-12-31,50000,45000,90.00,161,USD",
         "unreadable_percent"),
    ],
)  # fmt: skip
def test_bad_coverage_changes_nothing(gold, tmp_path, row, code):
    before = digest(gold)
    report = load_coverage(gold, file=csv(tmp_path / "bad.csv", COVERAGE_HEADER, row))
    assert code in {issue.code for issue in report.errors} and not report.applied
    assert digest(gold) == before


def test_cli_and_dry_run(gold, tmp_path):
    file = csv(tmp_path / "hub.csv", REC_HEADER, IDLE)
    before = digest(gold)
    args = ["recommendations", "--gold", str(gold), "--source", "aws_cost_optimization_hub",
            "--file", str(file)]  # fmt: skip
    assert cli([*args, "--dry-run"]) == 0 and digest(gold) == before
    assert cli(args) == 0 and digest(gold) != before
    bad = csv(tmp_path / "bad.csv", COVERAGE_HEADER, "x,AWS,sp,t,payer,a,b,1,1,1,1,USD")
    assert cli(["coverage", "--gold", str(gold), "--file", str(bad)]) == 1
