"""Vendor recommendations and commitment coverage into Gold, for the optimization agent.

Vendors export these in their own formats (AWS Cost Optimization Hub, Azure
Advisor, Savings Plans and reservation coverage reports); convert them to the
CSV layouts below, then load them. Both work on a copy of the Gold file that
replaces it atomically, after checks; a failed check changes nothing.

Recommendations (``load_recommendations``), one file per source and snapshot: the
file replaces every recommendation from that source.

    recommendation_id, provider, account_id, resource_id, recommendation_type
    (rightsize | idle_cleanup | commitment), recommended_action,
    estimated_monthly_savings, currency, generated_date, and optionally
    current_configuration, recommended_configuration, utilization_p95_pct,
    commitment_term_months (required for commitment), status (open by default),
    project_id (by default the project the resource's cost was booked to in its
    latest month)

Commitment coverage (``load_coverage``): the file replaces the rows of every
provider and month it contains.

    billing_period, provider, commitment_id, commitment_type, scope_account_id
    (an account, or payer / enrollment for an organisation-wide commitment),
    term_start, term_end, committed_amount, used_amount, utilization_pct,
    coverage_pct, currency

Vendor estimates stay estimates: the agent still applies environment,
criticality, project end date, budget and coverage checks before proposing.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from finops_agent.ingestion.loader import IngestionError, Issue, _amount, _exclusive, _quote
from finops_agent.query_service.periods import ALL_PROVIDERS
from finops_agent.synthetic.gold import REPORTING_CURRENCY, SCHEMA, convert_sql

RECOMMENDATION_TYPES = ("rightsize", "idle_cleanup", "commitment")
RECOMMENDATION_COLUMNS = (
    "recommendation_id", "provider", "account_id", "resource_id", "recommendation_type",
    "recommended_action", "estimated_monthly_savings", "currency", "generated_date",
)  # fmt: skip
RECOMMENDATION_OPTIONAL = (
    "current_configuration", "recommended_configuration", "utilization_p95_pct",
    "commitment_term_months", "status", "project_id",
)  # fmt: skip
COVERAGE_COLUMNS = (
    "billing_period", "provider", "commitment_id", "commitment_type", "scope_account_id",
    "term_start", "term_end", "committed_amount", "used_amount", "utilization_pct",
    "coverage_pct", "currency",
)  # fmt: skip
STATUSES = ("open", "dismissed", "implemented")


@dataclass
class OptimizationReport:
    kind: str
    rows: int = 0
    loaded: int = 0
    issues: list[Issue] = field(default_factory=list)
    applied: bool = False

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warning"]


def _stage(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
) -> None:
    try:
        present = {
            row[0].lower()
            for row in con.execute(
                f"DESCRIBE SELECT * FROM read_csv({_quote(path)}, header=true, all_varchar=true)"
            ).fetchall()
        }
    except duckdb.Error as exc:
        raise IngestionError(f"Cannot read {path.name}: {type(exc).__name__}") from exc
    missing = [column for column in required if column not in present]
    if missing:
        raise IngestionError(f"{path.name} has no {', '.join(missing)} column")
    selects = [f"nullif(trim({column}), '') AS {column}" for column in required]
    selects += [
        f"nullif(trim({column}), '') AS {column}" if column in present
        else f"CAST(NULL AS VARCHAR) AS {column}"
        for column in optional
    ]  # fmt: skip
    con.execute(
        f"CREATE TEMP TABLE stg AS SELECT row_number() OVER () AS _row, {', '.join(selects)} "
        f"FROM read_csv({_quote(path)}, header=true, all_varchar=true)"
    )


def _check(con: duckdb.DuckDBPyConnection, report: OptimizationReport, rules) -> None:
    report.rows = int(con.execute("SELECT COUNT(*) FROM stg").fetchone()[0])
    if report.rows == 0:
        report.issues.append(Issue("no_rows", "error", "The file has no rows"))
        return
    for code, severity, detail, where in rules:
        rows = int(con.execute(f"SELECT COUNT(*) FROM stg WHERE {where}").fetchone()[0])
        if rows:
            report.issues.append(Issue(code, severity, detail, rows))


def _rate_missing(month_sql: str) -> str:
    """Rows whose currency has no rate to the reporting currency for its month."""
    return (
        f"upper(currency) <> '{REPORTING_CURRENCY}' AND NOT EXISTS (SELECT 1 FROM "
        f"{SCHEMA}.ref_fx_rate x WHERE x.billing_period = {month_sql} "
        f"AND x.from_currency = upper(stg.currency))"
    )


def _working_copy(gold_path: Path, apply) -> bool:
    """Run ``apply(con)`` on a copy; replace the Gold file only if it returns True."""
    work = gold_path.with_name(f".{gold_path.name}.optimization-{uuid.uuid4().hex[:8]}")
    with _exclusive(gold_path):
        shutil.copy2(gold_path, work)
        try:
            con = duckdb.connect(str(work))
            try:
                keep = apply(con)
            finally:
                con.close()
            if keep:
                os.replace(work, gold_path)
            return keep
        finally:
            with contextlib.suppress(FileNotFoundError):
                work.unlink()


def load_recommendations(
    gold_path: Path | str, *, source: str, file: Path | str, dry_run: bool = False
) -> OptimizationReport:
    """Replace every recommendation from ``source`` with the file's."""
    gold_path, file = Path(gold_path), Path(file)
    if not gold_path.exists():
        raise IngestionError(f"No Gold file at {gold_path}")
    if not file.is_file():
        raise IngestionError(f"File not found: {file}")
    if not source.replace("_", "").replace("-", "").isalnum():
        raise IngestionError("source must be letters, digits, - and _ (e.g. azure_advisor)")
    report = OptimizationReport("recommendations")
    providers = ", ".join(f"'{p}'" for p in ALL_PROVIDERS)
    types = ", ".join(f"'{t}'" for t in RECOMMENDATION_TYPES)
    statuses = ", ".join(f"'{s}'" for s in STATUSES)

    def apply(con: duckdb.DuckDBPyConnection) -> bool:
        _stage(con, file, RECOMMENDATION_COLUMNS, RECOMMENDATION_OPTIONAL)
        month = "strftime(TRY_CAST(stg.generated_date AS DATE), '%Y-%m')"
        _check(con, report, [
            ("missing_value", "error", "An empty required column",
             " OR ".join(f"{c} IS NULL" for c in RECOMMENDATION_COLUMNS)),
            ("duplicate_id", "error", "recommendation_id listed more than once",
             "recommendation_id IN (SELECT recommendation_id FROM stg GROUP BY 1 "
             "HAVING COUNT(*) > 1)"),
            ("unknown_provider", "error", f"provider not one of {ALL_PROVIDERS}",
             f"upper(provider) NOT IN ({providers})"),
            ("unknown_type", "error", f"recommendation_type not one of {RECOMMENDATION_TYPES}",
             f"recommendation_type NOT IN ({types})"),
            ("unknown_status", "error", f"status not one of {STATUSES}",
             f"coalesce(status, 'open') NOT IN ({statuses})"),
            ("unreadable_amount", "error", "estimated_monthly_savings is not a number >= 0",
             f"{_amount('estimated_monthly_savings')} IS NULL "
             f"OR {_amount('estimated_monthly_savings')} < 0"),
            ("unreadable_percent", "error", "utilization_p95_pct is not between 0 and 100",
             "utilization_p95_pct IS NOT NULL AND (TRY_CAST(utilization_p95_pct AS DOUBLE) "
             "IS NULL OR TRY_CAST(utilization_p95_pct AS DOUBLE) NOT BETWEEN 0 AND 100)"),
            ("missing_term", "error", "A commitment without commitment_term_months",
             "recommendation_type = 'commitment' AND "
             "TRY_CAST(commitment_term_months AS INTEGER) IS NULL"),
            ("bad_date", "error", "generated_date is not a date (YYYY-MM-DD)",
             "TRY_CAST(generated_date AS DATE) IS NULL"),
            ("no_fx_rate", "error",
             f"No rate to {REPORTING_CURRENCY} for the month the estimate was generated",
             _rate_missing(month)),
            ("unknown_resource", "warning",
             "Resources not in Gold: loaded, but environment and criticality are unknown, "
             "so the agent will not propose them",
             f"NOT EXISTS (SELECT 1 FROM {SCHEMA}.dim_resource d "
             "WHERE d.resource_id = stg.resource_id)"),
        ])  # fmt: skip
        if report.errors:
            return False
        # The project: as given, else the one the resource's cost was booked to in its
        # latest month. Rows without one cannot be shown to anybody and are skipped.
        con.execute(
            f"""
            CREATE TEMP TABLE booked AS
            SELECT resource_id, arg_max(project_id, total) AS project_id FROM (
              SELECT r.resource_id, p.project_id, SUM(f.effective_cost) AS total
              FROM {SCHEMA}.fact_finops_cost f
              JOIN {SCHEMA}.dim_resource r ON r.resource_key = f.resource_key
              JOIN {SCHEMA}.dim_project p ON p.project_key = f.project_key
              WHERE p.project_id <> 'UNKNOWN' AND f.billing_period = (
                SELECT max(f2.billing_period) FROM {SCHEMA}.fact_finops_cost f2
                WHERE f2.resource_key = f.resource_key)
              GROUP BY ALL
            ) GROUP BY resource_id
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE resolved AS
            SELECT s.*, coalesce(s.project_id, b.project_id) AS resolved_project
            FROM stg s LEFT JOIN booked b USING (resource_id)
            """
        )
        unattributed = int(con.execute(
            "SELECT COUNT(*) FROM resolved WHERE resolved_project IS NULL"
        ).fetchone()[0])  # fmt: skip
        if unattributed:
            report.issues.append(Issue(
                "no_project", "warning",
                "No project given and no cost booked to the resource: skipped",
                unattributed,
            ))  # fmt: skip
        unknown = int(con.execute(
            f"SELECT COUNT(*) FROM resolved WHERE resolved_project IS NOT NULL AND "
            f"resolved_project NOT IN (SELECT project_id FROM {SCHEMA}.dim_project)"
        ).fetchone()[0])  # fmt: skip
        if unknown:
            report.issues.append(Issue(
                "unknown_project", "error", "project_id not in the project register", unknown,
            ))  # fmt: skip
            return False
        if dry_run:
            return False
        con.execute("BEGIN")
        con.execute(f"DELETE FROM {SCHEMA}.vendor_recommendation_source WHERE source = ?", [source])
        con.execute(
            f"""
            INSERT INTO {SCHEMA}.vendor_recommendation_source BY NAME
            SELECT recommendation_id, ? AS source, upper(provider) AS provider, account_id,
                   resource_id, resolved_project AS project_id, recommendation_type,
                   recommended_action, coalesce(current_configuration, '') AS
                   current_configuration, coalesce(recommended_configuration, '') AS
                   recommended_configuration,
                   CAST(utilization_p95_pct AS DECIMAL(5,2)) AS utilization_p95_pct,
                   CAST({_amount("estimated_monthly_savings")} AS DECIMAL(18,2))
                     AS estimated_monthly_savings,
                   upper(currency) AS currency,
                   TRY_CAST(commitment_term_months AS INTEGER) AS commitment_term_months,
                   CAST(generated_date AS DATE) AS generated_date,
                   coalesce(status, 'open') AS status
            FROM resolved WHERE resolved_project IS NOT NULL
            """,
            [source],
        )
        report.loaded = report.rows - unattributed
        _identity_rates(con, "SELECT DISTINCT strftime(generated_date, '%Y-%m') "
                             f"FROM {SCHEMA}.vendor_recommendation_source")  # fmt: skip
        _rebuild(con, "vendor_recommendation", "strftime(s.generated_date, '%Y-%m')",
                 ("estimated_monthly_savings",))  # fmt: skip
        con.execute("COMMIT")
        con.execute("CHECKPOINT")
        return True

    report.applied = _working_copy(gold_path, apply)
    return report


def load_coverage(
    gold_path: Path | str, *, file: Path | str, dry_run: bool = False
) -> OptimizationReport:
    """Replace the coverage rows of every provider and month in the file."""
    gold_path, file = Path(gold_path), Path(file)
    if not gold_path.exists():
        raise IngestionError(f"No Gold file at {gold_path}")
    if not file.is_file():
        raise IngestionError(f"File not found: {file}")
    report = OptimizationReport("coverage")
    providers = ", ".join(f"'{p}'" for p in ALL_PROVIDERS)

    def pct(column: str) -> str:
        return (f"TRY_CAST({column} AS DOUBLE) IS NULL "
                f"OR TRY_CAST({column} AS DOUBLE) NOT BETWEEN 0 AND 100")  # fmt: skip

    def apply(con: duckdb.DuckDBPyConnection) -> bool:
        _stage(con, file, COVERAGE_COLUMNS)
        _check(con, report, [
            ("missing_value", "error", "An empty required column",
             " OR ".join(f"{c} IS NULL" for c in COVERAGE_COLUMNS)),
            ("unknown_provider", "error", f"provider not one of {ALL_PROVIDERS}",
             f"upper(provider) NOT IN ({providers})"),
            ("bad_period", "error", "billing_period is not YYYY-MM",
             "NOT regexp_full_match(coalesce(billing_period, ''), '[0-9]{4}-(0[1-9]|1[0-2])')"),
            ("bad_date", "error", "term_start or term_end is not a date, or ends before it starts",
             "TRY_CAST(term_start AS DATE) IS NULL OR TRY_CAST(term_end AS DATE) IS NULL "
             "OR TRY_CAST(term_end AS DATE) < TRY_CAST(term_start AS DATE)"),
            ("unreadable_amount", "error", "committed_amount or used_amount is not a number >= 0",
             f"{_amount('committed_amount')} IS NULL OR {_amount('used_amount')} IS NULL "
             f"OR {_amount('committed_amount')} < 0 OR {_amount('used_amount')} < 0"),
            ("unreadable_percent", "error", "utilization_pct or coverage_pct not in 0..100",
             f"{pct('utilization_pct')} OR {pct('coverage_pct')}"),
            ("inconsistent_utilization", "error",
             "utilization_pct differs from used_amount / committed_amount by more than 0.5",
             f"{_amount('committed_amount')} > 0 AND abs(TRY_CAST(utilization_pct AS DOUBLE) - "
             f"100 * {_amount('used_amount')} / {_amount('committed_amount')}) > 0.5"),
            ("duplicate_row", "error", "A commitment listed twice for the same month",
             "(billing_period, provider, commitment_id, scope_account_id) IN (SELECT "
             "(billing_period, provider, commitment_id, scope_account_id) FROM stg "
             "GROUP BY ALL HAVING COUNT(*) > 1)"),
            ("no_fx_rate", "error", f"No rate to {REPORTING_CURRENCY} for the month",
             _rate_missing("stg.billing_period")),
        ])  # fmt: skip
        if report.errors or dry_run:
            return False
        con.execute("BEGIN")
        con.execute(
            f"""
            DELETE FROM {SCHEMA}.ref_commitment_coverage_source c
            WHERE EXISTS (SELECT 1 FROM stg WHERE stg.billing_period = c.billing_period
                          AND upper(stg.provider) = c.provider)
            """
        )
        con.execute(
            f"""
            INSERT INTO {SCHEMA}.ref_commitment_coverage_source BY NAME
            SELECT billing_period, upper(provider) AS provider, commitment_id, commitment_type,
                   scope_account_id, CAST(term_start AS DATE) AS term_start,
                   CAST(term_end AS DATE) AS term_end,
                   CAST({_amount("committed_amount")} AS DECIMAL(18,2)) AS committed_amount,
                   CAST({_amount("used_amount")} AS DECIMAL(18,2)) AS used_amount,
                   CAST(utilization_pct AS DECIMAL(5,2)) AS utilization_pct,
                   CAST(coverage_pct AS DECIMAL(5,2)) AS coverage_pct,
                   upper(currency) AS currency
            FROM stg
            """
        )
        report.loaded = report.rows
        _identity_rates(con, "SELECT DISTINCT billing_period "
                             f"FROM {SCHEMA}.ref_commitment_coverage_source")  # fmt: skip
        _rebuild(con, "ref_commitment_coverage", "s.billing_period",
                 ("committed_amount", "used_amount"))  # fmt: skip
        con.execute("COMMIT")
        con.execute("CHECKPOINT")
        return True

    report.applied = _working_copy(gold_path, apply)
    return report


def _identity_rates(con: duckdb.DuckDBPyConnection, months_sql: str) -> None:
    """A rate of 1 from the reporting currency to itself, for every month used."""
    con.execute(
        f"""
        INSERT INTO {SCHEMA}.ref_fx_rate BY NAME
        SELECT m.month AS billing_period, '{REPORTING_CURRENCY}' AS from_currency,
               '{REPORTING_CURRENCY}' AS to_currency, CAST(1 AS DECIMAL(10,4)) AS rate,
               'reporting currency' AS rate_source
        FROM ({months_sql}) m(month)
        WHERE NOT EXISTS (SELECT 1 FROM {SCHEMA}.ref_fx_rate x
                          WHERE x.billing_period = m.month
                            AND x.from_currency = '{REPORTING_CURRENCY}')
        """
    )


def _rebuild(
    con: duckdb.DuckDBPyConnection, table: str, period_sql: str, money: tuple[str, ...]
) -> None:
    """The table the agent reads, in the reporting currency, from its source table."""
    con.execute(f"DROP TABLE {SCHEMA}.{table}")
    con.execute(convert_sql(table, period_sql, money))
    missing = con.execute(
        f"SELECT COUNT(*) FROM {SCHEMA}.{table} WHERE fx_rate IS NULL"
    ).fetchone()[0]
    if missing:
        raise IngestionError(f"{missing} rows of {table} have no exchange rate")
