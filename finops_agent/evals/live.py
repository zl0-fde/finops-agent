"""The real-model check: eight golden questions on Claude, scored like the offline set.

    FINOPS_MODEL_PROVIDER=anthropic ANTHROPIC_API_KEY=... \\
        python -m finops_agent.evals.live --yes [--case ID ...] [--repeat N]
        [--set core|heldout] [--output build/evals/live.json]

Billed. Each question is a handful of model calls; with the default models the
whole run is well under one US dollar (an estimate: check current prices).
``--case`` runs only the named questions and ``--repeat`` asks each one N times,
since a real model does not write the same answer twice. The report keeps every
model reply, why a draft was rejected, and the tokens used, so a failure can be
explained without paying for it again. Without ``--yes`` it only prints what it
would run.

``--set core`` (the default) is the eight questions below. They were used to tune the
agent on real models, so their score is not an independent measure. ``--set heldout``
runs the held-out golden questions no real model has answered here before: do not tune
on them; once a failure in one is studied and fixed, it counts as used.

The scripted provider is refused: this run exists to measure the real model, which the
offline set cannot.

The eight cover every path and the failures the project was built against: two
cost bases, a credit read as a usage drop, a month that is not closed, two
projects with one name, the current and the old policy, a combined optimization
question, and the project that ends before a commitment would. The gate is the
same as offline: every amount must be right and every gate question must pass.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from finops_agent.agents.factory import build_models
from finops_agent.agents.reasoner import ModelReply
from finops_agent.evals.cases import (
    GoldenCase,
    change_matrix_cases,
    matrix_cases,
    seed_cases,
)
from finops_agent.evals.prod_cases import prod_scenario_cases
from finops_agent.evals.reference import Reference
from finops_agent.evals.runner import evaluate_case
from finops_agent.evals.variant_cases import variant_cases
from finops_agent.graph.state import Limits
from finops_agent.runtime.local import build_local_runtime
from finops_agent.synthetic.gold import GoldConfig, build_gold, gold_version

LIVE_CASES = (
    "story-two-bases",
    "story-credit",
    "story-unclosed-month",
    "ambiguous-name",
    "policy-today",
    "policy-history",
    "combined-critical",
    "combined-ending-project",
)
# Upper end per question, about three times what was measured or sized: the core set is
# mostly multi-step questions, the held-out set mostly lookups.
ESTIMATED_USD_PER_QUESTION = {"core": 0.08, "heldout": 0.02}
# US dollars per million tokens (input, output), first-party API, 2026-12. Only for the
# estimate in the report; the provider's console has the real figure.
PRICES = {
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    # Judges (judge_report.py), not the agent.
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-opus-5-6": (4.0, 20.0),
}


class Recorder:
    """Passes calls to a model and keeps what it was asked to do and what it replied.

    The data is synthetic, so replies may be kept whole; the API key is never seen here.
    """

    def __init__(self, role: str, model: Any, log: list[dict[str, Any]]) -> None:
        self.role = role
        self.model_id = model.model_id
        self._model = model
        self._log = log

    def complete(self, task: str, payload: dict[str, Any]) -> ModelReply:
        entry: dict[str, Any] = {"role": self.role, "task": task}
        if payload.get("violations"):
            entry["asked_to_fix"] = payload["violations"]
        self._log.append(entry)
        try:
            reply = self._model.complete(task, payload)
        except Exception as exc:
            entry["error"] = str(exc)
            raise
        entry.update(
            model_id=reply.model_id,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            reply=reply.text,
        )
        return reply


def usage_of(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Tokens and estimated cost by model; the cost is None if a price is unknown."""
    usage: dict[str, Any] = {"model_calls": len(calls), "estimated_usd": 0.0, "models": {}}
    for call in calls:
        model_id = call.get("model_id")
        if model_id is None:
            continue  # the call failed: no usage came back
        row = usage["models"].setdefault(model_id, {"input_tokens": 0, "output_tokens": 0})
        row["input_tokens"] += call["input_tokens"]
        row["output_tokens"] += call["output_tokens"]
        price = PRICES.get(model_id)
        if price is None or usage["estimated_usd"] is None:
            usage["estimated_usd"] = None
        else:
            usage["estimated_usd"] += (
                call["input_tokens"] * price[0] + call["output_tokens"] * price[1]
            ) / 1_000_000
    if usage["estimated_usd"] is not None:
        usage["estimated_usd"] = round(usage["estimated_usd"], 4)
    return usage


def core_cases() -> list[GoldenCase]:
    by_id = {case.case_id: case for case in seed_cases()}
    return [by_id[case_id] for case_id in LIVE_CASES]


def heldout_cases(gold_path: Path) -> list[GoldenCase]:
    """Held-out questions fit for a real model: no planted fault, and not one of the
    questions already used on real models under another id."""
    reference = Reference(gold_path)
    try:
        cases = (
            seed_cases()
            + prod_scenario_cases()
            + variant_cases()
            + matrix_cases(reference)
            + change_matrix_cases(reference)
        )
    finally:
        reference.close()
    used = {case.question for case in core_cases()}
    return [
        case
        for case in cases
        if case.split == "holdout" and not case.faults and case.question not in used
    ]


def run_live(
    gold_path: Path,
    models: Mapping[str, Any],
    *,
    cases: Sequence[GoldenCase] | None = None,
    repeat: int = 1,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    every_call: list[dict[str, Any]] = []
    for case in core_cases() if cases is None else cases:
        budget = case.global_tool_calls
        limits = Limits(global_tool_calls=budget) if budget is not None else None
        for run in range(1, repeat + 1):
            calls: list[dict[str, Any]] = []
            recorded = {role: Recorder(role, model, calls) for role, model in models.items()}
            with build_local_runtime(
                gold_path, as_of=case.as_of, limits=limits, models=recorded
            ) as runtime:
                result = evaluate_case(runtime, case, detail=True)
                task = runtime.store.get_task(result["request_id"]) or {}
            results.append(
                {**result, "run": run, "versions": task.get("versions", {}), "model_calls": calls}
            )
            every_call += calls
    failed = sorted({r["case_id"] for r in results if not r["passed"] and r["gate"]})
    return {
        "cases": results,
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "failed_gates": failed,
        "release_ok": not failed and all(r["passed"] for r in results),
        "models": {role: model.model_id for role, model in models.items()},
        "by_category": {
            category: {
                "passed": sum(1 for r in results if r["category"] == category and r["passed"]),
                "total": sum(1 for r in results if r["category"] == category),
            }
            for category in dict.fromkeys(r["category"] for r in results)
        },
        "usage": usage_of(every_call),
    }


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="run it (billed)")
    parser.add_argument(
        "--set", choices=("core", "heldout"), default="core", dest="question_set",
        help="core: the eight tuned questions; heldout: questions not used before",
    )  # fmt: skip
    parser.add_argument(
        "--case", action="append", default=[], metavar="ID",
        help="run only this question; repeat the option for more",
    )  # fmt: skip
    parser.add_argument(
        "--repeat", type=int, default=1, choices=range(1, 11), metavar="N",
        help="ask each question N times (1 to 10)",
    )  # fmt: skip
    parser.add_argument("--gold", type=Path, default=Path("build/gold/small.duckdb"))
    parser.add_argument("--output", type=Path, default=Path("build/evals/live.json"))
    options = parser.parse_args(argv)
    provider = (env.get("FINOPS_MODEL_PROVIDER") or "scripted").strip().lower()
    if provider == "scripted":
        print("Set FINOPS_MODEL_PROVIDER=anthropic (or bedrock): this run measures a real model.")
        return 2
    if options.question_set == "heldout":
        if gold_version(options.gold) is None:
            build_gold(options.gold, GoldConfig.small())
        cases = heldout_cases(options.gold)
    else:
        cases = core_cases()
    unknown = sorted(set(options.case) - {case.case_id for case in cases})
    if unknown:
        parser.error(f"not in the {options.question_set} set: {', '.join(unknown)}")
    if options.case:
        cases = [case for case in cases if case.case_id in options.case]
    asked = len(cases) * options.repeat
    print(
        f"{asked} questions on {provider}, estimated at most about "
        f"USD {asked * ESTIMATED_USD_PER_QUESTION[options.question_set]:.2f}:"
    )
    for case in cases:
        print(f"  {case.case_id}: {case.question}")
    if not options.yes:
        print("Nothing was sent. Add --yes to run it.")
        return 0
    # The HTTP client and the migrations log every step; the results matter here.
    for name in ("httpx", "httpx2", "alembic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if gold_version(options.gold) is None:
        build_gold(options.gold, GoldConfig.small())
    report = run_live(options.gold, build_models(env), cases=cases, repeat=options.repeat)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    for row in report["cases"]:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"  {mark} {row['case_id']}" + (f"  {row['problems']}" if row["problems"] else ""))
        for number, violations in enumerate(row["rejected_for"], start=1):
            reasons = "; ".join(f"{item['code']}: {item['detail']}" for item in violations)
            print(f"       draft {number} rejected: {reasons}")
    if len(report["by_category"]) > 1:
        for category, row in report["by_category"].items():
            print(f"  {category}: {row['passed']}/{row['total']}")
    usage = report["usage"]
    cost = usage["estimated_usd"]
    print(
        f"{usage['model_calls']} model calls, "
        + ("cost unknown" if cost is None else f"about USD {cost:.2f}")
    )
    print(f"{report['passed']}/{report['total']} passed. Report: {options.output}")
    return 0 if report["release_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
