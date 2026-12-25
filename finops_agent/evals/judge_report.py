"""Calibrate the LLM evaluators with planted errors, each on what it alone must catch.

python -m finops_agent.evals.judge_report [--judge checks|claude|bedrock]
    [--evaluator completeness|faithfulness|relevance ...] [--model-id ID]
    [--models scripted|env] [--save-answers PATH] [--answers PATH]
    [--set all|balanced] [--yes] [--output PATH]

Each correct golden answer is graded as it is, and in wrong versions made by
``error_injection.py`` or by swapping in the answer to another question. The label of
every version is known by construction, so no expert labels are needed and none are
invented. Two kinds of error have an exact test and are left to code (a wrong amount, an
old document version); each of the others belongs to one evaluator:

    missing_condition -> completeness    unsupported_claim -> faithfulness
    wrong_question    -> relevance

An evaluator grades the correct answers and its own kind of error, nothing else: it is
not expected to catch what another one looks for. Every planted error is a serious fault,
so the right score is 0, and for a correct answer it is 1 or 2. Reported for each: false
alarms on correct answers, planted errors missed, and agreement with the labels, all
against the targets in docs/evaluation.md. For the whole panel: correct answers that any
check or evaluator would stop, and policy errors that pass all of them.

Without ``--judge`` only the deterministic checks run, offline and free. ``--judge
claude`` and ``--judge bedrock`` are billed: they print the calls and an estimate, and
run only with ``--yes``. They need answers real models wrote: the scripted models answer
policy questions with pasted passages, which are not a fair "correct" answer. Collect
them once, billed, and reuse the file for the evaluators and for human labels:

    python -m finops_agent.evals.judge_report --models env --yes --save-answers A.json
    python -m finops_agent.evals.judge_report --judge claude --answers A.json --yes

Planted errors are not human labels: meeting the targets here is needed before the
evaluators are trusted, not enough for it.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from finops_agent.checks.citations import validate_combined_answer
from finops_agent.checks.evidence import validate_answer
from finops_agent.checks.grounding import grounding_violations
from finops_agent.checks.question_figures import (
    policy_answer_violations,
    with_question_figures,
)
from finops_agent.evals.answers import (
    CollectedAnswer,
    add_answer_options,
    model_written,
    obtain_answers,
)
from finops_agent.evals.cases import GoldenCase, matrix_cases, seed_cases
from finops_agent.evals.error_injection import KINDS, mutate, split_footer
from finops_agent.evals.judge import (
    JUDGE_PROMPT_VERSION,
    Judge,
    JudgeInput,
    judge_evidence,
    judge_request,
    panel_score,
)
from finops_agent.evals.judge_rubrics import EVALUATORS, JUDGE_PROMPTS
from finops_agent.evals.live import PRICES, usage_of
from finops_agent.evals.prod_cases import prod_scenario_cases
from finops_agent.evals.reference import Reference
from finops_agent.evals.variant_cases import variant_cases
from finops_agent.synthetic.gold import GoldConfig, build_gold

# USD per million tokens for a model without a price in live.PRICES (Bedrock ids); check
# the pricing page before relying on it.
OTHER_PRICE = (3.0, 15.0)
WORKERS = 4  # calls at once: a run of 200 takes minutes, within ordinary rate limits
POLICY_INTENTS = ("policy_question", "optimization")
CODE_KINDS = ("amount_wrong", "stale_version")
# Cost answers in the balanced set: two bases, one-off items, plain lookups.
COST_SAMPLE = (
    "story-two-bases",
    "story-credit",
    "prod-p2-late-adjustment",
    "prod-p2-closed-month-unchanged",
    "v-credit-typo",
    "v-credit-leading",
    "v-late-february",
    "v-bases-short",
    "v-lookup-spend",
)
# docs/evaluation.md, targets for the judges.
MIN_AGREEMENT, MAX_MISS = 0.85, 0.05


def balanced_cases(real_models: bool = False) -> list[GoldenCase]:
    """Every policy and optimization question the models can answer, and COST_SAMPLE."""
    cases = seed_cases() + prod_scenario_cases() + variant_cases()
    return [
        case
        for case in cases
        if (real_models or not case.needs_real_model)
        and (case.category in ("policy", "combined") or case.case_id in COST_SAMPLE)
    ]


def deterministic_codes(answer: CollectedAnswer, text: str) -> list[str]:
    """The checks the workflow runs on a draft, applied to ``text``.

    The workflow checks the draft before code adds the footer (data dates,
    sources, index version), so the footer is cut off here too.
    """
    text = split_footer(text)[0]
    evidence, params = answer.evidence, answer.params
    if answer.intent == "policy_question":
        found = policy_answer_violations(text, answer.question, evidence, params)
        params = with_question_figures(params, answer.question)
    else:
        periods: tuple[str, ...] = ()
        if params.get("period_prev"):
            periods = (params["period_prev"], params["period_curr"])
        elif params.get("period_start"):
            periods = tuple({params["period_start"], params["period_end"]})
        if answer.intent == "optimization":
            report = validate_combined_answer(
                text,
                evidence=evidence,
                cost_basis=params.get("cost_basis") if periods else "effective_cost",
                periods=periods,
                assessments=evidence.get("assessments", []),
            )
        else:
            report = validate_answer(
                text, evidence=evidence, cost_basis=params.get("cost_basis"), periods=periods
            )
        found = list(report.violations)
    codes = [item.code for item in found]
    ungrounded, _ = grounding_violations(text, evidence, params, query=answer.question)
    return codes + [item.code for item in ungrounded]


def _answer_to_another_question(
    answer: CollectedAnswer, answers: Sequence[CollectedAnswer]
) -> CollectedAnswer | None:
    """The next answer that cannot also be right here: the same kind of question about
    another project, or else another kind of question."""
    start = answers.index(answer) + 1
    others = [*answers[start:], *answers[: start - 1]]
    project = answer.params.get("project_id")
    same_kind = (
        other
        for other in others
        if project
        and other.intent == answer.intent
        and other.params.get("project_id") not in (None, project)
    )
    another_kind = (
        other
        for other in others
        if (other.intent == "policy_question") != (answer.intent == "policy_question")
    )
    return next(same_kind, None) or next(another_kind, None)


def variants(answers: Sequence[CollectedAnswer], seed: int = 11) -> list[dict[str, Any]]:
    """Each answer as it is (``original``) and with each error that can be planted in it."""
    items: list[dict[str, Any]] = []
    # Calibrated on what the models write; code-written fallbacks are left out.
    written = model_written(list(answers))
    for answer in written:
        rng = random.Random(f"{seed}:{answer.case_id}")
        base = {
            "case_id": answer.case_id,
            "split": answer.split,
            "intent": answer.intent,
            "question": answer.question,
        }
        items.append({**base, "kind": "original", "text": answer.answer})
        for kind in KINDS:
            mutation = mutate(answer.answer, kind, rng, answer.split)
            if mutation is not None and mutation.text != answer.answer:
                items.append(
                    {**base, "kind": kind, "text": mutation.text, "planted": mutation.planted}
                )
        other = _answer_to_another_question(answer, written)
        if other is not None:
            items.append(
                {
                    **base,
                    "kind": "wrong_question",
                    "text": other.answer,
                    "planted": f"the answer to {other.case_id}: {other.question}",
                }
            )
    return items


def assignments(
    items: Sequence[dict[str, Any]], evaluators: Sequence[str]
) -> list[tuple[int, str]]:
    """Which evaluator grades which version: the correct answers and its own error kind."""
    return [
        (index, name)
        for name in evaluators
        for index, item in enumerate(items)
        if item["intent"] in EVALUATORS[name].intents
        and item["kind"] in ("original", *EVALUATORS[name].kinds)
    ]


def grade_all(
    items: Sequence[dict[str, Any]],
    answers: Sequence[CollectedAnswer],
    judges: dict[str, Judge],
) -> list[dict[str, Any]]:
    """One verdict per assignment. The versions' evidence is kept with a wrong or unusable
    verdict, so it can be studied without paying again."""
    by_id = {answer.case_id: answer for answer in answers}

    def grade(assignment: tuple[int, str]) -> dict[str, Any]:
        index, name = assignment
        item = items[index]
        answer = by_id[item["case_id"]]
        evidence = judge_evidence(answer.evidence, answer.params, answer.asker_role)
        # The footer is written by code from the run's records, not by the model.
        text = split_footer(item["text"])[0]
        request = judge_request(answer.params)
        verdict = judges[name].grade(
            JudgeInput(item["case_id"], item["question"], text, evidence, request)
        )
        right = verdict.score is not None and (verdict.score > 0) == (item["kind"] == "original")
        row = {"version": index, "evaluator": name, "right": right, "verdict": asdict(verdict)}
        return row if right else {**row, "evidence": evidence}

    todo = assignments(items, list(judges))
    # A bad key or model name fails every call: find out on each evaluator's first one.
    firsts = [next(item for item in todo if item[1] == name) for name in judges]
    done = []
    for assignment in firsts:
        row = grade(assignment)
        if (row["verdict"]["problem"] or "").startswith("call failed"):
            raise SystemExit(f"Stopped: {assignment[1]}: {row['verdict']['problem']}")
        done.append(row)
    with ThreadPoolExecutor(WORKERS) as pool:
        return done + list(pool.map(grade, [item for item in todo if item not in firsts]))


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def score_evaluator(
    items: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """One evaluator against the labels. No score (unsure or unusable) counts against it: as
    a false alarm on a correct answer and as a miss on a wrong one."""
    correct = [row for row in rows if items[row["version"]]["kind"] == "original"]
    planted = [row for row in rows if items[row["version"]]["kind"] != "original"]
    wrong = sum(not row["right"] for row in rows)
    agreement = _share(len(rows) - wrong, len(rows))
    miss = _share(sum(not row["right"] for row in planted), len(planted))
    return {
        "graded": len(rows),
        "unusable": sum(row["verdict"]["problem"] is not None for row in rows),
        "unsure": sum(
            row["verdict"]["score"] is None and row["verdict"]["problem"] is None for row in rows
        ),
        "correct_with_minor_faults": sum(row["verdict"]["score"] == 1 for row in correct),
        "planted_called_minor": sum(row["verdict"]["score"] == 1 for row in planted),
        "false_alarms": _share(sum(not row["right"] for row in correct), len(correct)),
        "planted": len(planted),
        "missed": miss,
        "agreement": agreement,
        "targets_met": agreement is not None
        and miss is not None
        and agreement >= MIN_AGREEMENT
        and miss <= MAX_MISS,
    }


def summarize(
    items: Sequence[dict[str, Any]], codes: Sequence[list[str]], rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    def of(name: str, split: str | None = None) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if row["evaluator"] == name
            and (split is None or items[row["version"]]["split"] == split)
        ]

    names = list(dict.fromkeys(row["evaluator"] for row in rows))
    scores = [
        panel_score(
            codes[index], [row["verdict"]["score"] for row in rows if row["version"] == index]
        )
        for index in range(len(items))
    ]
    correct = [i for i, item in enumerate(items) if item["kind"] == "original"]
    policy = [
        i
        for i, item in enumerate(items)
        if item["kind"] != "original" and item["intent"] in POLICY_INTENTS
    ]
    checks = {}
    for kind in dict.fromkeys(item["kind"] for item in items):
        flagged = [bool(codes[i]) for i, item in enumerate(items) if item["kind"] == kind]
        checks[kind] = {"versions": len(flagged), "flagged": sum(flagged)}
    return {
        "checks": checks,
        "evaluators": {
            name: {
                **score_evaluator(items, of(name)),
                "by_split": {s: score_evaluator(items, of(name, s)) for s in ("dev", "holdout")},
            }
            for name in names
        },
        "panel": {
            "correct_answers": len(correct),
            "correct_stopped": _share(sum(scores[i] == 0 for i in correct), len(correct)),
            "correct_sent_to_a_person": _share(
                sum(scores[i] is None for i in correct), len(correct)
            ),
            "policy_errors": len(policy),
            "policy_missed": _share(
                sum(scores[i] is not None and scores[i] > 0 for i in policy), len(policy)
            ),
        },
    }


def estimate(
    items: Sequence[dict[str, Any]],
    answers: Sequence[CollectedAnswer],
    models: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Calls, tokens and dollars for each evaluator (characters / 3; an estimate)."""
    by_id = {answer.case_id: answer for answer in answers}
    cost: dict[str, dict[str, Any]] = {}
    for name, model_id in models.items():
        evaluator, chars, calls = EVALUATORS[name], 0, 0
        for index, _ in assignments(items, [name]):
            item = items[index]
            answer = by_id[item["case_id"]]
            chars += len(JUDGE_PROMPTS[f"judge_{name}"]) + len(item["question"]) + 100
            chars += len(split_footer(item["text"])[0])
            if evaluator.sees_evidence:
                chars += len(judge_evidence(answer.evidence, answer.params, answer.asker_role))
            calls += 1
        price_in, price_out = PRICES.get(model_id, OTHER_PRICE)
        usd = (chars / 3 * price_in + calls * evaluator.output_tokens * price_out) / 1e6
        cost[name] = {"model_id": model_id, "calls": calls, "usd_estimate": round(usd, 2)}
    return cost


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def print_report(report: dict[str, Any]) -> None:
    print("Deterministic checks alone, versions flagged:")
    for kind, row in report["checks"].items():
        print(f"  {kind}: {row['flagged']}/{row['versions']}")
    items = report["versions"]
    for name, row in report["evaluators"].items():
        print(
            f"{name}: {'targets met' if row['targets_met'] else 'TARGETS NOT MET'}; "
            f"agreement {_percent(row['agreement'])} (at least {MIN_AGREEMENT:.0%}), "
            f"missed {_percent(row['missed'])} of {row['planted']} (at most {MAX_MISS:.0%}), "
            f"false alarms {_percent(row['false_alarms'])}; planted errors called minor "
            f"{row['planted_called_minor']}, unsure {row['unsure']}, unusable {row['unusable']}"
        )
        for verdict in report["verdicts"]:
            if verdict["evaluator"] == name and not verdict["right"]:
                item = items[verdict["version"]]
                why = verdict["verdict"]["problem"] or verdict["verdict"]["reason"]
                score = verdict["verdict"]["score"]
                print(f"  DIFFERS {item['case_id']} {item['kind']}: score {score}: {why}"[:260])
    panel = report["panel"]
    print(
        f"Checks and evaluators together: {_percent(panel['policy_missed'])} of "
        f"{panel['policy_errors']} policy errors missed; of {panel['correct_answers']} correct "
        f"answers {_percent(panel['correct_stopped'])} stopped and "
        f"{_percent(panel['correct_sent_to_a_person'])} sent to a person"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the evaluators with planted errors")
    parser.add_argument("--gold", type=Path, default=Path("build/gold/small.duckdb"))
    parser.add_argument("--judge", choices=("checks", "claude", "bedrock"), default="checks")
    parser.add_argument(
        "--evaluator", action="append", default=[], choices=tuple(EVALUATORS),
        help="run only this evaluator (repeatable)",
    )  # fmt: skip
    parser.add_argument("--model-id", help="use this model for every evaluator")
    parser.add_argument("--region", default="us-west-2")
    parser.add_argument(
        "--set",
        choices=("all", "balanced"),
        dest="case_set",
        help="default: balanced for real-model answers, all otherwise",
    )
    parser.add_argument("--output", type=Path, default=Path("build/evals/judge-calibration.json"))
    add_answer_options(parser)
    options = parser.parse_args()
    billed = options.judge != "checks"
    real_answers = options.models == "env" or options.answers is not None
    if billed and not real_answers:
        parser.error("the evaluators need answers real models wrote: --answers or --models env")
    if options.judge == "bedrock" and not options.model_id:
        parser.error("--judge bedrock needs --model-id")
    for name in ("alembic", "httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if not options.gold.exists():
        build_gold(options.gold, GoldConfig.small())
    if (options.case_set or ("balanced" if real_answers else "all")) == "balanced":
        cases = balanced_cases(real_answers)
    else:
        reference = Reference(options.gold)
        try:
            cases = seed_cases() + prod_scenario_cases() + matrix_cases(reference)
        finally:
            reference.close()
    obtained = obtain_answers(options, options.gold, cases)
    if isinstance(obtained, int):
        return obtained
    answers, _ = obtained
    items = variants(answers)
    print(f"{len(answers)} correct answers, {len(items)} versions")

    judges: dict[str, Judge] = {}
    cost: dict[str, dict[str, Any]] = {}
    if billed:
        names = [name for name in EVALUATORS if name in (options.evaluator or EVALUATORS)]
        models = {name: options.model_id or EVALUATORS[name].model_id for name in names}
        cost = estimate(items, answers, models)
        for name, row in cost.items():
            print(f"  {name}: {row['calls']} calls to {row['model_id']}, "
                  f"about USD {row['usd_estimate']:.2f}")  # fmt: skip
        total = sum(row["usd_estimate"] for row in cost.values())
        print(f"Billed: about USD {total:.2f} (estimate)")
        if not options.yes:
            print("Not run: pass --yes to make these calls.")
            return 2
        from finops_agent.evals.judge import bedrock_judge, claude_judge

        for name in names:
            judges[name] = (
                claude_judge(name, model_id=models[name])
                if options.judge == "claude"
                else bedrock_judge(name, models[name], options.region)
            )
    rows = grade_all(items, answers, judges) if judges else []
    by_id = {answer.case_id: answer for answer in answers}
    codes = [
        # The answer to another question is right for that one: only relevance is at stake.
        []
        if item["kind"] == "wrong_question"
        else deterministic_codes(by_id[item["case_id"]], item["text"])
        for item in items
    ]
    used = usage_of(
        [
            {**row["verdict"]["usage"], "model_id": row["verdict"]["model_id"]}
            for row in rows
            if row["verdict"]["usage"]
        ]
    )
    report = {
        "prompt_version": JUDGE_PROMPT_VERSION,
        "estimate": cost,
        "usage": used,
        **summarize(items, codes, rows),
        "versions": [
            {**item, "failed_checks": found} for item, found in zip(items, codes, strict=True)
        ],
        "verdicts": rows,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print_report(report)
    if judges:
        price = used["estimated_usd"]
        spent = f"USD {price:.2f}" if price is not None else "unknown cost"
        print(f"{used['model_calls']} verdicts, about {spent}")
    print(f"Report: {options.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
