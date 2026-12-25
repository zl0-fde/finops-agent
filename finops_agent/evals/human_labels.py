"""Meta-evaluation: do the LLM evaluators agree with a person?

    python -m finops_agent.evals.human_labels sheet --answers A.json   # writes a web page
    python -m finops_agent.evals.human_labels compare --labels labels.json --report R.json

Planted errors show that an evaluator finds errors a script can make. Only a person can
say whether it judges as people do. ``sheet`` picks the same number of questions for each
evaluator, half on answers as they were written and half on versions with a planted error,
and writes them, shuffled, to one HTML file that works offline. The page does not say what
the evaluator decided or whether an error was planted, so the labels are independent.
``compare`` sets them against the verdicts in a ``judge_report`` file, with the targets in
docs/evaluation.md. Neither calls a model.

A labels file names its ``rater``. Labels by an AI agent are useful, but they are not
human labels: the agent may share the evaluators' blind spots, so the report says who
labelled. A full calibration needs a person's labels.

The same labels also test the planted labels themselves: a planted error the
person passes, or a "correct" answer the person fails, is listed for a second look.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from finops_agent.evals.answers import CollectedAnswer, load_answers
from finops_agent.evals.error_injection import split_footer
from finops_agent.evals.judge import judge_evidence, judge_request
from finops_agent.evals.judge_report import (
    MAX_MISS,
    MIN_AGREEMENT,
    assignments,
    balanced_cases,
    variants,
)
from finops_agent.evals.judge_rubrics import EVALUATORS
from finops_agent.evals.metrics import weighted_kappa

PER_EVALUATOR = 16
PAGE = Path(__file__).with_name("label_page.html")
# What the person can choose, and the score an evaluator would give for it.
SCORES = {"none": 2, "minor": 1, "serious": 0, "unsure": None}


def label_id(evaluator: str, item: dict[str, Any]) -> str:
    """Names one question without giving away what kind of version it is. It covers the
    text, so labels made on other answers never match."""
    key = json.dumps([evaluator, item["case_id"], item["kind"], item["text"]])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def select(
    answers: Sequence[CollectedAnswer], per_evaluator: int = PER_EVALUATOR, seed: int = 5
) -> list[tuple[str, dict[str, Any]]]:
    """(evaluator, version) pairs, half correct and half planted for each evaluator."""
    items = variants(answers)
    rng = random.Random(seed)
    chosen: list[tuple[str, dict[str, Any]]] = []
    for name in EVALUATORS:
        graded = [items[index] for index, _ in assignments(items, [name])]
        for planted in (False, True):
            group = [item for item in graded if (item["kind"] != "original") == planted]
            picked = rng.sample(group, min(per_evaluator // 2, len(group)))
            chosen += [(name, item) for item in picked]
    rng.shuffle(chosen)
    return chosen


def sheet(answers: Sequence[CollectedAnswer], per_evaluator: int = PER_EVALUATOR) -> str:
    by_id = {answer.case_id: answer for answer in answers}
    cards = []
    for name, item in select(answers, per_evaluator):
        answer = by_id[item["case_id"]]
        evidence = judge_evidence(answer.evidence, answer.params, answer.asker_role)
        cards.append(
            {
                "id": label_id(name, item),
                "evaluator": name,
                "question": item["question"],
                "request": judge_request(answer.params),
                "answer": split_footer(item["text"])[0],
                "evidence": evidence if EVALUATORS[name].sees_evidence else None,
            }
        )
    data = json.dumps(cards, ensure_ascii=False).replace("<", "\\u003c")
    return PAGE.read_text(encoding="utf-8").replace("/*CARDS*/[]", data)


def compare(labels: dict[str, str], report: dict[str, Any]) -> dict[str, Any]:
    """Each evaluator against the person, on what decides: is there a serious fault?

    The person's ``unsure`` is left out and counted. An evaluator without a score (unsure or
    unusable) disagrees, and misses the fault where the person found a serious one. ``kappa``
    compares the three levels, where both gave one."""
    unknown = sorted({value for value in labels.values() if value not in SCORES})
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; expected {tuple(SCORES)}")
    versions = report["versions"]
    verdicts = {
        label_id(row["evaluator"], versions[row["version"]]): row for row in report["verdicts"]
    }
    result: dict[str, Any] = {
        "labels": len(labels),
        "without_a_verdict": sum(key not in verdicts for key in labels),
        "evaluators": {},
        "disagreements": [],
        "planted_labels_in_doubt": [],
    }
    for name in EVALUATORS:
        pairs: list[tuple[int, int | None]] = []
        unsure = 0
        for key, label in labels.items():
            row = verdicts.get(key)
            if row is None or row["evaluator"] != name:
                continue
            person = SCORES[label]
            if person is None:
                unsure += 1
                continue
            item, verdict = versions[row["version"]], row["verdict"]
            score = verdict["score"]
            pairs.append((person, score))
            about = {"evaluator": name, "case_id": item["case_id"], "kind": item["kind"]}
            if score is None or (score == 0) != (person == 0):
                why = verdict["problem"] or verdict["reason"]
                result["disagreements"].append(
                    {**about, "person": label, "evaluator_score": score, "why": why}
                )
            if (person == 0) != (item["kind"] != "original"):
                result["planted_labels_in_doubt"].append({**about, "person": label})
        if not pairs:
            continue
        agreed = sum(b is not None and (a == 0) == (b == 0) for a, b in pairs)
        serious = [b for a, b in pairs if a == 0]
        missed = sum(b != 0 for b in serious)
        both = [(str(a), str(b)) for a, b in pairs if b is not None]
        result["evaluators"][name] = {
            "labels": len(pairs),
            "unsure": unsure,
            "agreement": round(agreed / len(pairs), 4),
            "same_level": sum(a == b for a, b in pairs),
            "kappa": round(weighted_kappa(*zip(*both, strict=True), "012"), 4) if both else None,
            "serious": len(serious),
            "missed": missed,
            "targets_met": bool(serious)
            and agreed / len(pairs) >= MIN_AGREEMENT
            and missed / len(serious) <= MAX_MISS,
        }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the evaluators with a person's labels")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("sheet", help="write the labelling page")
    make.add_argument("--answers", type=Path, required=True)
    make.add_argument("--per-evaluator", type=int, default=PER_EVALUATOR)
    make.add_argument("--output", type=Path, default=Path("build/evals/label.html"))
    check = commands.add_parser("compare", help="labels against the evaluators' verdicts")
    check.add_argument("--labels", type=Path, required=True)
    check.add_argument("--report", type=Path, required=True)
    check.add_argument("--output", type=Path, default=Path("build/evals/meta-evaluation.json"))
    options = parser.parse_args(argv)
    options.output.parent.mkdir(parents=True, exist_ok=True)

    if options.command == "sheet":
        answers = load_answers(options.answers, balanced_cases(real_models=True))
        options.output.write_text(sheet(answers, options.per_evaluator), encoding="utf-8")
        print(f"{len(select(answers, options.per_evaluator))} questions to label: {options.output}")
        return 0

    labelled = json.loads(options.labels.read_text(encoding="utf-8"))
    rater = labelled.get("rater", "unknown")
    report = json.loads(options.report.read_text(encoding="utf-8"))
    result = {"rater": rater, **compare(labelled["labels"], report)}
    print(f"Labelled by: {rater}")
    if rater != "person":
        print("Not human labels: a first indication, not a full calibration.")
    options.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, row in result["evaluators"].items():
        print(
            f"{name}: {'targets met' if row['targets_met'] else 'TARGETS NOT MET'}; agreement "
            f"{row['agreement']:.1%} of {row['labels']} (at least {MIN_AGREEMENT:.0%}), kappa "
            f"{row['kappa']}, missed {row['missed']} of {row['serious']} serious faults, "
            f"unsure {row['unsure']}"
        )
    for row in result["disagreements"]:
        about = f"{row['evaluator']} {row['case_id']} {row['kind']}: person {row['person']}"
        print(f"  DIFFERS {about}; evaluator {row['evaluator_score']}: {row['why']}"[:260])
    for row in result["planted_labels_in_doubt"]:
        print(f"  CHECK THE LABEL {row['evaluator']} {row['case_id']} {row['kind']}: "
              f"person {row['person']}")  # fmt: skip
    if result["without_a_verdict"]:
        print(f"{result['without_a_verdict']} labels have no verdict in this report")
    print(f"Report: {options.output}")
    return 0 if result["evaluators"] else 1


if __name__ == "__main__":
    sys.exit(main())
