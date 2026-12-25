"""Meta-evaluation: the labelling page is blind, and the comparison counts honestly."""

import json
import re
from pathlib import Path

import pytest

from finops_agent.evals.answers import CollectedAnswer
from finops_agent.evals.human_labels import SCORES, compare, label_id, main, select, sheet
from finops_agent.evals.judge_report import assignments, variants
from finops_agent.evals.judge_rubrics import EVALUATORS


def _answer(number, intent):
    text = f"PRJ-{number} is fine </script>. It needs approval before use [POL-X v2.0]."
    return CollectedAnswer(f"case-{number}", "x", "dev", intent, f"Question {number}?", text,
                           {"notes": ["A note."]}, {"project_id": f"PRJ-{number}"})  # fmt: skip


ANSWERS = [_answer(n, "policy_question" if n % 2 else "simple_lookup") for n in range(20)]


def _cards(page):
    [data] = re.findall(r"^const CARDS = (.*);$", page, re.M)
    return json.loads(data)


def test_the_page_asks_each_evaluators_question_and_gives_nothing_away():
    page = sheet(ANSWERS, per_evaluator=8)
    cards = _cards(page)
    counts = {name: sum(card["evaluator"] == name for card in cards) for name in EVALUATORS}
    assert counts == dict.fromkeys(EVALUATORS, 8)
    for card in cards:
        assert set(card) == {"id", "evaluator", "question", "request", "answer", "evidence"}
        assert (card["evidence"] is not None) == EVALUATORS[card["evaluator"]].sees_evidence
    data = json.dumps(cards)
    assert not any(word in data for word in ("original", "planted", "missing_condition"))
    assert page.count("</script>") == 1  # text from an answer cannot end the script
    assert page == sheet(ANSWERS, per_evaluator=8)  # the same page every time


def _report(verdict_of):
    items = variants(ANSWERS)
    rows = [
        {"version": index, "evaluator": name, "verdict": verdict_of(name, items[index])}
        for index, name in assignments(items, list(EVALUATORS))
    ]
    return {"versions": items, "verdicts": rows}


def _verdict(score, problem=None):
    return {"score": score, "problem": problem, "reason": "because"}


def _right(name, item):
    return _verdict(2 if item["kind"] == "original" else 0)


def _truth(item):
    return "none" if item["kind"] == "original" else "serious"


def test_an_evaluator_that_agrees_with_the_person_meets_the_targets():
    labels = {label_id(name, item): _truth(item) for name, item in select(ANSWERS, 8)}
    result = compare(labels, _report(_right))
    assert result["labels"] == 24 and result["without_a_verdict"] == 0
    for row in result["evaluators"].values():
        assert row["agreement"] == row["kappa"] == 1.0 and row["targets_met"]
        assert (row["labels"], row["serious"], row["missed"]) == (8, 4, 0)
    assert not result["disagreements"] and not result["planted_labels_in_doubt"]


def test_a_blind_evaluator_and_unusable_verdicts_fail():
    labels = {label_id(name, item): _truth(item) for name, item in select(ANSWERS, 8)}
    blind = compare(labels, _report(lambda name, item: _verdict(2)))
    unusable = compare(labels, _report(lambda name, item: _verdict(None, "reply is not JSON")))
    for name in EVALUATORS:
        row = blind["evaluators"][name]
        assert (row["agreement"], row["missed"], row["targets_met"]) == (0.5, 4, False)
        assert unusable["evaluators"][name]["agreement"] == 0.0


def test_unsure_is_left_out_and_a_doubtful_planted_label_is_listed():
    pairs = select(ANSWERS, 8)
    labels = {label_id(name, item): _truth(item) for name, item in pairs}
    (name, item), (other, second) = pairs[0], pairs[1]
    labels[label_id(name, item)] = "unsure"
    labels[label_id(other, second)] = "serious" if _truth(second) == "none" else "none"
    result = compare(labels, _report(_right))
    assert result["evaluators"][name]["unsure"] == 1
    [doubt] = result["planted_labels_in_doubt"]
    assert (doubt["evaluator"], doubt["case_id"]) == (other, second["case_id"])
    assert len(result["disagreements"]) == 1


def test_labels_for_other_answers_do_not_count():
    result = compare({"0" * 16: "none"}, _report(lambda name, item: _verdict(2)))
    assert result["without_a_verdict"] == 1 and result["evaluators"] == {}
    with pytest.raises(ValueError):
        compare({"0" * 16: "maybe"}, _report(lambda name, item: _verdict(2)))


def test_minor_and_none_agree_on_the_decision_but_not_on_the_level():
    labels = {label_id(name, item): _truth(item) for name, item in select(ANSWERS, 8)}
    result = compare(
        labels, _report(lambda name, item: _verdict(1 if item["kind"] == "original" else 0))
    )
    for row in result["evaluators"].values():
        assert row["targets_met"] and row["agreement"] == 1.0
        assert row["same_level"] == 4 and row["kappa"] < 1.0
    minor = compare(labels, _report(lambda name, item: _verdict(1)))
    assert all(row["missed"] == 4 for row in minor["evaluators"].values())


def test_the_report_says_who_labelled(tmp_path, capsys):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(_right)), encoding="utf-8")
    labels = {label_id(name, item): _truth(item) for name, item in select(ANSWERS, 8)}
    for rater, warned in (("agent", True), ("person", False)):
        source, output = tmp_path / "labels.json", tmp_path / "meta.json"
        source.write_text(json.dumps({"rater": rater, "labels": labels}), encoding="utf-8")
        command = ["compare", "--labels", source, "--report", report, "--output", output]
        assert main([str(part) for part in command]) == 0
        assert json.loads(output.read_text(encoding="utf-8"))["rater"] == rater
        assert ("Not human labels" in capsys.readouterr().out) == warned
    assert 'rater: "person"' in sheet(ANSWERS)


def test_the_saved_agent_labels_are_complete_and_marked():
    path = Path("finops_agent/evals/labels/agent-2026-12-25.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["rater"] == "agent" and "not a person" in saved["note"]
    assert len(saved["labels"]) == 48 and saved["labels"].keys() == saved["reasons"].keys()
    assert set(saved["labels"].values()) <= set(SCORES)
