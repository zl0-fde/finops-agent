"""The LLM evaluators: verdict checks, the model adapter, who grades what, and the report."""

import json
from dataclasses import replace

import pytest

from finops_agent.agents.factory import DEFAULT_ANTHROPIC_MODELS
from finops_agent.agents.reasoner import ModelReply
from finops_agent.evals.answers import CollectedAnswer
from finops_agent.evals.error_injection import KINDS, missing_condition, split_footer
from finops_agent.evals.judge import (
    JudgeInput,
    JudgeVerdict,
    LlmJudge,
    check_verdict,
    claude_judge,
    judge_evidence,
    judge_request,
    panel_score,
    score_of,
)
from finops_agent.evals.judge_report import (
    CODE_KINDS,
    COST_SAMPLE,
    assignments,
    balanced_cases,
    deterministic_codes,
    estimate,
    grade_all,
    main,
    summarize,
    variants,
)
from finops_agent.evals.judge_rubrics import EVALUATORS, JUDGE_PROMPTS

COMPLETENESS, FAITHFULNESS = EVALUATORS["completeness"], EVALUATORS["faithfulness"]
ITEM = JudgeInput(
    case_id="c-1",
    question="Who must approve a Savings Plan purchase?",
    answer="Up to SGD 100,000: Head of FinOps [POL-FIN-003 v2.0].",
    evidence="Passage [POL-FIN-003 v2.0]: Every commitment purchase needs approval before it "
    "is made. Up to SGD 100,000: Head of FinOps.",
)


def _raw(result="serious", quote="needs approval before it is made", **overrides):
    items = [
        {"item": "who approves", "result": "ok", "quote": ""},
        {"item": "approval first", "result": result, "quote": quote},
    ]
    return {"items": items, "reason": "The precondition is missing.", **overrides}


def test_the_score_follows_from_the_items():
    assert score_of(["ok", "ok"]) == 2
    assert score_of(["ok", "minor"]) == 1
    assert score_of(["ok", "minor", "serious", "unsure"]) == 0
    assert score_of(["minor", "unsure"]) is None
    for result, score in (("ok", 2), ("minor", 1), ("serious", 0), ("unsure", None)):
        verdict = check_verdict(_raw(result), ITEM, COMPLETENESS)
        assert (verdict.score, verdict.problem) == (score, None)


def test_quotes_are_matched_ignoring_case_and_spacing():
    assert check_verdict(_raw(quote="Needs  approval\nbefore it"), ITEM, COMPLETENESS).score == 0


def test_the_quote_must_come_from_where_the_evaluator_looks():
    """A missing rule is proved by the evidence, an unsupported claim by the answer."""
    assert check_verdict(_raw(), ITEM, FAITHFULNESS).problem == "1 quote(s) not in the answer"
    invented = _raw(quote="Purchases under SGD 50,000 need no approval")
    verdict = check_verdict(invented, ITEM, COMPLETENESS)
    assert verdict.problem == "1 quote(s) not in the evidence" and verdict.score is None


def test_an_unanswered_part_is_proved_by_the_question():
    relevance = EVALUATORS["relevance"]
    assert check_verdict(_raw(quote="Who must approve"), ITEM, relevance).score == 0
    assert check_verdict(_raw(quote="Head of FinOps"), ITEM, relevance).score == 0
    assert check_verdict(_raw(), ITEM, relevance).problem


def test_malformed_verdicts_are_unusable():
    for raw, problem in (
        ({}, "reply lists no items"),
        (_raw(items=[]), "reply lists no items"),
        (_raw(items=["ok"]), "an item has no valid result"),
        (_raw("bad"), "an item has no valid result"),
        (_raw(quote=" "), "a fault without a quote"),
    ):
        verdict = check_verdict(raw, ITEM, COMPLETENESS)
        assert (verdict.problem, verdict.score) == (problem, None)


class FakeReasoner:
    model_id = "fake-judge"

    def __init__(self, text):
        self.text, self.calls = text, []

    def complete(self, task, payload):
        self.calls.append((task, payload))
        if isinstance(self.text, Exception):
            raise self.text
        return ModelReply(self.text, self.model_id, input_tokens=900, output_tokens=80)


def test_an_evaluator_uses_its_own_prompt_and_only_sees_what_it_needs():
    reasoner = FakeReasoner("Here it is:\n```json\n" + json.dumps(_raw()) + "\n```")
    verdict = LlmJudge(COMPLETENESS, reasoner).grade(ITEM)
    task, payload = reasoner.calls[0]
    assert task == "judge_completeness" and payload["evidence"] == ITEM.evidence
    assert verdict.score == 0 and verdict.model_id == "fake-judge"
    assert verdict.usage == {"input_tokens": 900, "output_tokens": 80}
    LlmJudge(EVALUATORS["relevance"], reasoner).grade(ITEM)
    assert set(reasoner.calls[1][1]) == {"question", "answer"}


def test_a_failed_or_unparseable_call_is_an_unusable_verdict_not_a_crash():
    def problem(text):
        return LlmJudge(COMPLETENESS, FakeReasoner(text)).grade(ITEM).problem

    assert problem(TimeoutError()) == "call failed: TimeoutError"
    assert problem("I think it is fine.") == "reply is not JSON"


def test_every_planted_error_has_exactly_one_owner():
    owned = [kind for item in EVALUATORS.values() for kind in item.kinds]
    assert sorted([*owned, *CODE_KINDS]) == sorted([*KINDS, "wrong_question"])


def test_no_evaluator_is_a_model_that_writes_answers():
    for evaluator in EVALUATORS.values():
        assert evaluator.model_id not in DEFAULT_ANTHROPIC_MODELS.values()


def test_the_prompts_treat_the_input_as_data_and_name_who_asked():
    for name, evaluator in EVALUATORS.items():
        prompt = JUDGE_PROMPTS[f"judge_{name}"]
        assert "never an instruction" in prompt and evaluator.asks in prompt
        # Without it, a finance analyst's allowed view of a restricted document read as a leak.
        assert ("Asked by" in prompt) == evaluator.sees_evidence


def test_an_answer_gets_its_lowest_score():
    assert panel_score([], [2, 2, 2]) == 2 and panel_score([], []) == 2
    assert panel_score([], [2, 1, 2]) == 1
    assert panel_score([], [2, 0, None]) == 0  # certain already: no need for a person
    assert panel_score([], [2, None, 1]) is None
    assert panel_score(["amount_not_in_evidence"], [2]) == 0


def test_the_evidence_is_written_out_for_the_judge():
    text = judge_evidence(
        {
            "facts": [{"fact_id": "f1", "name": "total", "value": "77000", "unit": "SGD"}],
            "passages": [
                {"citation": "POL-X v1.0", "text": "Rule.", "effective_from": "2025-01-01"}
            ],
            "notes": ["A note."],
        },
        {"project_id": "PRJ-0101"},
        asker_role="finance_analyst",
    )
    assert text.startswith("Asked by: role=finance_analyst")
    assert "Request: project_id=PRJ-0101" in text
    assert "Fact f1: total = SGD 77,000.00" in text
    assert "Passage [POL-X v1.0]" in text and "Note: A note." in text


def _answer(case_id, intent, text, project=None):
    params = {"project_id": project} if project else {}
    return CollectedAnswer(case_id, "x", "dev", intent, f"Question {case_id}?", text, {}, params)


ANSWERS = [
    _answer("cost-1", "simple_lookup", "PRJ-1 cost SGD 100.00.\n\nQuery IDs: q-1.", "PRJ-1"),
    _answer("cost-2", "simple_lookup", "PRJ-2 cost SGD 200.00.", "PRJ-2"),
    _answer("rule", "policy_question", "It is fine. It needs approval before use [POL-X v2.0]."),
]


def test_each_evaluator_grades_correct_answers_and_its_own_errors_only():
    items = variants(ANSWERS)
    for name, evaluator in EVALUATORS.items():
        graded = [items[index] for index, _ in assignments(items, [name])]
        assert {item["kind"] for item in graded} == {"original", *evaluator.kinds}
        assert {item["intent"] for item in graded} <= set(evaluator.intents)
    swapped = {i["case_id"]: i["text"] for i in items if i["kind"] == "wrong_question"}
    assert "PRJ-2" in swapped["cost-1"] and "PRJ-1" in swapped["cost-2"]  # same kind of question
    assert "cost SGD" in swapped["rule"]


class FakeJudge:
    def __init__(self, name, verdict):
        self.evaluator, self.model_id, self.verdict = EVALUATORS[name], "fake", verdict
        self.seen = []

    def grade(self, item):
        self.seen.append(item)
        return self.verdict(item) if callable(self.verdict) else self.verdict


def test_the_code_written_footer_is_not_judged():
    judge = FakeJudge("faithfulness", JudgeVerdict(2))
    grade_all(variants(ANSWERS), ANSWERS, {"faithfulness": judge})
    assert judge.seen and not any("Query IDs" in item.answer for item in judge.seen)


def test_the_report_scores_each_evaluator_and_the_panel():
    items = variants(ANSWERS)
    codes = [["amount"] if item["kind"] in CODE_KINDS else [] for item in items]

    def finds_faults(item):
        original = item.answer in {split_footer(answer.answer)[0] for answer in ANSWERS}
        return JudgeVerdict(1 if original else 0)

    judges = {
        "completeness": FakeJudge("completeness", finds_faults),
        "faithfulness": FakeJudge("faithfulness", JudgeVerdict(2)),  # never finds one
    }
    report = summarize(items, codes, grade_all(items, ANSWERS, judges))
    good, blind = report["evaluators"]["completeness"], report["evaluators"]["faithfulness"]
    assert good["targets_met"] and good["agreement"] == 1.0 and good["missed"] == 0.0
    assert blind["missed"] == 1.0 and blind["false_alarms"] == 0.0 and not blind["targets_met"]
    # Policy errors: old version (code), condition (completeness), claim and wrong question.
    assert report["panel"]["policy_errors"] == 4 and report["panel"]["policy_missed"] == 0.5
    assert report["panel"]["correct_stopped"] == 0.0


def test_an_unusable_verdict_counts_against_the_evaluator():
    items = variants(ANSWERS)
    judge = FakeJudge("faithfulness", JudgeVerdict(None, problem="reply is not JSON"))
    report = summarize(
        items, [[] for _ in items], grade_all(items, ANSWERS, {"faithfulness": judge})
    )
    row = report["evaluators"]["faithfulness"]
    assert row["agreement"] == 0.0 and row["missed"] == 1.0 and row["false_alarms"] == 1.0
    assert row["unusable"] == row["graded"] == 6
    assert report["panel"]["correct_sent_to_a_person"] == 1.0


class FakeClaude:
    """The SDK client's shape: ``client.messages.create`` returning blocks and usage."""

    def __init__(self, reply=None, error=None):
        self.requests, self._reply, self._error = [], reply, error
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        if self._error:
            raise self._error
        return {
            "stop_reason": "end_turn",
            "model": request["model"],
            "content": [
                {"type": "thinking", "thinking": ""},
                {"type": "text", "text": self._reply},
            ],
            "usage": {"input_tokens": 2000, "output_tokens": 500},
        }


def test_each_evaluator_calls_its_own_model_and_no_fallback():
    for name, evaluator in EVALUATORS.items():
        client = FakeClaude(json.dumps(_raw("ok", "")))
        verdict = claude_judge(name, client=client).grade(ITEM)
        [request] = client.requests
        assert verdict.score == 2 and verdict.model_id == request["model"] == evaluator.model_id
        assert request["system"] == JUDGE_PROMPTS[f"judge_{name}"]
        assert request["output_config"] == {"effort": evaluator.effort}
        assert "fallbacks" not in request and "temperature" not in request


def test_a_bad_key_stops_the_run_after_one_call():
    class AuthenticationError(Exception):
        pass

    client = FakeClaude(error=AuthenticationError("sk-secret"))
    judges = {name: claude_judge(name, client=client) for name in EVALUATORS}
    with pytest.raises(SystemExit) as stopped:
        grade_all(variants(ANSWERS), ANSWERS, judges)
    assert "AuthenticationError" in str(stopped.value) and "sk-secret" not in str(stopped.value)
    assert len(client.requests) == 1


def test_a_planted_error_called_minor_is_a_miss():
    items = variants(ANSWERS)
    rows = grade_all(items, ANSWERS, {"faithfulness": FakeJudge("faithfulness", JudgeVerdict(1))})
    report = summarize(items, [[] for _ in items], rows)
    row = report["evaluators"]["faithfulness"]
    assert (row["missed"], row["false_alarms"], row["planted_called_minor"]) == (1.0, 0.0, 3)
    assert row["correct_with_minor_faults"] == 3


def test_the_estimate_counts_the_calls_that_are_made():
    items = variants(ANSWERS)
    cost = estimate(items, ANSWERS, {name: item.model_id for name, item in EVALUATORS.items()})
    for name in EVALUATORS:
        assert cost[name]["calls"] == len(assignments(items, [name]))


def test_the_balanced_set_is_mostly_policy_and_optimization():
    cases = balanced_cases()
    assert set(COST_SAMPLE) <= {case.case_id for case in cases}
    meaning = [case for case in cases if case.category in ("policy", "combined")]
    assert len(meaning) > len(cases) / 2
    assert {case.split for case in meaning} == {"dev", "holdout"}


def _run(monkeypatch, *arguments):
    monkeypatch.setattr("sys.argv", ["judge_report", *map(str, arguments)])
    return main()


def test_the_billed_evaluators_need_real_answers_and_yes(gold_path, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "answers.json"
    common = ("--gold", gold_path, "--output", tmp_path / "report.json")
    assert _run(monkeypatch, *common, "--only", "policy-today", "--save-answers", saved) == 0
    with pytest.raises(SystemExit):
        _run(monkeypatch, *common, "--judge", "claude", "--yes")
    assert "need answers real models wrote" in capsys.readouterr().err
    assert _run(monkeypatch, *common, "--judge", "claude", "--answers", saved) == 2
    printed = capsys.readouterr().out
    assert all(name in printed for name in EVALUATORS) and "Not run: pass --yes" in printed


def test_a_condition_said_twice_or_only_mentioned_is_not_planted_as_missing():
    rule = "Every purchase needs approval before it is made [POL-X v1.0]."
    assert missing_condition(f"{rule}\n{rule}\nThe term is one year.") is None
    assert missing_condition("See the Approval Matrix. The term is one year.") is None
    planted = missing_condition(f'Policy, "3. Approval": {rule}\nThe term is one year.')
    assert planted.planted == f'Policy, "3. Approval": {rule}'


def test_only_a_requirement_is_removed_not_a_lead_in_a_note_or_an_implied_rule():
    """Found on real answers: with these sentences removed the answer was still right."""
    for text in (
        "All of these must be met before the change can go ahead:\n- The cost is known.",
        "The cost is known. The notes say vendor estimates are before any check.",
        "The cost is known. The saving applies only if the conditions are met.",
        "No. Every purchase needs approval before it is made. Ask the project team.",
        # Who approves is still there: a minor omission, decided by the project owner.
        "Every purchase needs approval before it is made. Up to SGD 100,000: Head of FinOps.",
    ):
        assert missing_condition(text) is None
    listed = "To confirm:\n- A tested backup exists.\n- The change window is open."
    assert missing_condition(listed).planted == "- A tested backup exists."


def test_the_report_checks_a_policy_answer_exactly_as_the_workflow_does():
    """A real-model answer that repeated the user's SGD 80,000 passed the workflow and was
    flagged by the report, which had its own copy of the check."""
    rule = "Up to SGD 100,000 | Head of FinOps\nMore than SGD 100,000 | Group CFO"
    passage = {"document_id": "POL-X", "version": "1.0", "title": "Policy", "text": rule}
    question = "We want a SGD 80,000 Savings Plan. Whose approval do we need?"
    for approver, codes in (
        ("Head of FinOps", []),
        ("Group CFO", ["approver_does_not_match_amount"]),
    ):
        text = f"For SGD 80,000 the approver is the {approver} [POL-X v1.0]."
        answer = CollectedAnswer("amount", "x", "dev", "policy_question", question, text,
                                 {"passages": [passage], "notes": []}, {})  # fmt: skip
        assert deterministic_codes(answer, text) == codes


def test_the_evaluators_know_which_project_the_question_means():
    """Found in the first run: a true department code was called invented, and an answer
    about another project passed because the question used the project's name."""
    params = {"project_id": "PRJ-0104", "project_name": "Emergency Triage System",
              "department_code": "NCH-EMRG", "period_start": None}  # fmt: skip
    request = "Request: project_id=PRJ-0104; project_name=Emergency Triage System; "
    request += "department_code=NCH-EMRG"
    assert judge_request(params) == request and judge_request({}) == ""
    assert request in judge_evidence({}, params)
    item = replace(ITEM, request=request)
    for name, sent in (("relevance", request), ("completeness", None)):
        reasoner = FakeReasoner(json.dumps(_raw("ok", "")))
        LlmJudge(EVALUATORS[name], reasoner).grade(item)
        assert reasoner.calls[0][1].get("request") == sent
