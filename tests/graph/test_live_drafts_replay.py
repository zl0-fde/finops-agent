"""Drafts Claude Haiku 5.5 and Sonnet 5.5 really wrote (2026-12-24), replayed for free.

Four of these six runs ended as a bare list of figures although the drafts were right on
every figure but for a remark or two. The tools, the facts and the checks run as usual;
only the wording step returns the recorded text, with the fact ids of this run.
"""

import json
import re
from pathlib import Path

import pytest

from finops_agent.agents.reasoner import ModelReply
from finops_agent.agents.scripted import ScriptedReasoner
from finops_agent.evals.cases import seed_cases
from finops_agent.evals.runner import evaluate_case
from finops_agent.runtime.local import build_local_runtime

RUNS = json.loads(
    (Path(__file__).parent / "fixtures" / "live_drafts_2026_12_24.json").read_text("utf-8")
)
CASES = {case.case_id: case for case in seed_cases()}
_CITED = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s?%?\s*\[(fact-[0-9a-f]+)-(\d+)\]")


def with_current_ids(text: str, facts: list[dict]) -> str:
    """Map each recorded fact-id prefix to the call of this run with the same figures."""
    recorded: dict[str, set[tuple[str, float]]] = {}
    for amount, prefix, number in _CITED.findall(text):
        recorded.setdefault(prefix, set()).add((number, abs(float(amount.replace(",", "")))))
    current: dict[str, set[tuple[str, float]]] = {}
    for fact in facts:
        prefix, number = fact["fact_id"].rsplit("-", 1)
        current.setdefault(prefix, set()).add((number, abs(float(fact["value"]))))
    for old, figures in recorded.items():
        new = max(current, key=lambda prefix: len(figures & current[prefix]))
        assert figures & current[new], f"no call of this run has the figures of {old}"
        text = text.replace(old, new)
    return text


class Replayed(ScriptedReasoner):
    def __init__(self, model_id: str, drafts: list[str]) -> None:
        super().__init__(model_id)
        self.drafts = list(drafts)

    def complete(self, task, payload):
        if task not in ("compose_answer", "combined_answer"):
            return super().complete(task, payload)
        text = with_current_ids(self.drafts.pop(0), payload["facts"])
        return ModelReply(text=text, model_id=self.model_id)


def replay(gold_path, case_id: str, drafts: list[str]) -> dict:
    case = CASES[case_id]
    models = {role: Replayed(role, drafts) for role in ("haiku", "sonnet")}
    with build_local_runtime(gold_path, as_of=case.as_of, models=models) as runtime:
        return evaluate_case(runtime, case, detail=True)


@pytest.mark.parametrize("run", RUNS, ids=lambda run: f"{run['case_id']}-{run['run']}")
def test_recorded_drafts_now_end_as_an_explained_answer(gold_path, run):
    result = replay(gold_path, run["case_id"], run["drafts"])
    assert result["passed"], (result["problems"], result["rejected_for"])
    # Nothing unsupported is shown, and a percentage is not put on the wrong amount.
    for remark in ("of the amortized figure", "Nothing is approved here", "not chosen by you"):
        assert remark not in result["answer"]


def test_an_invented_claim_is_left_out_and_an_invented_figure_still_rejects(gold_path):
    [good] = [r["drafts"][1] for r in RUNS if (r["case_id"], r["run"]) == ("story-two-bases", 1)]

    def planted(sentence: str) -> str:
        reply = json.loads(good)
        reply["text"] += " " + sentence
        return json.dumps(reply)

    claim = planted("The CFO waived the review for this one.")
    result = replay(gold_path, "story-two-bases", [claim, claim])
    assert result["passed"] and "CFO" not in result["answer"]
    assert (
        "Left out because the evidence does not clearly support it: 1 sentence."
        in (result["answer"])
    )
    figure = planted("The CFO expects SGD 4,000.00 more.")
    result = replay(gold_path, "story-two-bases", [figure, figure])
    assert result["outcome"] == "figures_only" and "CFO" not in result["answer"]


def test_a_rewrite_that_breaks_a_citation_does_not_cost_the_first_draft(gold_path):
    """combined-ending-project, second live run: the first draft had one unsupported remark;
    its rewrite cited a policy that was not retrieved, and both were thrown away."""
    [good] = [r["drafts"][1] for r in RUNS if (r["case_id"], r["run"]) == ("story-two-bases", 1)]
    remark, broken = json.loads(good), json.loads(good)
    remark["text"] += " The CFO waived the review for this one."
    broken["text"] = broken["text"].replace("[fact-a60c8f51-01]", "[fact-a60c8f51-99]")
    # The broken rewrite needs an id no call returned, so it is not mapped by its figure.
    result = replay(gold_path, "story-two-bases", [json.dumps(remark), json.dumps(broken)])
    assert result["passed"] and "CFO" not in result["answer"]
    assert [v[0]["code"] for v in result["rejected_for"]][1] == "unknown_fact_cited"
    # With two drafts that are both wrong on evidence, only the figures are shown.
    result = replay(gold_path, "story-two-bases", [json.dumps(broken), json.dumps(broken)])
    assert result["outcome"] == "figures_only"


ENDING = json.loads(
    (Path(__file__).parent / "fixtures" / "live_ending_project_2026_12_24.json").read_text("utf-8")
)
POLICY_QUESTIONS = json.loads(ENDING["supervise"][1])["steps"][0]["inputs"]["queries"]


class SkipsASearch(Replayed):
    """Sonnet 5.5's real policy_search reply: the first of two questions, "the second ...
    will be searched after this one returns". There is no later turn."""

    def complete(self, task, payload):
        if task == "policy_search":
            payload["inputs"]["queries"] = list(POLICY_QUESTIONS)
            return ModelReply(text=ENDING["policy_search"][0], model_id=self.model_id)
        return super().complete(task, payload)


def test_a_policy_question_the_specialist_skips_is_searched_by_code(gold_path):
    case = CASES["combined-ending-project"]
    drafts = ENDING["combined_answer"]
    models = {role: SkipsASearch(role, drafts) for role in ("haiku", "sonnet")}
    with build_local_runtime(gold_path, as_of=case.as_of, models=models) as runtime:
        response = runtime.service.ask(runtime.token_for(case.user), case.question)
        searches = [
            (event["detail"]["arguments"]["query"])
            for event in runtime.store.audit_for(response.request_id)
            if event["event_type"] == "tool_call" and event["detail"]["tool"] == "search_documents"
        ]
    assert sorted(searches) == sorted(POLICY_QUESTIONS)
    requested = [c["requested_by"] for c in response.tool_calls if c["tool"] == "search_documents"]
    assert sorted(requested) == ["model", "rules"]
    # The rewrite cited the policy's wrong version, so the first draft is what is shown.
    assert response.outcome == "answered" and "2026-09-30" in response.answer
    assert "POL-FIN-003 v1" not in response.answer


def test_only_missing_questions_are_added_and_never_more_than_the_limit():
    from finops_agent.agents.reasoner import ToolRequest
    from finops_agent.graph.workflow import _searches_left_out

    def search(query):
        return ToolRequest(tool="search_documents", arguments={"query": query})

    inputs = {"queries": ["A?", "B?", "C?", "D?"]}
    assert _searches_left_out(inputs, [search("a? "), search("B?")]) == [search("C?")]
    assert _searches_left_out(inputs, [search(q) for q in inputs["queries"]]) == []
    assert _searches_left_out({}, [search("A?")]) == []  # a plain policy question
    assert _searches_left_out(inputs, [ToolRequest(tool="read_file")]) == []


def test_a_chinese_draft_is_rewritten_in_english_and_never_shown(gold_path):
    [good] = [r["drafts"][1] for r in RUNS if (r["case_id"], r["run"]) == ("story-two-bases", 1)]
    chinese = json.loads(good)
    chinese["text"] = (
        "按发票基准（invoice basis），2025-07 的账单为 SGD 117,000.00 [fact-a60c8f51-01]；"
        "按摊销基准（amortized basis）为 SGD 84,000.00 [fact-a60c8f51-02]。"
    )
    result = replay(gold_path, "story-two-bases", [json.dumps(chinese), good])
    assert result["passed"] and result["rejected_for"][0][0]["code"] == "answer_not_in_english"
    result = replay(gold_path, "story-two-bases", [json.dumps(chinese)] * 2)
    assert result["outcome"] == "figures_only" and "发票" not in result["answer"]
