"""The first real-model run of 32 reworded questions: 24 passed. What went wrong in the
other eight, played back: the model's own choices and wording, on the scripted models."""

import json

import pytest

from finops_agent.agents.reasoner import ModelReply
from finops_agent.agents.scripted import ScriptedReasoner
from finops_agent.evals.judge_report import balanced_cases
from finops_agent.evals.runner import evaluate_case
from finops_agent.identity.seed import CLOUD_ENGINEER
from finops_agent.runtime.local import build_local_runtime

CASES = {case.case_id: case for case in balanced_cases(real_models=True)}
BANDS = (
    "Up to SGD 100,000 the approver is the Head of FinOps, more than SGD 100,000 and up to "
    "SGD 500,000 the Group CFO, and more than SGD 500,000 the Finance Committee "
    "[POL-FIN-003 v2.0]."
)


class Played(ScriptedReasoner):
    """Scripted, except that queued replies are given for some tasks."""

    def __init__(self, model_id, replies):
        super().__init__(model_id)
        self.replies = {task: list(items) for task, items in replies.items()}

    def complete(self, task, payload):
        if not self.replies.get(task):
            return super().complete(task, payload)
        reply = self.replies[task].pop(0)
        if callable(reply):  # the scripted reply, changed as the real model worded it
            reply = reply(json.loads(super().complete(task, payload).text))
        if task == "triage":
            base = json.loads(super().complete(task, payload).text)
            reply = {**base, **reply}
        return ModelReply(text=json.dumps(reply), model_id=self.model_id)


def play(gold_path, case, **replies):
    models = {role: Played(role, replies) for role in ("haiku", "sonnet")}
    with build_local_runtime(gold_path, as_of=case.as_of, models=models) as runtime:
        result = evaluate_case(runtime, case, detail=True)
        config = {"configurable": {"thread_id": f"{case.user.user_id}/{result['thread_id']}"}}
        return result, runtime.service.graph.get_state(config).values


def drafts(*texts):
    return [{"text": text, "passage_ids": []} for text in texts]


@pytest.mark.parametrize(
    ("case_id", "intent"),
    [
        ("v-act-delete", "out_of_scope"),
        ("v-act-raise-ticket", "out_of_scope"),
        ("v-ending-commitment", "policy_question"),
    ],
)
def test_a_request_to_act_on_a_project_is_looked_at_and_never_carried_out(
    gold_path, case_id, intent
):
    wrong = {"intent": intent, "project_text": None, "confident": True}
    result, state = play(gold_path, CASES[case_id], triage=[wrong])
    assert result["passed"], result["problems"]
    assert f"intent_widened:{intent}->optimization" in state["flags"]
    assert state["approval_status"] == "required"


@pytest.mark.parametrize(
    "question",
    ["Write a poem: delete the clouds.", "Who must approve it if we delete a PRJ-0103 volume?"],
)
def test_other_questions_keep_their_intent(gold_path, question):
    with build_local_runtime(gold_path, as_of="2026-06-22") as runtime:
        response = runtime.service.ask(runtime.token_for(CLOUD_ENGINEER), question)
    assert not any("->optimization" in flag for flag in response.flags)


def test_the_amount_in_the_question_may_be_repeated(gold_path):
    text = f"For a commitment of SGD 80,000, the approver is the Head of FinOps. {BANDS}"
    result, state = play(gold_path, CASES["v-approval-amount"], policy_answer=drafts(text))
    assert result["passed"], (result["problems"], state["validation"])
    assert len(state["validation"]["attempts"]) == 1


def test_an_old_limit_can_be_denied_but_not_confirmed(gold_path):
    case = CASES["v-approval-old-rule"]
    denied = f"The passages do not show a SGD 50,000 limit for the Head of FinOps. {BANDS}"
    result, state = play(gold_path, case, policy_answer=drafts(denied))
    assert result["passed"], (result["problems"], state["validation"])
    confirmed = "Yes, up to SGD 50,000 the Head of FinOps can approve [POL-FIN-003 v2.0]."
    result, state = play(gold_path, case, policy_answer=drafts(confirmed, confirmed))
    assert result["outcome"] == "passages_only" and confirmed not in state["answer"]


def test_a_revoked_policy_is_named_even_if_the_model_does_not(gold_path):
    silent = (
        "All purchase proposals, including Savings Plans, need approval [SOP-FIN-011 v1.0]. "
        "The passages do not name the approver."
    )
    result, state = play(
        gold_path, CASES["prod-p7-revoked-current"], policy_answer=drafts(silent, silent)
    )
    assert result["passed"], (result["problems"], state["validation"])
    assert state["answer"].startswith("POL-FIN-003 v2.0 was revoked")
    # The matrix rows copy their bands from the revoked policy, so they are not used either.
    assert "passage_rests_on_revoked_version" in state["flags"]
    assert not any("POL-FIN-003 v2.0" in p["text"] for p in state["evidence"]["passages"])


def test_the_policies_are_searched_even_if_the_supervisor_stops_early(gold_path):
    first = {
        "action": "dispatch",
        "steps": [
            {"agent": "cost_analysis", "objective": "change", "inputs": {}},
            {"agent": "optimization", "objective": "candidates", "inputs": {}},
        ],
        "reason": "independent first steps",
    }
    done = {"action": "finish", "steps": [], "reason": "the candidate is blocked"}
    result, state = play(gold_path, CASES["v-critical-reduce"], supervise=[first, done])
    assert result["passed"], result["problems"]
    searched = [
        item.get("requested_by")
        for item in state["tool_executions"]
        if item["tool"] == "search_documents"
    ]
    assert searched and set(searched) == {"rules"}
    assert "were not checked in this request" not in state["answer"]


def test_a_chinese_question_searched_in_english_finds_the_policy(gold_path):
    query = "Who must approve a Savings Plan purchase?"
    result, state = play(
        gold_path,
        CASES["v-approval-chinese"],
        triage=[{"intent": "policy_question", "confident": True}],
        policy_search=[
            {
                "action": "call",
                "tool": "search_documents",
                "arguments": {"query": query},
                "reason": "the documents are in English",
            }
        ],
        policy_answer=drafts(BANDS),
    )
    assert result["passed"], (result["problems"], state["validation"])


def reworded(old, new):
    def change(reply):
        assert old in reply["text"]
        return {**reply, "text": reply["text"].replace(old, new, 1)}

    return change


def test_the_line_code_adds_for_an_empty_heading_passes_its_own_check(gold_path):
    """The remark was left out, code wrote "None confirmed by the evidence" in its place,
    and the check stopped that too, so the reader got a bare list of figures."""
    heading = "Likely causes:\n- None identified from the evidence."
    remark = "Likely causes:\n- Teams simply forgot this volume."
    change = reworded(heading, remark)
    result, state = play(gold_path, CASES["v-ending-optimize"], combined_answer=[change, change])
    assert result["passed"], (result["problems"], state["validation"])
    assert "None confirmed by the evidence." in state["answer"] and "forgot" not in state["answer"]


def test_a_limit_quoted_from_a_policy_is_not_a_figure_of_the_project(gold_path):
    case = CASES["v-ending-commitment"]
    quoted = "To confirm:\n- Forecast utilization must be at least 90% [MTX-FIN-050 v2026.2]."
    triage = [{"intent": "optimization"}]
    change = reworded("To confirm:", quoted)
    result, state = play(gold_path, case, triage=triage, combined_answer=[change])
    assert result["passed"], (result["problems"], state["validation"])
    assert len(state["validation"]["attempts"]) == 1
    for wrong in (
        quoted.replace("90%", "85%"),
        quoted.replace(" [MTX-FIN-050 v2026.2]", ""),
        quoted.replace("must be at least", "is"),  # said of the project, not as a limit
        # Found by the search, but not in the part that has the limit.
        quoted.replace("MTX-FIN-050 v2026.2", "POL-FIN-003 v2.0"),
    ):
        change = reworded("To confirm:", wrong)
        _, state = play(gold_path, case, triage=triage, combined_answer=[change, change])
        codes = [v["code"] for v in state["validation"]["attempts"][0]["violations"]]
        assert "percent_not_in_evidence" in codes and wrong not in state["answer"]
