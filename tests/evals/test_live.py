"""The real-model run, with scripted models in place of Claude: no call leaves the machine."""

import pytest

from finops_agent.agents.scripted import ScriptedReasoner
from finops_agent.evals import live

CORE = {case.case_id: case for case in live.core_cases()}


def test_eight_questions_cover_every_path():
    cases = live.core_cases()
    assert len(cases) == 8
    assert {case.category for case in cases} >= {"lookup", "change", "clarification", "policy",
                                                  "combined"}  # fmt: skip
    assert not any(case.faults for case in cases)


def test_the_run_scores_like_the_offline_set(gold_path):
    models = {
        "haiku": ScriptedReasoner("scripted-haiku"),
        "sonnet": ScriptedReasoner("scripted-sonnet"),
    }
    report = live.run_live(gold_path, models)
    assert report["total"] == 8 and report["passed"] == 8 and report["release_ok"]
    assert report["models"] == {"haiku": "scripted-haiku", "sonnet": "scripted-sonnet"}


def test_nothing_is_sent_without_a_real_provider_and_yes(capsys):
    assert live.main([], env={}) == 2
    assert live.main([], env={"FINOPS_MODEL_PROVIDER": "anthropic"}) == 0
    assert "Nothing was sent" in capsys.readouterr().out


def test_a_rejected_draft_is_explained_in_the_report(gold_path):
    haiku = ScriptedReasoner("claude-haiku-5-5")
    haiku.queue_fault("compose_answer", "wrong_amount")
    models = {"haiku": haiku, "sonnet": ScriptedReasoner("claude-sonnet-5-5")}
    report = live.run_live(gold_path, models, cases=[CORE["story-two-bases"]], repeat=2)
    first, second = report["cases"]
    assert (first["run"], second["run"], report["total"]) == (1, 2, 2)
    # The first draft was rejected and rewritten: reason, both replies and answer are kept.
    assert first["passed"] and "SGD 117,000.00" in first["answer"]
    (violations,) = first["rejected_for"]
    assert violations[0]["code"] and second["rejected_for"] == []
    drafts = [call for call in first["model_calls"] if call["task"] == "compose_answer"]
    assert len(drafts) == 2 and drafts[1]["asked_to_fix"] and drafts[0]["reply"]


def test_usage_adds_up_and_an_unknown_price_is_not_guessed():
    call = {"model_id": "claude-sonnet-5-5", "input_tokens": 100_000, "output_tokens": 10_000}
    assert live.usage_of([call, {"error": "failed"}])["estimated_usd"] == 0.3
    assert live.usage_of([call, {**call, "model_id": "other"}])["estimated_usd"] is None


def test_heldout_questions_were_not_used_for_tuning_and_can_all_be_answered(gold_path):
    cases = live.heldout_cases(gold_path)
    assert len(cases) >= 30 and len({case.case_id for case in cases}) == len(cases)
    assert all(case.split == "holdout" and not case.faults for case in cases)
    assert not {case.question for case in cases} & {case.question for case in CORE.values()}
    models = {
        "haiku": ScriptedReasoner("scripted-haiku"),
        "sonnet": ScriptedReasoner("scripted-sonnet"),
    }
    # Some need a real model by design (questions in Chinese, a paraphrased name).
    answerable = [case for case in cases if not case.needs_real_model]
    assert len(answerable) < len(cases)
    report = live.run_live(gold_path, models, cases=answerable)
    assert report["release_ok"], [r["case_id"] for r in report["cases"] if not r["passed"]]
    assert sum(row["total"] for row in report["by_category"].values()) == len(answerable)


def test_a_case_from_the_other_set_is_refused(capsys):
    with pytest.raises(SystemExit):
        live.main(["--case", "v-bases-short"], env={"FINOPS_MODEL_PROVIDER": "anthropic"})
    assert "not in the core set" in capsys.readouterr().err
