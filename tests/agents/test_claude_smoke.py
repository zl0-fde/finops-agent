"""The smoke script names the reason of a failed call, without the key."""

import importlib.util
from pathlib import Path

import pytest

from finops_agent.agents.bedrock import ModelCallFailed
from finops_agent.agents.reasoner import ModelReply

ROOT = Path(__file__).resolve().parents[2]


class Model:
    model_id = "claude-test"

    def __init__(self, outcome):
        self.outcome = outcome

    def complete(self, task, payload):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return ModelReply(text=self.outcome, model_id="claude-test", input_tokens=9,
                          output_tokens=3)  # fmt: skip


@pytest.fixture
def smoke(monkeypatch):
    spec = importlib.util.spec_from_file_location("smoke", ROOT / "scripts" / "claude_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("FINOPS_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-value")

    def run(outcome):
        monkeypatch.setattr(
            module, "build_models", lambda: {r: Model(outcome) for r in ("haiku", "sonnet")}
        )
        return module.main()

    return run


@pytest.mark.parametrize(
    ("error", "hint"),
    [("TypeError", "SDK is too old"), ("AuthenticationError", "key is not valid")],
)
def test_a_failed_call_says_why(smoke, capsys, error, hint):
    assert smoke(ModelCallFailed(f"Claude API call failed: {error}")) == 1
    out = capsys.readouterr().out
    assert out.count(hint) == 2 and "secret-value" not in out


def test_ok_and_unreadable_replies(smoke, capsys):
    from finops_agent.agents.scripted import ScriptedReasoner

    payload = {"question": "How much did PRJ-0102 spend in July 2025?", "today": "2026-06-22",
               "known_parameters": {}}  # fmt: skip
    good = ScriptedReasoner("s").complete("triage", payload).text
    assert smoke(good) == 0 and "ok (9 in, 3 out" in capsys.readouterr().out
    assert smoke("not json") == 1 and "unexpected reply" in capsys.readouterr().out
