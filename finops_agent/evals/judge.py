"""One LLM evaluator's verdict and its check, and how the scores are combined.

``LlmJudge`` sends the question, the answer and the evidence to a model with one
evaluator's prompt (``judge_rubrics.py``) and reads back a list of checked items. A
verdict counts only if every result is one of the four allowed and every fault quotes
text that really occurs where the evaluator had to look. That is the check on the judge's
reasons: a judge that invents its evidence is not trusted.

The model judges the items; code only applies the fixed rule that turns them into a score
(``score_of``) and takes the lowest over the checks and evaluators (``panel_score``). No
score means that a person has to look.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from finops_agent.agents.bedrock import ModelCallFailed
from finops_agent.agents.reasoner import Reasoner, parse_json_object
from finops_agent.evals.judge_rubrics import (
    EVALUATORS,
    JUDGE_PROMPT_VERSION,
    JUDGE_PROMPTS,
    RESULTS,
    Evaluator,
)

MAX_EVIDENCE_CHARS = 30_000
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class JudgeInput:
    case_id: str
    question: str
    answer: str
    evidence: str
    request: str = ""  # how the system read the question: project, period, basis


@dataclass(frozen=True)
class JudgeVerdict:
    # 0 serious fault, 1 minor faults only, 2 none; None: unsure or unusable.
    score: int | None
    items: tuple[dict[str, str], ...] = ()
    reason: str = ""
    problem: str | None = None  # why the verdict cannot be used
    model_id: str = ""
    usage: dict[str, int] = field(default_factory=dict)


class Judge(Protocol):
    evaluator: Evaluator
    model_id: str

    def grade(self, item: JudgeInput) -> JudgeVerdict: ...


def judge_request(params: dict[str, Any]) -> str:
    """The project, period and basis the question was resolved to. The relevance evaluator
    needs it too: asked about a project by name, it could not tell that an answer about
    PRJ-0103 was about another one."""
    keep = ("project_id", "project_name", "department_code", "period_start", "period_end")
    keep += ("period_prev", "period_curr", "basis_label", "as_of_date")
    context = [f"{key}={params[key]}" for key in keep if params.get(key)]
    return "Request: " + "; ".join(context) if context else ""


def judge_evidence(evidence: dict[str, Any], params: dict[str, Any], asker_role: str = "") -> str:
    """The evidence as a reader would see it: who asked, facts, passages, notes, rules."""
    lines: list[str] = []
    if asker_role:
        # Without it a judge cannot tell an allowed view of a restricted document
        # from a leak (found in the first real-model calibration).
        lines.append(f"Asked by: role={asker_role} (access already checked by the system)")
    if request := judge_request(params):
        lines.append(request)
    for fact in evidence.get("facts", []):
        try:
            amount = f"{Decimal(str(fact['value'])):,.2f}"
        except (InvalidOperation, KeyError):
            amount = str(fact.get("value"))
        where = ", ".join(f"{k}={v}" for k, v in (fact.get("dimensions") or {}).items())
        period = f" period={fact['period']}" if fact.get("period") else ""
        lines.append(
            f"Fact {fact.get('fact_id')}: {fact.get('name')}{period}"
            f"{' (' + where + ')' if where else ''} = {fact.get('unit')} {amount}"
        )
    for item in evidence.get("one_off_items", []):
        lines.append(
            f"One-off: {item['charge_category']} on {item['service']} booked in "
            f"{item['booked_in']} for billing month {item['original_billing_period']}, "
            f"{item['currency']} {item['value']}"
        )
    for passage in evidence.get("passages", []):
        dates = f"in force {passage.get('effective_from')} to {passage.get('effective_to') or '-'}"
        lines.append(f"Passage [{passage.get('citation')}] ({dates}): {passage.get('text')}")
    for assessment in evidence.get("assessments", []):
        lines.append(f"Rule result: {assessment}")
    for note in evidence.get("notes", []):
        lines.append(f"Note: {note}")
    text = "\n".join(lines)
    return text[:MAX_EVIDENCE_CHARS]


def _normal(text: str) -> str:
    return _SPACE.sub(" ", text).strip().lower()


def score_of(results: Iterable[str]) -> int | None:
    """The score of one evaluator from its items' results."""
    found = set(results)
    if "serious" in found:
        return 0
    if "unsure" in found:
        return None
    return 1 if "minor" in found else 2


def check_verdict(raw: dict[str, Any], item: JudgeInput, evaluator: Evaluator) -> JudgeVerdict:
    """Validate a reply: its shape, and that each fault quotes text that is really there."""
    checked = raw.get("items")
    if not isinstance(checked, list) or not checked:
        return JudgeVerdict(None, problem="reply lists no items")
    if not all(isinstance(entry, dict) and entry.get("result") in RESULTS for entry in checked):
        return JudgeVerdict(None, problem="an item has no valid result")
    items = tuple(
        {key: str(entry.get(key) or "")[:500] for key in ("item", "result", "quote")}
        for entry in checked
    )
    reason = str(raw.get("reason") or "")[:500]
    sources = [_normal(getattr(item, name)) for name in evaluator.quote_from]
    faults = [entry for entry in items if entry["result"] in ("minor", "serious")]
    if not all(_normal(entry["quote"]) for entry in faults):
        return JudgeVerdict(None, items, reason, "a fault without a quote")
    invented = [
        entry
        for entry in faults
        if not any(_normal(entry["quote"]) in source for source in sources)
    ]
    if invented:
        where = " or the ".join(evaluator.quote_from)
        return JudgeVerdict(None, items, reason, f"{len(invented)} quote(s) not in the {where}")
    return JudgeVerdict(score_of(entry["result"] for entry in items), items, reason)


class LlmJudge:
    """One evaluator on a model behind the ``Reasoner`` interface."""

    def __init__(self, evaluator: Evaluator, reasoner: Reasoner) -> None:
        self.evaluator = evaluator
        self.model_id = reasoner.model_id
        self._reasoner = reasoner

    def grade(self, item: JudgeInput) -> JudgeVerdict:
        payload = {"question": item.question, "answer": item.answer}
        if self.evaluator.sees_evidence:
            payload["evidence"] = item.evidence
        elif item.request:
            payload["request"] = item.request
        try:
            reply = self._reasoner.complete(f"judge_{self.evaluator.name}", payload)
        except ModelCallFailed as exc:  # its message names the cause and holds no payload
            return JudgeVerdict(None, problem=f"call failed: {exc}")
        except Exception as exc:  # a failed call is an unusable verdict, not a crash
            return JudgeVerdict(None, problem=f"call failed: {type(exc).__name__}")
        used = {
            "model_id": reply.model_id,
            "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens},
        }
        try:
            raw = parse_json_object(reply.text)
        except ValueError:
            return JudgeVerdict(None, problem="reply is not JSON", **used)
        return JudgeVerdict(**{**check_verdict(raw, item, self.evaluator).__dict__, **used})


def panel_score(failed_checks: Sequence[str], scores: Iterable[int | None]) -> int | None:
    """The lowest score, 0 if a check failed. None: no serious fault, but a person must look."""
    scores = list(scores)
    if failed_checks or 0 in scores:
        return 0
    known = [score for score in scores if score is not None]
    return None if len(known) < len(scores) else min(known, default=2)


def claude_judge(name: str, *, model_id: str | None = None, client: Any = None) -> LlmJudge:
    """An evaluator on the Claude API. The SDK reads ANTHROPIC_API_KEY; it is billed.

    No refusal fallback: a verdict from another model would be counted as this one's.
    """
    from finops_agent.agents.anthropic_api import AnthropicReasoner

    evaluator = EVALUATORS[name]
    if client is None:
        import anthropic

        client = anthropic.Anthropic(timeout=120, max_retries=2)
    # max_tokens covers the thinking as well as the short verdict.
    reasoner = AnthropicReasoner(
        client,
        model_id or evaluator.model_id,
        prompts=JUDGE_PROMPTS,
        max_tokens=8000,
        effort=evaluator.effort,
    )
    return LlmJudge(evaluator, reasoner)


def bedrock_judge(name: str, model_id: str, region_name: str = "us-west-2") -> LlmJudge:
    """An evaluator on Bedrock. Needs AWS credentials and bedrock:InvokeModel; it is billed."""
    import boto3

    from finops_agent.agents.bedrock import BedrockReasoner

    client = boto3.client("bedrock-runtime", region_name=region_name)
    return LlmJudge(
        EVALUATORS[name],
        BedrockReasoner(client, model_id, prompts=JUDGE_PROMPTS, max_tokens=1024),
    )


__all__ = [
    "JUDGE_PROMPT_VERSION",
    "Judge",
    "JudgeInput",
    "JudgeVerdict",
    "LlmJudge",
    "bedrock_judge",
    "check_verdict",
    "claude_judge",
    "judge_evidence",
    "judge_request",
    "panel_score",
    "score_of",
]
