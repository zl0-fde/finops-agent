"""One cheap call per model role, to check the key and the model ids before a real run.

    FINOPS_MODEL_PROVIDER=anthropic ANTHROPIC_API_KEY=... python scripts/claude_smoke.py

Two short triage calls (a fraction of a cent). It prints the model that answered
and whether its reply passed the schema, or why the call failed; it never prints
the key.
"""

from __future__ import annotations

import os
import sys
import time

from pydantic import ValidationError

from finops_agent.agents.bedrock import ModelCallFailed
from finops_agent.agents.factory import build_models
from finops_agent.agents.reasoner import Triage, parse_json_object

# What the error type of a failed call usually means.
HINTS = {
    "TypeError": "no API key is set, or the installed anthropic SDK is too old: run "
    'pip install -e ".[anthropic]" in a virtual environment',
    "AuthenticationError": "the API key is not valid",
    "PermissionDeniedError": "the key may not use this model",
    "NotFoundError": "the model id does not exist",
    "BadRequestError": "the request was rejected; an account without credit also gives this",
    "RateLimitError": "rate or spend limit reached",
    "APIConnectionError": "no connection to api.anthropic.com",
    "APITimeoutError": "no reply in time",
}


def explain(exc: Exception) -> str:
    """The adapter's error (it carries the type only) with a hint for that type."""
    message = str(exc)
    hint = HINTS.get(message.rsplit(" ", 1)[-1])
    return f"{message}: {hint}" if hint else message


def main() -> int:
    if (os.environ.get("FINOPS_MODEL_PROVIDER") or "scripted") == "scripted":
        print("Set FINOPS_MODEL_PROVIDER=anthropic first.")
        return 2
    models = build_models()
    payload = {
        "question": "How much did PRJ-0102 spend in July 2025?",
        "today": "2026-06-22",
        "known_parameters": {},
    }
    ok = True
    for role in ("haiku", "sonnet"):
        started = time.perf_counter()
        try:
            reply = models[role].complete("triage", payload)
        except ModelCallFailed as exc:
            print(f"{role}: {models[role].model_id} FAILED ({explain(exc)})")
            ok = False
            continue
        elapsed = int((time.perf_counter() - started) * 1000)
        try:
            good = Triage.model_validate(parse_json_object(reply.text)).intent == "simple_lookup"
        except (ValidationError, ValueError):
            good = False
        ok &= good
        print(
            f"{role}: {reply.model_id} {'ok' if good else 'unexpected reply'} "
            f"({reply.input_tokens} in, {reply.output_tokens} out, {elapsed} ms)"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
