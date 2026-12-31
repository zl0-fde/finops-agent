# FinOps Agent

A question-answering and optimization agent for enterprise cloud costs. It lets FinOps, engineering and finance teams ask questions about their cloud spending in plain language, detects cost anomalies, and recommends optimizations with projected savings. It answers "how much did project X spend", "why did it go up and what can we do about it", and "what does the policy say". Optimization suggestions open a ticket only after a human confirms them.

The model reads questions, chooses tools and words answers. Code does the rest: it builds the SQL, applies the caller's access, computes every amount, checks each answer before it is shown, and lets a ticket be raised only after a person approves.

Everything runs and is tested on one machine: each cloud component has a local stand-in behind the same interface. The data, the organization and the policies are synthetic. By default the models are scripted (no model API, no cost); adapters for the Claude API (`FINOPS_MODEL_PROVIDER=anthropic`) and Amazon Bedrock (`bedrock`) are included, see `.env.example`. It has not been deployed for real users.

- [Architecture](docs/architecture.md): how a request flows, permissions, persistence
- [Evaluation](docs/evaluation.md): what is measured, how, and the results
- [Runbook](docs/runbook.md): alerts, service levels, recovery

Developed with an AI coding assistant.

## Quick start

Requires Python 3.11+. Run from the project root; no cloud credentials are needed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m finops_agent.synthetic --small
.\.venv\Scripts\python.exe -m finops_agent.runtime.demo
.\.venv\Scripts\python.exe -m finops_agent.evals
.\.venv\Scripts\python.exe -m pytest
```

- `finops_agent.synthetic`: generates the synthetic Gold data (DuckDB) under `build/gold/`.
- `finops_agent.ingestion`: loads real bills in the FOCUS format into Gold instead. Each month must pass its checks and reconcile to the invoices before it is published. See `deploy/README.md`, "Real billing data".
- `finops_agent.runtime.demo`: 7 scenarios: two cost bases for one project, two projects sharing a name, a project outside the caller's scope, a credit that looks like a usage drop, last month asked before it is closed, a policy that changed between versions, and a combined analysis.
- `finops_agent.evals`: offline evaluation (Golden Set, retrieval ablation, authorization-bypass and injection cases). The report is written to `build/evals/report.json`; the exit code is 1 if the release gate fails. `--plant-wrong-amount` puts one wrong amount into one answer to show the gate fails (CI runs it).

### The app (API + React UI)

```bash
cd web && npm ci && npm run build && cd ..
FINOPS_DEMO_LOGIN=1 python -m finops_agent.api.serve      # http://127.0.0.1:8000
```

Or in containers, with Postgres: `docker compose up --build`, then http://127.0.0.1:8000. With no `.env` it is offline and free; `FINOPS_MODEL_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env` switch to Claude. For the UI with hot reload, run the API and `cd web && npm run dev` (http://127.0.0.1:5173). To put it on a server with HTTPS and a password, see [deploy/README.md](deploy/README.md).

Browser tests (Playwright, Chromium) start the API with the built UI themselves (`scripts/e2e_server.py`) and walk through sign-in, answers with evidence, scope, clarification, proposal review, the admin queue, anomalies and sign-out:

```bash
cd web && npx playwright install chromium && npm run build && npm run e2e
```

Set `E2E_PYTHON` if the project's Python is not `python` on the PATH.

## Architecture at a glance

```text
token (JWT, RS256) → AgentService (verify signature, redact, bind thread to user, re-authorize on resume)
  → LangGraph main graph: authenticate → input_guardrail → understand (triage) → validate (period, cost basis, project)
      → (clarify: ask a follow-up) → plan → execute_tools → merge_evidence → analyze → validate_evidence
      → risk_check → response_guardrail → (proposal → review: human confirmation) → audit
  → Tool gateway (MCP; role allowlist, error classification, bounded retries, audit)
      ├─ Query service (semantic catalog + SQL builder → DuckDB; Athena in production)
      ├─ Retrieval service (filter → BM25 + vector → RRF → rerank)
      └─ Fake Jira (the only write tool; deduplicated by proposal_id)
  Side channels: SQLite (tasks, evidence, audit, proposals; Postgres in production), OpenTelemetry traces, version bundle
```

- Simple data lookup: triage (Haiku role) → the cost analysis agent queries once → the Haiku role writes the answer.
- Policy questions: the policy agent can only retrieve, and the answer must cite the document ID and version.
- Optimization questions: the Supervisor dispatches the cost, optimization, and policy specialists in rounds, and tool calls within a round run in parallel. Business rules in code decide whether an action is feasible and worthwhile. Candidates that can be submitted become drafts, and a ticket is opened only after a human submits.
- Every amount in an answer must map to a fact ID and state its cost basis and period. If validation fails, the answer is rewritten once; if it fails again, only a table of numbers or the source passages are returned.

See [Architecture](docs/architecture.md) for details.

## Local stand-ins

| Production component | Local stand-in | Production adapter |
|---|---|---|
| Athena + S3 Gold | DuckDB + synthetic data | `query_service/athena.py` |
| Claude (Haiku / Sonnet) | `ScriptedReasoner` (rule-based, can inject errors) | `agents/bedrock.py`, `agents/anthropic_api.py` |
| Cohere Embed | Hashed vectors | `retrieval_service/bedrock_embedder.py`; bge-small-en-v1.5 on the CPU (`local_models.py`) |
| gte reranker model | Lexical scoring rules | gte-reranker-modernbert-base, ONNX int8 on the CPU (`local_models.py`) |
| OpenSearch | In-process BM25 + vector index | — |
| AgentCore Gateway / Runtime / Identity | MCP gateway, FastAPI, local key pair | `runtime/agentcore_entry.py` |
| RDS Postgres / DynamoDB | SQLite | Postgres (`FINOPS_STORE_URL=postgresql://…`: tables, `PostgresSaver`, `PostgresStore`); `persistence/dynamodb.py` |
| CloudWatch / X-Ray | OpenTelemetry, bounded in-memory buffer | OTLP export to Phoenix (`FINOPS_OTLP_ENDPOINT`) |

- Checks and prompts were tuned on real Claude Sonnet 4.6 answers on Bedrock; comments that cite "Claude Sonnet 4.6 on Bedrock" refer to those cases.
- `retrieval_service/prebuilt/` ships a prebuilt index of the synthetic policies, SOPs and catalogues and of public AWS, Azure and FinOps Foundation pages.
- AWS side: AgentCore Runtime entry (`runtime/agentcore_entry.py`), DynamoDB store (`persistence/dynamodb.py`), and a Terraform baseline in `infra/terraform/` (KMS, S3, Athena workgroup, CloudWatch logs).

## API

`finops_agent.api.app.create_app(runtime_factory)`; every endpoint except the health check requires a bearer token.

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Health check |
| `GET /v1/versions` | Current version bundle |
| `POST /v1/questions` | Ask a question |
| `POST /v1/questions/stream` | Ask a question; SSE stream of each step's progress and the result |
| `POST /v1/threads/{id}/reply` | Answer a follow-up question |
| `POST /v1/threads/{id}/review` | Submit or discard a proposal draft |
| `GET /v1/tasks/{id}` | Task, evidence, and audit trail (owner or admin) |
| `GET /v1/memory` | What is remembered about the caller (preferences, frequent topics) |
| `PUT /v1/memory/preferences` | Set the caller's default project and cost basis |
| `DELETE /v1/memory` | Delete everything remembered about the caller |
| `GET /demo/users`, `POST /demo/login` | Only with `FINOPS_DEMO_LOGIN=1`: a token for a preset demo user |

## Long-term memory

Per user, in the LangGraph Store (`PostgresStore`; `InMemoryStore` in tests), namespace `("user_memory", user_id)`, no embedding index: the user's own preferences (default project, default cost basis) and up to five frequent topics, summarised once a day by `python -m finops_agent.memory` with the small model. Memory only suggests: a vague question ("why is it up again?") gets the usual project offered, it is checked again against the user's current access, and nothing is queried until the user confirms. A project the user names wins. Memory never holds an amount; a summary that contains one is discarded.

## What offline testing cannot verify

- Quality of a real model's tool selection and answer writing: in the offline runs the model is scripted, so they show that the flow, validation, and permissions follow the rules.
- Real retrieval, embedding, and reranking quality; real latency and cost.
- Actual behavior of the managed runtime, Gateway, Identity, and CloudWatch.
- Whether the LLM evaluators agree with people: that needs human labels (`evals.human_labels`).
- Chart reading: the vision model is replaced by a stand-in in the tests; the checks on what it returns (page text, cost charts, review queue) are what is tested.

## Layout

```text
finops_agent/
  contracts/          Pydantic models exchanged between services
  synthetic/          Synthetic Gold data and failure scenarios
  ingestion/          FOCUS billing exports into Gold: checks, invoice reconciliation, register
  query_service/      Semantic catalog, SQL builder, executor, query service, MCP server
  retrieval_service/  Document parsing, chunking, indexing, retrieval, reranking, synthetic policy documents, MCP server
  ticketing/          Fake Jira
  tools/              MCP tool gateway
  agents/             Model interface, prompts, scripted model, Bedrock adapter
  checks/             Input/output checks, evidence and citation validation, business rules
  graph/              Main graph, state, proposal drafts
  identity/           JWT verification, permission table
  persistence/        Tasks, evidence, audit, proposals
  observability/      Traces and usage
  runtime/            Service entry point, local assembly, demo, version bundle, managed-runtime adapter
  memory/             Long-term memory: per-user records, daily topic summary
  api/                FastAPI, start-up from environment variables (serve.py)
  evals/              Offline evaluation
web/                  React + TypeScript UI (Vite), served by the API
deploy/               HTTPS and a password in front of the stack (Caddy)
tests/
docs/                 Architecture, evaluation, business scenarios, query enhancement, runbook
```
