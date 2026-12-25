# Evaluation

Three questions are kept apart: is the agent right, are the checks and judges right, and does it stay right in use.

| Kind | What it tests | How |
|---|---|---|
| Offline evaluation | The agent, before release | Golden questions with known answers |
| Meta-evaluation | The deterministic checks and the LLM evaluators | Known errors planted into correct answers |
| Online evaluation | The agent in use | A daily sample for human review; built, not yet used on real traffic |

## Targets

| When | Measure | Target |
|---|---|---|
| Before release | Correct amounts | 100 %: one wrong amount blocks the release |
| Before release | Access-control and injection cases | 100 % |
| Before release | Questions that passed before | None may fail |
| Before release | LLM evaluators | At least 85 % agreement, at most 5 % of errors missed |
| Online | Answers sampled for a person | 5 % a day, plus every high-risk proposal |
| Online | Tool calls | Alert above 5 % failures in 5 minutes |
| Online | P95 latency | 10 s for simple questions, 30 s for multi-step ones |
| Online | Model cost | About 5 US cents a request |

## 1. Offline evaluation

**Release gate, scripted models.** 198 golden questions, 28 security cases and a retrieval ablation run in CI at no cost. Expected amounts come from separate reference SQL, never from the system under test. The scripted model can inject faults (a wrong amount, a skipped tool, malformed output), and CI plants one wrong amount to prove that the gate fails. This shows that the flow, the checks and the permissions work, not that a real model writes well.

**Real models** (December 2026, Claude Sonnet 5.5 and Haiku 5.5, synthetic data):

| Questions | First run | Latest |
|---|---|---|
| 39 held out from development | 36/39, all 18 access-control questions refused | 39/39 |
| 32 reworded: synonyms, typos, Chinese, requests to act | 24/32 | 29/32; the other 3 passed when rerun after fixes |
| 8 core, used for tuning | 6/8 | 8/8 |

The first run is the honest score. Failures were then read and fixed, so later runs only show that nothing broke. Recorded real drafts are replayed offline as regression tests.

## 2. Two layers that judge an answer

**Deterministic checks** (`finops_agent/checks/`) cover what has one right value: amounts, percentages and what they are a share of, months, cost basis, direction of a change, document versions, and whether each sentence rests on the evidence. The agent runs them on every draft before the user sees it: a failed draft is rewritten once, and if that fails too, only the figures or the source passages are shown.

**Three LLM evaluators** (`finops_agent/evals/judge_rubrics.py`) cover meaning, offline only. Each asks one question and uses a different model from the one that wrote the answer.

| Evaluator | Question | Model |
|---|---|---|
| Completeness | Is an approver, precondition or exception left out? | Claude Opus 5.6 |
| Faithfulness | Is something said that the evidence does not support? | Claude Sonnet 5.6 |
| Relevance | Is this an answer to the question asked? | Claude Sonnet 5.6 |

An evaluator goes through the answer item by item, marks each `ok`, `minor`, `serious` or `unsure`, and quotes the proof. Code verifies that the quote exists and turns the items into a score: 0 for any serious fault, 1 for minor ones only, 2 for none. The lowest score counts, so a missing approval cannot be averaged away. An unsure or unusable verdict goes to a person.

## 3. Meta-evaluation

79 errors were planted into 23 correct real-model answers. The label is certain by construction.

| Planted error | Count | Stopped by the checks | Stopped by its evaluator |
|---|---|---|---|
| Wrong amount | 17 | 17 | not sent |
| Superseded policy version | 5 | 5 | not sent |
| Unsupported claim | 23 | 21 | 23 |
| Missing condition | 11 | 0 | 11 |
| Answer to another question | 23 | 0 | 22 |

Together they stop all 79. Of the 23 correct answers they stop one, which did contain an unsupported sentence.

**Limits**

- These figures follow one round of fixes, rerun on the same answers: two gaps in what the evaluators were shown, and one planted label that was judged minor on review. On the first run completeness missed 1 of 12.
- Each evaluator saw 11 to 23 faulty answers, so one miss moves its rate by 4 to 9 points.
- Labels for comparison were made by an AI agent on another model, blind. A person's labels are still to come.

## Commands

```bash
python -m finops_agent.evals                                   # offline gate, free
python -m finops_agent.evals.live --set heldout --yes          # real models, billed
python -m finops_agent.evals.judge_report --help               # collect answers, run the evaluators
python -m finops_agent.evals.human_labels --help               # labelling page and comparison
```
