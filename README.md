# Agentic Support Triage — multi-agent NLP with a built-in evaluation harness

A small, production-minded **multi-agent system** that triages and resolves support
tickets — and, crucially, an **evaluation harness that scores whether it actually
works** and catches regressions when a prompt or model changes.

Most agent demos stop at the happy path: wire up some agents, show one good run,
ship the screenshot. The hard half — and the half that decides whether you can put
an agent in front of real traffic — is **evaluation and observability**: routing
accuracy, tool-selection correctness, the cost of a missed escalation, latency at
p95, and whether the drafted reply is actually grounded. This repo does both halves.

It runs **fully offline with a deterministic mock LLM** (no API key, no network), and
swaps to **Claude (`claude-opus-4-8`)** or **GPT-4o** by changing one flag.

**📓 Start here:** [`notebooks/01_agentic_triage_walkthrough.ipynb`](notebooks/01_agentic_triage_walkthrough.ipynb)
— the pipeline walked end to end with executed output, then the harness isolating the two
tickets it gets wrong (`t14` missed escalation, `t15` category boundary) and the regression
gate firing on a simulated degradation. Runs offline, no API key.

## Architecture

```
ticket text
    │
    ▼
RouterAgent ──▶ ExtractorAgent ──▶ KBAgent (tools) ──▶ ResponderAgent
 category        order_id            lookup_order        draft reply
 priority        product             search_kb           escalate?
 (structured)    sentiment / intent  escalate            (structured)
    │                                                         │
    └──────────────── Orchestrator records a full Trace ──────┘
                  (every agent output, every tool call, tokens / cost / latency)
                                     │
                                     ▼
                          Evaluation harness  ── scores vs gold labels,
                                                  gates against a baseline
```

Each agent does **one** job and returns a **typed Pydantic object**, not free text.
That is what makes the system legible and the evaluation meaningful — you score
routing, extraction, tool-selection, and the final answer *independently* instead of
grading one opaque blob.

## What it does

- **Router agent** (`src/agents.py`) — classifies category + priority with a
  confidence and a reason (structured output).
- **Extractor agent** — pulls order id, product, sentiment, and intent.
- **KB / tool agent** (`src/tools.py`) — decides *whether* to retrieve, then calls
  real tools: `lookup_order`, `search_kb` (keyword retrieval over `data/kb.json`),
  and `escalate`. Every call is logged for the trace.
- **Responder agent** — drafts a grounded reply and makes the escalate decision.
- **Orchestrator** (`src/orchestrator.py`) — deterministic code (not another LLM)
  that wires the agents and records a full `Trace` per ticket, including the
  token / cost / latency meter.
- **Evaluation harness** (`src/evaluate.py`) — the centerpiece. Scores a run against
  gold labels and **gates against a saved baseline** to catch regressions:
  - routing accuracy (category + priority)
  - extraction accuracy (order-id exact match)
  - **tool-selection accuracy** — did the right tool fire when it should have?
  - **escalation precision / recall** — the expensive errors live here
  - cost & latency (mean / p50 / p95)
  - **LLM-as-a-judge** — is the reply grounded in retrieved facts, and does it
    address the customer's actual issue?
- **Uniform LLM interface** (`src/llm.py`) — `MockLLM` (offline, deterministic) and
  `AnthropicLLM` / `OpenAILLM` behind one `parse()` call, all metered identically.

## Why these choices (design notes)

- **Evaluation is the product, not an afterthought.** The interesting question is
  never "can it answer one ticket" — it's "how do you know it works, and how do you
  catch it breaking?" The harness is deliberately the largest, most detailed module.
- **Escalation is measured by precision *and* recall, separately.** In triage the
  costly mistake is the *missed* escalation (a fraud or legal ticket handled as
  routine). The default run surfaces exactly one — see the example output — which is
  the point: an honest harness shows you the failure instead of hiding it behind an
  average.
- **Structured outputs over string parsing.** Every agent boundary is a validated
  schema, so a malformed hand-off fails loudly at the boundary instead of silently
  corrupting a downstream step.
- **Orchestration is code, not a mega-prompt.** Control flow you can read, test, and
  reason about — LLMs are used for the language-understanding leaves, not the spine.
- **Cost and latency are first-class.** A 2% accuracy gain that triples cost-per-ticket
  or blows the p95 SLA may not ship. Those numbers are in the report, per provider.
- **Deterministic mock by design.** The `MockLLM` is rule-based on purpose — it stands
  in for a model the way a fake clock stands in for time in a unit test, so the harness
  measures *the harness*, reproducibly, with no API key.

## Run it

```bash
pip install -r requirements.txt   # only pydantic is needed for the offline demo

# triage a single ticket (offline, no API key):
python src/run.py triage "My order #12841 hasn't arrived and I'm furious"

# evaluate the whole pipeline on the labeled gold set:
python src/run.py eval

# save the current scores as the regression baseline:
python src/run.py eval --save-baseline

# run against a real model instead of the mock:
ANTHROPIC_API_KEY=sk-... python src/run.py --provider anthropic eval
OPENAI_API_KEY=sk-...    python src/run.py --provider openai eval
```

## Example output

```
============================================================
AGENTIC SUPPORT TRIAGE — evaluation (15 tickets, provider=mock)
============================================================
Routing    : category 93.3%  priority 100.0%
Extraction : order-id 100.0%
Tools      : correct selection 93.3%
Escalation : precision 100.0%  recall 75.0%  (false 0, missed 1)
Judge      : mean reply score 0.933
Cost       : $0.0 total  ($0.0/ticket)
Latency    : mean 0.04ms  p50 0.03ms  p95 0.07ms
Regression : ok
============================================================
```

Read the bottom-line story, not just the top number: category routing is **93.3%**
(the harness catches a genuine "I can't log into my account / login error" case that
sits on the account–technical boundary), and escalation **recall is 75% — one missed
escalation** on a "double charged me, fix this asap" ticket that should have been
flagged. That single surfaced miss is the whole reason the harness exists. Cost is
`$0` because the offline mock is free; with `--provider anthropic` the cost and
latency columns populate with real per-ticket economics.

A single triage trace (`results/trace_example.json`) shows the full structured
hand-off for one ticket — routing, extracted entities, tools fired, the drafted
reply, and the escalation decision.

## Project structure

```
agentic-support-triage/
├── notebooks/            # narrated walkthrough with executed output
├── src/
│   ├── schemas.py        # typed agent contracts (Pydantic)
│   ├── llm.py            # MockLLM + Anthropic + OpenAI behind one metered interface
│   ├── tools.py          # lookup_order, search_kb, escalate (+ tool log)
│   ├── agents.py         # router / extractor / KB / responder
│   ├── orchestrator.py   # pipeline + per-ticket Trace
│   ├── evaluate.py       # the evaluation harness + regression gate
│   └── run.py            # CLI: triage | eval
├── data/
│   ├── tickets.jsonl     # labeled gold set (category, priority, order id, escalate)
│   └── kb.json           # knowledge base for the retrieval tool
├── results/              # eval_report.json, baseline.json, trace_example.json
└── requirements.txt
```

This consolidates the strongest threads from a set of agent/NLP experiments —
multi-agent orchestration, function/tool calling, structured outputs, a router, and
agent evaluation/observability — into one coherent, runnable system.
