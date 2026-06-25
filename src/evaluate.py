"""The evaluation harness — the half of agent work people skip.

Anyone can wire up agents that *look* like they work on a happy-path demo. The
question that decides whether you ship is: how do you know it works, and how do
you catch it regressing when a prompt or model changes? This harness scores a
run of the pipeline against gold labels across the dimensions that actually
matter for a triage system:

  - routing accuracy        (category + priority)
  - extraction accuracy     (order id exact match)
  - tool-selection accuracy (did the right tool fire when it should?)
  - escalation precision/recall (the costly errors are here)
  - cost & latency          (mean, p50, p95 — an SLA is a number, not a vibe)
  - LLM-as-judge            (reply grounded? does it address the issue?)

Run it against a saved baseline to catch regressions before they ship.
"""

from __future__ import annotations

import json
import os
from typing import List

from llm import LLM
from orchestrator import Orchestrator, Trace
from schemas import JudgeVerdict

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE_SYS = (
    "You are evaluating a support reply. Decide whether it is grounded in the "
    "provided facts and whether it addresses the customer's actual issue."
)


def _pct(num, den):
    return round(100 * num / den, 1) if den else 0.0


def _percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def expected_tools(gold) -> set:
    exp = set()
    if gold.get("gold_order_id"):
        exp.add("lookup_order")
    if gold.get("expects_kb"):
        exp.add("search_kb")
    if gold.get("gold_escalate"):
        exp.add("escalate")
    return exp


def evaluate(provider="mock", judge_provider="mock"):
    with open(os.path.join(_HERE, "data", "tickets.jsonl")) as f:
        gold = [json.loads(line) for line in f if line.strip()]

    orch = Orchestrator(provider)
    judge_llm = LLM.create(judge_provider)

    traces: List[Trace] = []
    cat_ok = pri_ok = order_ok = tool_ok = 0
    esc_tp = esc_fp = esc_fn = 0
    judge_scores = []

    for g in gold:
        tr = orch.handle(g["id"], g["text"])
        traces.append(tr)

        cat_ok += tr.routing.category.value == g["gold_category"]
        pri_ok += tr.routing.priority.value == g["gold_priority"]
        order_ok += (tr.entities.order_id or None) == (g.get("gold_order_id") or None)

        tool_ok += expected_tools(g).issubset(set(tr.tools_used))

        gold_esc = g["gold_escalate"]
        got_esc = tr.resolution.escalate
        esc_tp += gold_esc and got_esc
        esc_fp += (not gold_esc) and got_esc
        esc_fn += gold_esc and (not got_esc)

        verdict = judge_llm.parse("judge", JUDGE_SYS, tr.resolution.draft_reply
                                  + (f"\n[kb:{tr.resolution.kb_article_id}]"
                                     if tr.resolution.kb_article_id else ""), JudgeVerdict)
        judge_scores.append(verdict.score)

    n = len(gold)
    costs = [t.cost_usd for t in traces]
    lats = [t.latency_ms for t in traces]

    return {
        "n_tickets": n,
        "provider": provider,
        "routing": {
            "category_accuracy_pct": _pct(cat_ok, n),
            "priority_accuracy_pct": _pct(pri_ok, n),
        },
        "extraction": {"order_id_accuracy_pct": _pct(order_ok, n)},
        "tool_selection": {"correct_pct": _pct(tool_ok, n)},
        "escalation": {
            "precision_pct": _pct(esc_tp, esc_tp + esc_fp),
            "recall_pct": _pct(esc_tp, esc_tp + esc_fn),
            "false_escalations": esc_fp,
            "missed_escalations": esc_fn,
        },
        "judge": {"mean_reply_score": round(sum(judge_scores) / n, 3) if n else 0.0},
        "cost": {
            "total_usd": round(sum(costs), 6),
            "mean_per_ticket_usd": round(sum(costs) / n, 6) if n else 0.0,
        },
        "latency_ms": {
            "mean": round(sum(lats) / n, 2) if n else 0.0,
            "p50": _percentile(lats, 0.50),
            "p95": _percentile(lats, 0.95),
        },
    }


def compare_to_baseline(report, baseline_path, drop_threshold=2.0):
    """Regression gate: flag accuracy drops beyond ``drop_threshold`` points."""
    if not os.path.exists(baseline_path):
        return {"status": "no_baseline"}
    with open(baseline_path) as f:
        base = json.load(f)

    checks = {
        "category_accuracy_pct": ("routing", "category_accuracy_pct"),
        "tool_selection_pct": ("tool_selection", "correct_pct"),
        "escalation_recall_pct": ("escalation", "recall_pct"),
    }
    regressions = []
    for label, (sec, key) in checks.items():
        now, before = report[sec][key], base[sec][key]
        if before - now > drop_threshold:
            regressions.append({"metric": label, "baseline": before, "current": now})
    return {"status": "regressions" if regressions else "ok", "regressions": regressions}
