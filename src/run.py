"""CLI entry point.

    python src/run.py triage "My order #12841 hasn't arrived and I'm furious"
    python src/run.py eval                     # score the pipeline on the gold set
    python src/run.py eval --save-baseline     # save results/ as the regression baseline
    python src/run.py eval --provider anthropic # use Claude instead of the mock

Everything runs offline with the mock provider by default — no API key needed.
"""

import argparse
import json
import os

from evaluate import compare_to_baseline, evaluate
from orchestrator import Orchestrator

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
BASELINE = os.path.join(RESULTS, "baseline.json")


def cmd_triage(args):
    tr = Orchestrator(args.provider).handle("adhoc", args.text)
    d = tr.to_dict()
    print(json.dumps(d, indent=2))


def cmd_eval(args):
    report = evaluate(provider=args.provider, judge_provider=args.provider)
    reg = compare_to_baseline(report, BASELINE)

    r = report
    print("=" * 60)
    print(f"AGENTIC SUPPORT TRIAGE — evaluation ({r['n_tickets']} tickets, "
          f"provider={r['provider']})")
    print("=" * 60)
    print(f"Routing    : category {r['routing']['category_accuracy_pct']}%  "
          f"priority {r['routing']['priority_accuracy_pct']}%")
    print(f"Extraction : order-id {r['extraction']['order_id_accuracy_pct']}%")
    print(f"Tools      : correct selection {r['tool_selection']['correct_pct']}%")
    e = r["escalation"]
    print(f"Escalation : precision {e['precision_pct']}%  recall {e['recall_pct']}%  "
          f"(false {e['false_escalations']}, missed {e['missed_escalations']})")
    print(f"Judge      : mean reply score {r['judge']['mean_reply_score']}")
    print(f"Cost       : ${r['cost']['total_usd']} total  "
          f"(${r['cost']['mean_per_ticket_usd']}/ticket)")
    l = r["latency_ms"]
    print(f"Latency    : mean {l['mean']}ms  p50 {l['p50']}ms  p95 {l['p95']}ms")
    print(f"Regression : {reg['status']}", reg.get("regressions") or "")
    print("=" * 60)

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if args.save_baseline:
        with open(BASELINE, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved baseline to {BASELINE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock", choices=["mock", "anthropic", "openai"])
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("triage", help="run one ticket end-to-end")
    t.add_argument("text")
    t.set_defaults(func=cmd_triage)

    e = sub.add_parser("eval", help="evaluate the pipeline on the gold set")
    e.add_argument("--save-baseline", action="store_true")
    e.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
