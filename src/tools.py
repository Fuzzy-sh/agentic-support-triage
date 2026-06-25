"""Tools the agents can call — deterministic stand-ins for real integrations.

In production these would hit an order DB, a billing API, and a vector-search
knowledge base. Here they're backed by ``data/kb.json`` and a small fixture so
the demo is self-contained and tool-selection can be evaluated deterministically.

Each call is logged to a ``ToolLog`` so the orchestrator's trace shows exactly
which tools fired with which inputs — the observability half of agent evaluation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A tiny order fixture (id -> status). Real systems query a database.
_ORDERS = {
    "12841": "shipped, arriving Tue",
    "10233": "delayed at carrier",
    "99100": "delivered",
}


def _load_kb():
    with open(os.path.join(_HERE, "data", "kb.json")) as f:
        return json.load(f)


_KB = _load_kb()


@dataclass
class ToolCall:
    name: str
    args: dict
    result: str


@dataclass
class ToolLog:
    calls: List[ToolCall] = field(default_factory=list)

    def names(self):
        return [c.name for c in self.calls]


def lookup_order(order_id: str, log: ToolLog) -> str:
    result = _ORDERS.get(str(order_id), "no record found")
    log.calls.append(ToolCall("lookup_order", {"order_id": order_id}, result))
    return result


def search_kb(query: str, log: ToolLog) -> Optional[dict]:
    """Keyword-overlap retrieval over the KB (stands in for vector search)."""
    q = set(query.lower().split())
    best, best_score = None, 0
    for art in _KB:
        score = len(q & set((art["title"] + " " + art["keywords"]).lower().split()))
        if score > best_score:
            best, best_score = art, score
    result = best["id"] if best else "none"
    log.calls.append(ToolCall("search_kb", {"query": query}, result))
    return best


def escalate(reason: str, log: ToolLog) -> str:
    ticket = "ESC-" + str(abs(hash(reason)) % 10000)
    log.calls.append(ToolCall("escalate", {"reason": reason}, ticket))
    return ticket
