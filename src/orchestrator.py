"""Wires the agents into a pipeline and records a full trace per ticket.

Pipeline:  router -> extractor -> KB/tools -> responder

The orchestrator is deliberately *code*, not another LLM: control flow you can
read, test, and reason about. Each run produces a ``Trace`` capturing every
agent output, every tool call, and the token/cost/latency meter — the raw
material the evaluation harness scores against.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from agents import ExtractorAgent, KBAgent, ResponderAgent, RouterAgent
from llm import LLM
from schemas import Entities, Resolution, Routing
from tools import ToolLog


@dataclass
class Trace:
    ticket_id: str
    text: str
    routing: Routing
    entities: Entities
    resolution: Resolution
    tools_used: list
    cost_usd: float
    latency_ms: float

    def to_dict(self):
        return {
            "ticket_id": self.ticket_id,
            "text": self.text,
            "routing": self.routing.dict(),
            "entities": self.entities.dict(),
            "resolution": self.resolution.dict(),
            "tools_used": self.tools_used,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 2),
        }


class Orchestrator:
    def __init__(self, provider: str = "mock"):
        self.provider = provider
        self.router = RouterAgent()
        self.extractor = ExtractorAgent()
        self.kb = KBAgent()
        self.responder = ResponderAgent()

    def handle(self, ticket_id: str, text: str) -> Trace:
        llm = LLM.create(self.provider)  # fresh meter per ticket
        log = ToolLog()

        routing = self.router.run(llm, text)
        entities = self.extractor.run(llm, text)
        kb_id = self.kb.run(entities, text, log)
        resolution = self.responder.run(llm, text, kb_id, log)

        return Trace(
            ticket_id=ticket_id,
            text=text,
            routing=routing,
            entities=entities,
            resolution=resolution,
            tools_used=log.names(),
            cost_usd=llm.meter.total_cost,
            latency_ms=llm.meter.total_latency_ms,
        )
