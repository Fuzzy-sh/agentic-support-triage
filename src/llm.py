"""One LLM interface, three backends — and a token/cost/latency meter on all of them.

    LLM.create("mock")      -> deterministic, offline, no API key (default)
    LLM.create("anthropic") -> Claude (claude-opus-4-8) via the Anthropic SDK
    LLM.create("openai")    -> GPT-4o via the OpenAI SDK

Every backend returns a *validated Pydantic object* (structured output), and every
call is metered: tokens in/out, USD cost, and latency. Treating cost and latency
as first-class — not afterthoughts — is the difference between a demo and a system
you can actually put in front of traffic.

The MockLLM is the important one: it lets the whole multi-agent pipeline and its
evaluation harness run end-to-end with no API key and no network, deterministically,
so the repo is reproducible by anyone. It's rule-based on purpose — it stands in for
a model the way a fake clock stands in for time in a unit test.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Type, TypeVar

from pydantic import BaseModel

from schemas import (
    Category,
    Entities,
    JudgeVerdict,
    Priority,
    Resolution,
    Routing,
    Sentiment,
)

T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output). Used to attach a real cost to every call.
PRICING = {
    "mock": (0.0, 0.0),
    "claude-opus-4-8": (5.0, 25.0),
    "gpt-4o": (2.5, 10.0),
}


@dataclass
class Call:
    agent: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cost_usd: float


@dataclass
class Meter:
    """Accumulates per-call usage so the report can show cost/latency per pipeline."""
    calls: List[Call] = field(default_factory=list)

    def record(self, agent, tin, tout, latency_ms, model):
        pin, pout = PRICING.get(model, (0.0, 0.0))
        cost = tin / 1e6 * pin + tout / 1e6 * pout
        self.calls.append(Call(agent, tin, tout, latency_ms, cost))

    @property
    def total_cost(self):
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_latency_ms(self):
        return sum(c.latency_ms for c in self.calls)


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LLM:
    """Base interface. Subclasses implement ``_parse``; the base meters it."""

    model = "mock"

    def __init__(self):
        self.meter = Meter()

    @staticmethod
    def create(provider: str = "mock") -> "LLM":
        if provider == "mock":
            return MockLLM()
        if provider == "anthropic":
            return AnthropicLLM()
        if provider == "openai":
            return OpenAILLM()
        raise ValueError(f"unknown provider: {provider}")

    def parse(self, agent: str, system: str, user: str, schema: Type[T]) -> T:
        t0 = time.perf_counter()
        obj, tin, tout = self._parse(system, user, schema)
        self.meter.record(agent, tin, tout, (time.perf_counter() - t0) * 1000, self.model)
        return obj

    def _parse(self, system, user, schema):  # pragma: no cover - overridden
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Offline deterministic backend
# --------------------------------------------------------------------------- #

_ORDER_RE = re.compile(r"(?:order|#)\s*#?\s*([A-Z]{0,3}\d{4,})", re.I)


class MockLLM(LLM):
    """Deterministic, rule-based stand-in. Keyword heuristics per schema.

    Not meant to be a *good* classifier — meant to be a *fixed* one, so the
    evaluation harness measures the harness, not model nondeterminism.
    """

    model = "mock"

    def _parse(self, system, user, schema):
        text = user.lower()
        tin, tout = _est_tokens(system + user), 40

        if schema is Routing:
            return self._route(user, text), tin, tout
        if schema is Entities:
            return self._entities(user, text), tin, tout
        if schema is Resolution:
            return self._resolution(user, text), tin, tout
        if schema is JudgeVerdict:
            return self._judge(user, text), tin, tout
        raise ValueError(f"MockLLM has no rule for {schema}")

    def _route(self, user, text) -> Routing:
        kw = {
            Category.billing: ["refund", "charge", "invoice", "payment", "billed", "price"],
            Category.shipping: ["ship", "deliver", "tracking", "arrive", "package", "order"],
            Category.technical: ["error", "crash", "bug", "broken", "login", "not work", "fail"],
            Category.account: ["password", "account", "email", "cancel", "subscription", "reset"],
        }
        scores = {c: sum(w in text for w in words) for c, words in kw.items()}
        category = max(scores, key=scores.get) if any(scores.values()) else Category.other
        hit = scores[category] if category in scores else 0

        urgent = any(w in text for w in ["urgent", "asap", "immediately", "lawyer", "fraud", "charged twice"])
        angry = any(w in text for w in ["angry", "furious", "terrible", "worst", "unacceptable", "!!"])
        if urgent:
            priority = Priority.urgent
        elif angry or category == Category.billing:
            priority = Priority.high
        elif category == Category.other:
            priority = Priority.low
        else:
            priority = Priority.medium

        confidence = min(0.95, 0.55 + 0.15 * hit)
        return Routing(
            category=category,
            priority=priority,
            confidence=round(confidence, 2),
            reason=f"matched {hit} {category.value} keyword(s)"
            + ("; urgency signal present" if urgent else ""),
        )

    def _entities(self, user, text) -> Entities:
        m = _ORDER_RE.search(user)
        order_id = m.group(1).upper() if m else None

        product = None
        for p in ["widget", "pro plan", "starter plan", "headset", "charger", "subscription"]:
            if p in text:
                product = p
                break

        if any(w in text for w in ["furious", "worst", "unacceptable", "ridiculous"]):
            sentiment = Sentiment.angry
        elif any(w in text for w in ["frustrat", "annoy", "still not", "again"]):
            sentiment = Sentiment.frustrated
        elif any(w in text for w in ["thanks", "great", "love", "appreciate"]):
            sentiment = Sentiment.happy
        else:
            sentiment = Sentiment.neutral

        intent = "request_refund" if "refund" in text else (
            "track_order" if order_id or "where" in text else (
                "fix_problem" if any(w in text for w in ["error", "broken", "not work"]) else "general_inquiry"
            )
        )
        return Entities(order_id=order_id, product=product, sentiment=sentiment, intent=intent)

    def _resolution(self, user, text) -> Resolution:
        escalate = any(w in text for w in ["lawyer", "fraud", "charged twice", "chargeback"]) or "urgent" in text
        # The KB article id, if present, is injected into ``user`` by the KB agent.
        m = re.search(r"\[kb:([a-z0-9\-]+)\]", user)
        kb_id = m.group(1) if m else None
        reply = "Thanks for reaching out — "
        if "refund" in text:
            reply += "I've reviewed your request and started the refund process."
        elif kb_id:
            reply += "here's how to resolve this based on our help center."
        else:
            reply += "a specialist will follow up with next steps shortly."
        return Resolution(
            draft_reply=reply,
            escalate=escalate,
            kb_article_id=kb_id,
            rationale="escalated: sensitive/urgent signal" if escalate else "standard handling",
        )

    def _judge(self, user, text) -> JudgeVerdict:
        # A generic "a specialist will follow up" punt is NOT grounded in any
        # specific fact — only a KB article or a concrete action counts.
        grounded = "[kb:" in user or "refund process" in text
        addresses = any(w in text for w in ["refund", "resolve", "follow up", "next steps"])
        score = 0.5 + 0.25 * grounded + 0.25 * addresses
        return JudgeVerdict(
            grounded=grounded,
            addresses_issue=addresses,
            score=round(score, 2),
            note="heuristic offline judge",
        )


# --------------------------------------------------------------------------- #
# Real backends (used only when an API key is set; not exercised offline)
# --------------------------------------------------------------------------- #

class AnthropicLLM(LLM):
    """Claude backend. Uses structured outputs via ``messages.parse``."""

    model = "claude-opus-4-8"

    def __init__(self):
        super().__init__()
        import anthropic  # imported lazily so the mock path needs no dependency

        self.client = anthropic.Anthropic()

    def _parse(self, system, user, schema):
        resp = self.client.messages.parse(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        u = resp.usage
        return resp.parsed_output, u.input_tokens, u.output_tokens


class OpenAILLM(LLM):
    """GPT-4o backend via the OpenAI structured-output parse helper."""

    model = "gpt-4o"

    def __init__(self):
        super().__init__()
        from openai import OpenAI

        self.client = OpenAI()

    def _parse(self, system, user, schema):
        resp = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=schema,
        )
        u = resp.usage
        return resp.choices[0].message.parsed, u.prompt_tokens, u.completion_tokens
