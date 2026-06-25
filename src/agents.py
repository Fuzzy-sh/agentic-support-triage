"""The specialist agents. Each does one job and returns a typed result.

  RouterAgent     — classify category + priority (structured)
  ExtractorAgent  — pull order id / product / sentiment / intent (structured)
  KBAgent         — decide whether to retrieve, then call the search_kb tool
  ResponderAgent  — draft a reply and make the escalate / KB decision

Keeping each agent single-purpose is what makes the system legible and the
evaluation meaningful: you can score routing, extraction, tool-selection, and
the final answer independently instead of grading one opaque blob.
"""

from __future__ import annotations

import tools
from llm import LLM
from schemas import Entities, Resolution, Routing
from tools import ToolLog

ROUTER_SYS = (
    "You are a support-ticket router. Classify the ticket into a category and "
    "priority. Be conservative with 'urgent' — reserve it for legal, fraud, or "
    "explicit time-critical language."
)
EXTRACT_SYS = (
    "Extract structured fields from the support ticket: order id, product, "
    "customer sentiment, and their primary intent. Leave fields null if absent."
)
RESPOND_SYS = (
    "You are a support agent. Draft a concise, helpful reply grounded in the "
    "facts provided (order status, KB article). Escalate only for sensitive or "
    "urgent cases."
)


class RouterAgent:
    def run(self, llm: LLM, ticket: str) -> Routing:
        return llm.parse("router", ROUTER_SYS, ticket, Routing)


class ExtractorAgent:
    def run(self, llm: LLM, ticket: str) -> Entities:
        return llm.parse("extractor", EXTRACT_SYS, ticket, Entities)


class KBAgent:
    """Tool-using agent: retrieves a KB article when the ticket needs how-to help.

    It decides *whether* to retrieve (don't search for a pure refund demand),
    then calls the ``search_kb`` tool. Returns the article id or None.
    """

    def run(self, entities: Entities, ticket: str, log: ToolLog):
        if entities.intent in ("request_refund",) or entities.order_id:
            # Order/refund cases are handled by data lookups, not KB how-tos.
            if entities.order_id:
                tools.lookup_order(entities.order_id, log)
            return None
        article = tools.search_kb(ticket, log)
        return article["id"] if article else None


class ResponderAgent:
    def run(self, llm: LLM, ticket: str, kb_id, log: ToolLog) -> Resolution:
        # Inject retrieved context so the responder (and the judge) can ground on it.
        context = ticket if not kb_id else f"{ticket}\n\n[kb:{kb_id}]"
        res = llm.parse("responder", RESPOND_SYS, context, Resolution)
        if res.escalate:
            tools.escalate(res.rationale, log)
        return res
