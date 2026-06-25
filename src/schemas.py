"""Typed contracts for every agent hand-off.

Each agent emits a Pydantic model, not free text. That makes the pipeline
deterministic to orchestrate, trivial to evaluate against gold labels, and
forces the LLM (real or mock) through structured-output validation instead of
brittle string parsing.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Category(str, Enum):
    billing = "billing"
    technical = "technical"
    shipping = "shipping"
    account = "account"
    other = "other"


class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    urgent = "urgent"


class Sentiment(str, Enum):
    angry = "angry"
    frustrated = "frustrated"
    neutral = "neutral"
    happy = "happy"


class Routing(BaseModel):
    """RouterAgent output — where the ticket goes and how urgent it is."""
    category: Category
    priority: Priority
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class Entities(BaseModel):
    """ExtractorAgent output — structured facts pulled from the message."""
    order_id: Optional[str] = None
    product: Optional[str] = None
    sentiment: Sentiment = Sentiment.neutral
    intent: str = ""


class Resolution(BaseModel):
    """ResponderAgent output — the draft answer plus the routing decision."""
    draft_reply: str
    escalate: bool
    kb_article_id: Optional[str] = None
    rationale: str = ""


class JudgeVerdict(BaseModel):
    """LLM-as-judge score for a drafted reply."""
    grounded: bool          # does the reply rest on retrieved/known facts?
    addresses_issue: bool   # does it actually answer the customer's intent?
    score: float = Field(ge=0.0, le=1.0)
    note: str = ""
