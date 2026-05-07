"""
Self-reflection tool — allows an agent to re-read its own previous outputs
within the session and identify contradictions.

Failure contract:
- Empty context_dump → raises ValueError (malformed input)
- No contradictions found → returns {"contradictions": [], "status": "clean"}
- LLM error → returns {"contradictions": [], "status": "error", "message": str(e)}
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def self_reflect(context_dump: str, _retry: int = 0) -> Dict[str, Any]:
    """
    Analyze previous outputs for internal contradictions.
    Runs synchronously (wraps async LLM call).
    """
    if not context_dump or not context_dump.strip():
        raise ValueError("Malformed input: context_dump cannot be empty")

    try:
        return asyncio.get_event_loop().run_until_complete(
            _async_reflect(context_dump)
        )
    except RuntimeError:
        # No event loop running — create one
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_async_reflect(context_dump))
        finally:
            loop.close()


async def _async_reflect(context_dump: str) -> Dict[str, Any]:
    from core.llm_client import call_llm_structured
    from pydantic import BaseModel, Field

    class Contradiction(BaseModel):
        span_a: str = Field(description="First contradicting statement")
        span_b: str = Field(description="Second contradicting statement")
        explanation: str = Field(description="Why these contradict each other")

    class ReflectionResult(BaseModel):
        contradictions: List[Contradiction] = Field(default_factory=list)
        summary: str = Field(description="Overall assessment of consistency")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a self-reflection module. Analyze the provided agent outputs "
                "for internal contradictions, inconsistencies, or conflicting claims. "
                "Be precise: quote the exact spans that contradict each other."
            ),
        },
        {
            "role": "user",
            "content": f"Agent outputs to analyze:\n\n{context_dump}",
        },
    ]

    try:
        result, _ = await call_llm_structured(messages, ReflectionResult)
        return {
            "contradictions": [c.model_dump() for c in result.contradictions],
            "summary": result.summary,
            "status": "clean" if not result.contradictions else "contradictions_found",
        }
    except Exception as exc:
        logger.error("Self-reflection LLM error: %s", exc)
        return {
            "contradictions": [],
            "summary": "Reflection failed",
            "status": "error",
            "message": str(exc),
        }
