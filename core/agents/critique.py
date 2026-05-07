"""
Critique Agent — reviews the output of every other agent, assigns a structured
confidence score per claim, and flags specific spans of text it disagrees with
(not the output as a whole).
"""
from __future__ import annotations

import logging
from typing import List, Optional

from pydantic import BaseModel, Field

from core.agents.base import BaseAgent
from core.context import ClaimScore, SharedContext
from core.llm_client import call_llm_structured

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a rigorous critique agent.

Your job is to review the outputs produced by other agents and evaluate each
individual claim they make. You must:

1. Extract each distinct factual or analytical claim from the text
2. Assign a confidence score (0.0 = completely wrong, 1.0 = certainly correct)
3. Flag specific spans of text you disagree with (not the whole output)
4. Provide a brief reason for any flag

Rules:
- Be specific: flag the exact phrase or sentence, not the whole paragraph
- A confidence score < 0.6 should always be flagged
- Do NOT rewrite the content — only evaluate it
- If you have no disagreements, say so explicitly
"""


class ClaimEvaluation(BaseModel):
    claim_text: str = Field(description="The exact claim or span being evaluated")
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score: 0=wrong, 1=certainly correct"
    )
    flagged: bool = Field(description="Whether this claim should be flagged for review")
    flag_reason: Optional[str] = Field(
        default=None, description="Why this claim is flagged (required if flagged=True)"
    )


class CritiqueResult(BaseModel):
    claims: List[ClaimEvaluation] = Field(description="Per-claim evaluations")
    overall_assessment: str = Field(
        description="Brief overall assessment of the reviewed content"
    )
    agreement_with_synthesis: bool = Field(
        default=True,
        description="Whether the critique agent broadly agrees with the synthesis output",
    )
    contradiction_summary: Optional[str] = Field(
        default=None,
        description="If disagreeing with synthesis, describe the contradiction",
    )


class CritiqueAgent(BaseAgent):
    async def execute(self, context: SharedContext) -> SharedContext:
        logger.info("CritiqueAgent executing for job %s", context.job_id)

        context.add_sse_event(
            "agent_start",
            {
                "agent": self.name,
                "job_id": context.job_id,
                "budget_remaining": self._remaining_budget(),
            },
        )

        # Gather all agent outputs to critique
        content_to_review = self._gather_content(context)

        if not content_to_review.strip():
            logger.warning("CritiqueAgent: no content to review")
            context.add_sse_event(
                "agent_output",
                {"agent": self.name, "message": "No content to critique yet"},
            )
            return context

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original query: {context.original_query}\n\n"
                    f"Content to critique:\n\n{content_to_review}"
                ),
            },
        ]

        result, meta = await call_llm_structured(messages, CritiqueResult)

        # Store claim scores in context
        for claim in result.claims:
            context.claim_scores.append(
                ClaimScore(
                    claim_text=claim.claim_text,
                    confidence=claim.confidence,
                    flagged=claim.flagged,
                    flag_reason=claim.flag_reason,
                )
            )

        output_text = result.model_dump_json()
        self._consume_budget(output_text, context)

        flagged_count = sum(1 for c in result.claims if c.flagged)
        avg_confidence = (
            sum(c.confidence for c in result.claims) / len(result.claims)
            if result.claims
            else 1.0
        )

        logger.info(
            "CritiqueAgent: %d claims evaluated, %d flagged, avg_confidence=%.2f",
            len(result.claims),
            flagged_count,
            avg_confidence,
        )

        context.add_sse_event(
            "agent_output",
            {
                "agent": self.name,
                "claims_evaluated": len(result.claims),
                "flagged_count": flagged_count,
                "avg_confidence": avg_confidence,
                "overall_assessment": result.overall_assessment,
                "agreement_with_synthesis": result.agreement_with_synthesis,
                "contradiction_summary": result.contradiction_summary,
                "latency_ms": meta["latency_ms"],
                "budget_remaining": self._remaining_budget(),
            },
        )

        return context

    def _gather_content(self, context: SharedContext) -> str:
        """Collect all agent outputs from history and retrieved chunks."""
        parts = []

        # Agent history outputs
        for msg in context.history:
            role = msg.role if hasattr(msg, "role") else msg.get("role", "")
            name = (msg.name if hasattr(msg, "name") else msg.get("name", "")) or ""
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")

            if role == "assistant":
                parts.append(f"[{name or 'agent'}]: {content}")

        # Retrieved chunks summary
        if context.retrieved_chunks:
            chunk_summary = "\n".join(
                f"Chunk {c.chunk_id}: {c.text[:200]}" for c in context.retrieved_chunks[:5]
            )
            parts.append(f"\nRetrieved evidence:\n{chunk_summary}")

        # Final answer if already set
        if context.final_answer:
            parts.append(f"\nProposed final answer:\n{context.final_answer}")

        return "\n\n".join(parts)
