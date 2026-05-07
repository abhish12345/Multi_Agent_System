"""
Synthesis Agent — merges outputs from all sub-agents, resolves contradictions
flagged by the critique agent, and produces a final answer with a provenance
map linking each sentence to its source agent and source chunk.

Token-by-token streaming:
  The final answer is streamed token-by-token to Redis pub/sub so the SSE
  endpoint can forward each token to the client in real time. The structured
  provenance/contradiction data is collected via a second structured call.
"""
from __future__ import annotations

import json
import logging
import os
from typing import List, Optional

from pydantic import BaseModel, Field

from core.agents.base import BaseAgent
from core.context import ProvenanceEntry, SharedContext
from core.llm_client import call_llm_structured, call_llm_stream

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SYSTEM_PROMPT = """You are a synthesis agent responsible for producing the final answer.

You receive:
1. Outputs from other agents (decomposition, retrieval)
2. Critique scores and flagged claims
3. Retrieved evidence chunks with source URLs

Your job:
1. Merge all agent outputs into a coherent final answer
2. Resolve any contradictions flagged by the critique agent — do NOT surface them to the user
3. For each sentence in your final answer, identify which agent and which chunk it came from
4. If a claim was flagged with low confidence, either correct it or omit it

Output format:
- final_answer: the complete, polished answer
- provenance: list of {sentence, source_agent, source_chunk_id} for every sentence
- contradictions_resolved: description of any contradictions you resolved and how
"""

STREAM_SYSTEM_PROMPT = """You are a synthesis agent. Write the final answer to the user's query.

Rules:
- Merge all provided agent outputs into one coherent, polished answer
- Resolve any contradictions flagged by the critique agent — do NOT mention them to the user
- Correct or omit any claims flagged with low confidence
- Write in clear, direct prose
- Do NOT include JSON, headers, or metadata — just the answer text
"""

PROVENANCE_SYSTEM_PROMPT = """You are a provenance mapper.

Given a final answer and the source materials it was derived from, produce a structured
provenance map: for each sentence in the final answer, identify which agent produced it
and which retrieved chunk (if any) it is grounded in.

Also describe any contradictions that were resolved and how.
"""


class ProvenanceItem(BaseModel):
    sentence: str = Field(description="A sentence from the final answer")
    source_agent: str = Field(
        description="Which agent produced the information (decomposition/retrieval/synthesis)"
    )
    source_chunk_id: Optional[str] = Field(
        default=None, description="Chunk ID if the sentence is grounded in a retrieved chunk"
    )


class SynthesisResult(BaseModel):
    provenance: List[ProvenanceItem] = Field(
        description="Provenance map: each sentence linked to its source"
    )
    contradictions_resolved: Optional[str] = Field(
        default=None,
        description="Description of contradictions resolved and how",
    )


class SynthesisAgent(BaseAgent):
    async def execute(self, context: SharedContext) -> SharedContext:
        logger.info("SynthesisAgent executing for job %s", context.job_id)

        context.add_sse_event(
            "agent_start",
            {
                "agent": self.name,
                "job_id": context.job_id,
                "budget_remaining": self._remaining_budget(),
            },
        )

        agent_outputs = self._collect_agent_outputs(context)
        critique_summary = self._format_critique(context)
        evidence_summary = self._format_evidence(context)

        user_content = (
            f"Original query: {context.original_query}\n\n"
            f"Agent outputs:\n{agent_outputs}\n\n"
            f"Critique findings:\n{critique_summary}\n\n"
            f"Retrieved evidence:\n{evidence_summary}"
        )

        # ----------------------------------------------------------------
        # PASS 1: Stream the final answer token-by-token to Redis + collect
        # ----------------------------------------------------------------
        stream_messages = [
            {"role": "system", "content": STREAM_SYSTEM_PROMPT},
            {"role": "user", "content": user_content + "\n\nWrite the final answer now."},
        ]

        context.add_sse_event(
            "synthesis_stream_start",
            {"agent": self.name, "job_id": context.job_id},
        )

        final_answer_tokens: List[str] = []
        token_count = 0

        try:
            import redis.asyncio as aioredis
            redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)

            async for token in call_llm_stream(stream_messages):
                final_answer_tokens.append(token)
                token_count += 1

                # Publish each token to Redis immediately so SSE can forward it
                payload = json.dumps({
                    "event": "synthesis_token",
                    "data": {"agent": "synthesis", "token": token, "index": token_count},
                })
                try:
                    await redis_client.publish(f"job:{context.job_id}:events", payload)
                    await redis_client.rpush(f"job:{context.job_id}:event_log", payload)
                except Exception as redis_exc:
                    logger.debug("Token publish failed (non-fatal): %s", redis_exc)

                # Also add to SSE event queue for batch persistence
                context.add_sse_event(
                    "synthesis_token",
                    {
                        "agent": self.name,
                        "token": token,
                        "index": token_count,
                    },
                )

            await redis_client.expire(f"job:{context.job_id}:event_log", 3600)
            await redis_client.aclose()

        except Exception as exc:
            logger.error("SynthesisAgent stream error: %s", exc)
            # Fall back to non-streaming structured call
            final_answer_tokens = [f"[Stream error: {exc}]"]

        final_answer = "".join(final_answer_tokens)
        context.final_answer = final_answer

        context.add_sse_event(
            "synthesis_stream_end",
            {
                "agent": self.name,
                "total_tokens": token_count,
                "answer_length": len(final_answer),
            },
        )

        # ----------------------------------------------------------------
        # PASS 2: Structured call for provenance map + contradiction notes
        # ----------------------------------------------------------------
        provenance_messages = [
            {"role": "system", "content": PROVENANCE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Final answer:\n{final_answer}\n\n"
                    f"Source materials:\n{user_content}"
                ),
            },
        ]

        try:
            result, meta = await call_llm_structured(provenance_messages, SynthesisResult)

            for item in result.provenance:
                context.provenance_map.append(
                    ProvenanceEntry(
                        sentence=item.sentence,
                        source_agent=item.source_agent,
                        source_chunk_id=item.source_chunk_id,
                    )
                )

            contradictions_resolved = result.contradictions_resolved
        except Exception as exc:
            logger.warning("SynthesisAgent provenance call failed: %s", exc)
            meta = {"latency_ms": 0}
            contradictions_resolved = None

        output_text = final_answer + json.dumps(
            [p.model_dump() for p in context.provenance_map]
        )
        self._consume_budget(output_text, context)

        logger.info(
            "SynthesisAgent: final answer (%d chars, %d tokens), %d provenance entries",
            len(final_answer),
            token_count,
            len(context.provenance_map),
        )

        context.add_sse_event(
            "agent_output",
            {
                "agent": self.name,
                "final_answer": final_answer,
                "provenance_count": len(context.provenance_map),
                "contradictions_resolved": contradictions_resolved,
                "token_count": token_count,
                "latency_ms": meta.get("latency_ms", 0),
                "budget_remaining": self._remaining_budget(),
            },
        )

        return context

    def _collect_agent_outputs(self, context: SharedContext) -> str:
        parts = []
        for msg in context.history:
            role = msg.role if hasattr(msg, "role") else msg.get("role", "")
            name = (msg.name if hasattr(msg, "name") else msg.get("name", "")) or ""
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            if role == "assistant":
                parts.append(f"[{name}]: {content}")

        completed = [t for t in context.sub_tasks.values() if t.status == "completed"]
        if completed:
            task_results = "\n".join(
                f"  {t.id} ({t.task_type}): {t.result}" for t in completed
            )
            parts.append(f"Sub-task results:\n{task_results}")

        return "\n\n".join(parts) if parts else "No prior agent outputs."

    def _format_critique(self, context: SharedContext) -> str:
        if not context.claim_scores:
            return "No critique performed yet."

        flagged = [c for c in context.claim_scores if c.flagged]
        lines = [
            f"Total claims evaluated: {len(context.claim_scores)}",
            f"Flagged claims: {len(flagged)}",
        ]
        for c in flagged:
            lines.append(
                f"  - FLAGGED (confidence={c.confidence:.2f}): '{c.claim_text}' — {c.flag_reason}"
            )
        return "\n".join(lines)

    def _format_evidence(self, context: SharedContext) -> str:
        if not context.retrieved_chunks:
            return "No retrieved evidence."
        return "\n".join(
            f"[{c.chunk_id}] hop={c.hop} relevance={c.relevance_score} "
            f"source={c.source_url}\n  {c.text[:300]}"
            for c in context.retrieved_chunks
        )
