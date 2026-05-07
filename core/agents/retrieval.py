"""
Retrieval-Augmented Agent — performs multi-hop reasoning across at least two
retrieved chunks before forming an answer. Cites which chunk contributed to
which part of the answer.

Dependency enforcement:
  Before executing, this agent calls context.get_ready_tasks() to find only
  the sub-tasks whose dependencies are all completed. It marks those tasks
  as 'running' before retrieval and 'completed' after. Tasks that are still
  blocked by unresolved dependencies are left in 'pending' state — the
  orchestrator will route back to retrieval in a subsequent turn once their
  prerequisites complete.
"""
from __future__ import annotations

import logging
import uuid
from typing import List, Optional

from pydantic import BaseModel, Field

from core.agents.base import BaseAgent
from core.context import Message, RetrievedChunk, SharedContext
from core.llm_client import call_llm_structured

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a retrieval-augmented reasoning agent.

You have access to retrieved text chunks. Your job is to:
1. Perform multi-hop reasoning: use at least TWO chunks to build your answer
2. For each part of your answer, cite which chunk_id it came from
3. If the chunks are insufficient, note what is missing

You must NOT answer from prior knowledge alone — ground every claim in a chunk.
"""

HOP2_SYSTEM_PROMPT = """You are performing a second retrieval hop.

Based on the first hop results, identify what additional information is needed
and formulate a follow-up search query to fill the gaps.
"""


class ChunkCitation(BaseModel):
    chunk_id: str
    contributed_to: str = Field(description="Which part of the answer this chunk supports")


class RetrievalAnswer(BaseModel):
    answer: str = Field(description="The answer grounded in the retrieved chunks")
    citations: List[ChunkCitation] = Field(
        description="Which chunks contributed to which parts of the answer"
    )
    gaps: Optional[str] = Field(
        default=None,
        description="What information was missing from the retrieved chunks",
    )


class FollowUpQuery(BaseModel):
    query: str = Field(description="Follow-up search query for the second hop")
    reasoning: str = Field(description="Why this follow-up is needed")


class RetrievalAgent(BaseAgent):
    async def execute(self, context: SharedContext) -> SharedContext:
        logger.info("RetrievalAgent executing for job %s", context.job_id)

        # ----------------------------------------------------------------
        # Dependency enforcement: only process tasks that are ready.
        # Tasks whose dependencies are not yet completed stay 'pending'.
        # ----------------------------------------------------------------
        ready_tasks = context.get_ready_tasks()
        blocked_tasks = [
            t for t in context.sub_tasks.values()
            if t.status == "pending" and t not in ready_tasks
        ]

        if context.sub_tasks:
            logger.info(
                "RetrievalAgent: %d ready tasks, %d blocked tasks",
                len(ready_tasks),
                len(blocked_tasks),
            )
            # Mark ready tasks as running
            for task in ready_tasks:
                task.status = "running"

        context.add_sse_event(
            "agent_start",
            {
                "agent": self.name,
                "job_id": context.job_id,
                "budget_remaining": self._remaining_budget(),
                "ready_tasks": [t.id for t in ready_tasks],
                "blocked_tasks": [t.id for t in blocked_tasks],
            },
        )

        # Build search query from original query + ready task descriptions
        # (completed tasks provide context; ready tasks are what we're solving now)
        completed_tasks = [
            t for t in context.sub_tasks.values()
            if t.status == "completed" and t.result
        ]
        task_context_parts = []
        if completed_tasks:
            task_context_parts.append(
                "Completed sub-tasks:\n" + "\n".join(
                    f"  - {t.id}: {t.description} → {t.result}" for t in completed_tasks
                )
            )
        if ready_tasks:
            task_context_parts.append(
                "Sub-tasks to resolve now:\n" + "\n".join(
                    f"  - {t.id} ({t.task_type}): {t.description}" for t in ready_tasks
                )
            )

        search_query = context.original_query
        if task_context_parts:
            search_query = (
                f"{context.original_query}\n\n"
                + "\n\n".join(task_context_parts)
            )

        # ---- HOP 1: web search ----
        context.add_sse_event(
            "tool_call",
            {"agent": self.name, "tool": "web_search", "hop": 1, "status": "pending"},
        )

        hop1_results = await self._call_tool(
            "web_search",
            {"query": search_query},
            context,
            accept_fn=lambda out: (
                bool(out and out.get("results")),
                "Empty search results" if not (out and out.get("results")) else None,
            ),
        )

        hop1_chunks: List[RetrievedChunk] = []
        if hop1_results and hop1_results.get("results"):
            for i, r in enumerate(hop1_results["results"][:3]):
                chunk = RetrievedChunk(
                    chunk_id=f"hop1_{i}_{uuid.uuid4().hex[:6]}",
                    text=r.get("snippet", ""),
                    source_url=r.get("url", ""),
                    relevance_score=r.get("relevance", 0.5),
                    hop=1,
                )
                hop1_chunks.append(chunk)
                context.retrieved_chunks.append(chunk)

        context.add_sse_event(
            "tool_call",
            {
                "agent": self.name,
                "tool": "web_search",
                "hop": 1,
                "status": "complete",
                "chunks_retrieved": len(hop1_chunks),
            },
        )

        # ---- Determine follow-up query for HOP 2 ----
        hop1_text = "\n\n".join(
            f"[{c.chunk_id}] (relevance={c.relevance_score})\n{c.text}"
            for c in hop1_chunks
        )

        followup_messages = [
            {"role": "system", "content": HOP2_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Original query: {context.original_query}\n\n"
                    f"First hop results:\n{hop1_text}\n\n"
                    "What follow-up search would fill the remaining gaps?"
                ),
            },
        ]
        followup, _ = await call_llm_structured(followup_messages, FollowUpQuery)

        # ---- HOP 2: follow-up search ----
        context.add_sse_event(
            "tool_call",
            {
                "agent": self.name,
                "tool": "web_search",
                "hop": 2,
                "status": "pending",
                "query": followup.query,
            },
        )

        hop2_results = await self._call_tool(
            "web_search",
            {"query": followup.query},
            context,
            accept_fn=lambda out: (
                bool(out and out.get("results")),
                "Empty search results" if not (out and out.get("results")) else None,
            ),
        )

        hop2_chunks: List[RetrievedChunk] = []
        if hop2_results and hop2_results.get("results"):
            for i, r in enumerate(hop2_results["results"][:3]):
                chunk = RetrievedChunk(
                    chunk_id=f"hop2_{i}_{uuid.uuid4().hex[:6]}",
                    text=r.get("snippet", ""),
                    source_url=r.get("url", ""),
                    relevance_score=r.get("relevance", 0.5),
                    hop=2,
                )
                hop2_chunks.append(chunk)
                context.retrieved_chunks.append(chunk)

        context.add_sse_event(
            "tool_call",
            {
                "agent": self.name,
                "tool": "web_search",
                "hop": 2,
                "status": "complete",
                "chunks_retrieved": len(hop2_chunks),
            },
        )

        # ---- Synthesize answer from both hops ----
        all_chunks = hop1_chunks + hop2_chunks
        chunks_text = "\n\n".join(
            f"[{c.chunk_id}] source={c.source_url} relevance={c.relevance_score}\n{c.text}"
            for c in all_chunks
        )

        answer_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Query: {context.original_query}\n\n"
                    f"Retrieved chunks:\n{chunks_text}\n\n"
                    "Provide a grounded answer with citations."
                ),
            },
        ]

        answer, meta = await call_llm_structured(answer_messages, RetrievalAnswer)

        # Update chunk citations in context
        for citation in answer.citations:
            for chunk in context.retrieved_chunks:
                if chunk.chunk_id == citation.chunk_id:
                    chunk.contributed_to = citation.contributed_to

        # ----------------------------------------------------------------
        # Mark ready tasks as completed now that retrieval has resolved them.
        # This unblocks their dependents for the next orchestrator turn.
        # ----------------------------------------------------------------
        for task in ready_tasks:
            task.status = "completed"
            task.result = answer.answer[:300]
            logger.info(
                "Task %s (%s) completed by retrieval agent", task.id, task.task_type
            )

        # Also complete any remaining pending tasks that have no dependencies
        # (simple queries with no decomposition)
        if not context.sub_tasks:
            pass  # no DAG, nothing to mark

        output_text = answer.model_dump_json()
        self._consume_budget(output_text, context)

        logger.info(
            "RetrievalAgent: answer with %d citations, gaps=%s, tasks_completed=%d",
            len(answer.citations),
            answer.gaps,
            len(ready_tasks),
        )

        context.add_sse_event(
            "agent_output",
            {
                "agent": self.name,
                "answer_preview": answer.answer[:200],
                "citations": [c.model_dump() for c in answer.citations],
                "chunks_total": len(all_chunks),
                "tasks_completed": [t.id for t in ready_tasks],
                "tasks_still_blocked": [t.id for t in blocked_tasks],
                "latency_ms": meta["latency_ms"],
                "budget_remaining": self._remaining_budget(),
            },
        )

        # Store answer in history for downstream agents
        context.history.append(
            Message(
                role="assistant",
                content=f"[RetrievalAgent]\n{answer.answer}",
                name="retrieval",
            )
        )

        return context
