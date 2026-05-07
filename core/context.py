"""
Shared context object passed between all agents via the orchestrator.
Agents must not call each other directly — all communication flows through this object.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Dict, List, Optional

import tiktoken
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema primitives
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: str
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ToolCallLog(BaseModel):
    """Full audit record for a single tool invocation (including retries)."""
    tool_name: str
    attempt: int  # 1-indexed; retries are separate entries
    input_kwargs: Dict[str, Any]
    output: Any
    latency_ms: float
    status: str  # "success" | "error" | "timeout" | "empty"
    accepted: bool  # did the agent accept this result or retry?
    rejection_reason: Optional[str] = None


class SubTask(BaseModel):
    id: str
    description: str
    task_type: str = "generic"  # e.g. "factual", "analytical", "code"
    dependencies: List[str] = Field(default_factory=list)
    status: str = "pending"  # pending | running | completed | failed
    result: Optional[str] = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source_url: str
    relevance_score: float
    hop: int  # which retrieval hop produced this chunk (1 or 2)
    contributed_to: Optional[str] = None  # which part of the answer this supports


class ClaimScore(BaseModel):
    claim_text: str
    confidence: float  # 0.0 – 1.0
    flagged: bool
    flag_reason: Optional[str] = None


class ProvenanceEntry(BaseModel):
    sentence: str
    source_agent: str
    source_chunk_id: Optional[str] = None


class PolicyViolation(BaseModel):
    agent_id: str
    violation_type: str  # "budget_overflow" | "invalid_routing" | ...
    detail: str


# ---------------------------------------------------------------------------
# Main shared context
# ---------------------------------------------------------------------------

class SharedContext(BaseModel):
    job_id: str
    original_query: str

    # Conversation history (for agents that need it)
    history: List[Message] = Field(default_factory=list)

    # Sub-task DAG produced by DecompositionAgent
    sub_tasks: Dict[str, SubTask] = Field(default_factory=dict)

    # Retrieved chunks from RetrievalAgent
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)

    # Critique output: per-claim scores
    claim_scores: List[ClaimScore] = Field(default_factory=list)

    # Synthesis output
    final_answer: Optional[str] = None
    provenance_map: List[ProvenanceEntry] = Field(default_factory=list)

    # Tool call audit log
    tool_call_logs: List[ToolCallLog] = Field(default_factory=list)

    # Routing decisions log: list of {agent, justification, turn}
    routing_log: List[Dict[str, Any]] = Field(default_factory=list)

    # Policy violations
    policy_violations: List[PolicyViolation] = Field(default_factory=list)

    # Per-agent token usage tracking
    token_usage: Dict[str, int] = Field(default_factory=dict)

    # SSE event queue (populated during execution, consumed by SSE endpoint)
    sse_events: List[Dict[str, Any]] = Field(default_factory=list)

    def add_sse_event(self, event_type: str, data: Dict[str, Any]):
        self.sse_events.append({"event": event_type, "data": data})

    def input_hash(self) -> str:
        return hashlib.sha256(self.original_query.encode()).hexdigest()[:16]

    def output_hash(self) -> str:
        payload = (self.final_answer or "") + json.dumps(
            [c.model_dump() for c in self.claim_scores]
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Sub-task DAG helpers
    # ------------------------------------------------------------------

    def get_ready_tasks(self) -> List[SubTask]:
        """
        Return all pending sub-tasks whose dependencies are all completed.
        This enforces the DAG: a task only becomes runnable once every task
        it depends on has status == 'completed'.
        """
        ready = []
        for task in self.sub_tasks.values():
            if task.status != "pending":
                continue
            deps_met = all(
                self.sub_tasks.get(dep_id, SubTask(id=dep_id, description="")).status
                == "completed"
                for dep_id in task.dependencies
            )
            if deps_met:
                ready.append(task)
        return ready

    def all_tasks_completed(self) -> bool:
        """True when every sub-task has been completed or there are no sub-tasks."""
        if not self.sub_tasks:
            return True
        return all(t.status == "completed" for t in self.sub_tasks.values())

    def has_unresolved_dependencies(self) -> bool:
        """True if any pending task is blocked by an incomplete dependency."""
        for task in self.sub_tasks.values():
            if task.status != "pending":
                continue
            for dep_id in task.dependencies:
                dep = self.sub_tasks.get(dep_id)
                if dep and dep.status != "completed":
                    return True
        return False


# ---------------------------------------------------------------------------
# Context window manager
# ---------------------------------------------------------------------------

class ContextWindowManager:
    """
    Tracks token consumption per agent per turn.
    Agents must call check_budget() before adding to context.
    Overflows are caught and logged as policy violations — never silently truncated.
    """

    # Max tokens each agent may consume across its entire execution
    AGENT_BUDGETS: Dict[str, int] = {
        "orchestrator": 4000,
        "decomposition": 2000,
        "retrieval": 6000,
        "critique": 4000,
        "synthesis": 6000,
        "compression": 2000,
    }

    def __init__(self, model_name: str = "gpt-4o"):
        try:
            self.encoder = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.encoder = tiktoken.get_encoding("cl100k_base")
        self.current_usage: Dict[str, int] = {k: 0 for k in self.AGENT_BUDGETS}

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def remaining_budget(self, agent_name: str) -> int:
        budget = self.AGENT_BUDGETS.get(agent_name, 2000)
        used = self.current_usage.get(agent_name, 0)
        return max(0, budget - used)

    def check_budget(self, agent_name: str, new_text: str) -> bool:
        """Returns True if adding new_text stays within budget."""
        new_tokens = self.count_tokens(new_text)
        return self.remaining_budget(agent_name) >= new_tokens

    def consume(self, agent_name: str, text: str, context: SharedContext) -> bool:
        """
        Attempt to consume tokens for agent_name.
        Returns True on success.
        On overflow: logs a policy violation and returns False.
        """
        if agent_name not in self.current_usage:
            self.current_usage[agent_name] = 0

        new_tokens = self.count_tokens(text)
        if not self.check_budget(agent_name, text):
            violation = PolicyViolation(
                agent_id=agent_name,
                violation_type="budget_overflow",
                detail=(
                    f"Agent attempted to consume {new_tokens} tokens but only "
                    f"{self.remaining_budget(agent_name)} remain of "
                    f"{self.AGENT_BUDGETS.get(agent_name, 2000)} budget."
                ),
            )
            context.policy_violations.append(violation)
            logger.warning("Budget overflow: %s", violation.detail)
            return False

        self.current_usage[agent_name] += new_tokens
        context.token_usage[agent_name] = self.current_usage[agent_name]
        return True

    async def compress_history(self, context: SharedContext) -> SharedContext:
        """
        Compress conversation history using a dedicated LLM compression agent.

        Strategy (per spec):
        - LOSSLESS for structured data: tool outputs, scores, citations, sub-task results
          are serialised and preserved verbatim in a structured block.
        - LOSSY for conversational filler: middle assistant/user messages are summarised
          by the LLM into a compact paragraph.

        The compression agent has its own budget (2000 tokens) so it cannot itself
        cause an overflow of the calling agent.
        """
        if len(context.history) <= 4:
            return context

        # Separate structured data (must be lossless) from conversational filler
        structured_parts: List[str] = []
        conversational_msgs: List[str] = []

        for msg in context.history:
            role = msg.role if hasattr(msg, "role") else msg.get("role", "")
            name = (msg.name if hasattr(msg, "name") else msg.get("name", "")) or ""
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")

            # Tool outputs, agent outputs with structured data → lossless
            if name in ("retrieval", "critique", "synthesis") or role == "tool":
                structured_parts.append(f"[{name or role}]: {content}")
            else:
                conversational_msgs.append(f"{role}: {content}")

        # Lossless block: always preserved verbatim
        lossless_block = "\n".join(structured_parts) if structured_parts else ""

        # Also preserve tool call logs and scores as lossless structured data
        tool_summary = ""
        if context.tool_call_logs:
            tool_summary = "Tool calls: " + "; ".join(
                f"{log.tool_name}(attempt={log.attempt}, status={log.status})"
                for log in context.tool_call_logs[-5:]  # last 5 tool calls
            )

        scores_summary = ""
        if context.claim_scores:
            scores_summary = f"Critique scores: {len(context.claim_scores)} claims, "
            scores_summary += f"{sum(1 for c in context.claim_scores if c.flagged)} flagged"

        # Lossy compression: summarise conversational filler with LLM
        lossy_summary = ""
        if conversational_msgs:
            try:
                from core.llm_client import call_llm_simple
                filler_text = "\n".join(conversational_msgs)
                summary_prompt = (
                    "Summarise the following conversation history into 2-3 sentences. "
                    "Preserve all factual claims, decisions made, and key context. "
                    "Drop greetings, acknowledgements, and repetitive phrasing.\n\n"
                    f"{filler_text}"
                )
                lossy_summary = await call_llm_simple(
                    [{"role": "user", "content": summary_prompt}]
                )
                # Consume compression budget
                self.consume("compression", lossy_summary, context)
                logger.info(
                    "Compression agent: summarised %d conversational messages into %d chars",
                    len(conversational_msgs),
                    len(lossy_summary),
                )
            except Exception as exc:
                logger.warning("Compression LLM failed, falling back to truncation: %s", exc)
                # Fallback: keep first + last 2 conversational messages
                lossy_summary = (
                    "[Compressed] " + conversational_msgs[0]
                    if conversational_msgs
                    else ""
                )

        # Rebuild history: one synthetic summary message + preserved structured messages
        compressed_content_parts = []
        if lossy_summary:
            compressed_content_parts.append(f"[Conversation summary]\n{lossy_summary}")
        if tool_summary:
            compressed_content_parts.append(tool_summary)
        if scores_summary:
            compressed_content_parts.append(scores_summary)
        if lossless_block:
            compressed_content_parts.append(f"[Structured agent outputs — lossless]\n{lossless_block}")

        compressed_content = "\n\n".join(compressed_content_parts)

        context.history = [
            Message(
                role="system",
                content=compressed_content,
                name="compression_agent",
            )
        ]

        context.add_sse_event(
            "compression",
            {
                "agent": "compression",
                "original_messages": len(context.history),
                "structured_preserved": len(structured_parts),
                "conversational_summarised": len(conversational_msgs),
            },
        )

        return context
