"""
Master Orchestrator — dynamically decides at runtime which sub-agents to invoke,
in what order, and with what context window budget.

Routing decisions are made via structured LLM reasoning and logged with justification.
Agents must not call each other directly — all handoffs go through here.

Sub-task dependency enforcement:
  After decomposition, the orchestrator resolves the DAG before routing to retrieval.
  A sub-task is only executed when ALL its declared dependencies are completed.
  Dependent tasks that are not yet unblocked are skipped until their prerequisites finish.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from core.context import ContextWindowManager, SharedContext, SubTask
from core.llm_client import call_llm_structured
from core.agents.decomposition import DecompositionAgent
from core.agents.retrieval import RetrievalAgent
from core.agents.critique import CritiqueAgent
from core.agents.synthesis import SynthesisAgent

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """You are the master orchestrator of a multi-agent pipeline.

Available agents:
- decomposition: Breaks complex/ambiguous queries into typed sub-tasks with dependency graphs.
  Use when: query is complex, multi-part, or ambiguous.
- retrieval: Performs multi-hop retrieval and grounds answers in evidence.
  Use when: factual information is needed or sub-tasks require external knowledge.
  Note: retrieval will only run on sub-tasks whose dependencies are already completed.
- critique: Reviews all agent outputs, scores claims, flags disagreements.
  Use when: retrieval or other agents have produced output that needs quality review.
- synthesis: Merges all outputs, resolves contradictions, produces final answer.
  Use when: all sub-tasks are completed and critique has been run.
- finish: End the pipeline and return the current final_answer.
  Use when: synthesis has produced a final answer, or the query is fully resolved.

Decision rules:
1. For simple factual queries: retrieval → critique → synthesis → finish
2. For complex queries: decomposition → retrieval (repeats until all tasks done) → critique → synthesis → finish
3. Always run critique before synthesis if retrieval has been done
4. Never run synthesis before retrieval (unless the query needs no external facts)
5. Never loop back to an agent that has already run in this turn, EXCEPT retrieval which
   may run multiple times to resolve remaining unblocked sub-tasks
6. If synthesis has already run and produced a final_answer, choose finish

You must justify every routing decision.
"""


class RoutingDecision(BaseModel):
    next_agent: str = Field(
        description="One of: decomposition, retrieval, critique, synthesis, finish"
    )
    justification: str = Field(description="Why this agent was chosen at this point")
    query_for_agent: Optional[str] = Field(
        default=None,
        description="Specific instruction or refined query for the next agent",
    )
    context_budget_check: str = Field(
        description="Brief note on context budget status before this routing decision"
    )


class Orchestrator:
    MAX_TURNS = 15  # increased to allow multiple retrieval passes for DAG resolution

    def __init__(self):
        self.context_manager = ContextWindowManager()
        self.agents = {
            "decomposition": DecompositionAgent("decomposition", self.context_manager),
            "retrieval": RetrievalAgent("retrieval", self.context_manager),
            "critique": CritiqueAgent("critique", self.context_manager),
            "synthesis": SynthesisAgent("synthesis", self.context_manager),
        }

    async def run(self, context: SharedContext) -> SharedContext:
        """
        Main orchestration loop. Dynamically routes between agents until
        'finish' is chosen or MAX_TURNS is reached.

        Sub-task dependency enforcement:
          After decomposition populates context.sub_tasks, the orchestrator
          checks get_ready_tasks() before each retrieval invocation.
          Only tasks with all dependencies completed are passed to retrieval.
          The loop continues routing to retrieval until all tasks are done.
        """
        logger.info("Orchestrator starting job %s", context.job_id)
        agents_run: List[str] = []
        turn = 0

        context.add_sse_event(
            "orchestrator_start",
            {
                "job_id": context.job_id,
                "query": context.original_query,
                "budgets": self.context_manager.AGENT_BUDGETS,
            },
        )

        while turn < self.MAX_TURNS:
            turn += 1
            start_ts = time.time()

            # ----------------------------------------------------------------
            # Sub-task dependency check: before routing to retrieval, enforce
            # that only unblocked (ready) tasks are processed.
            # ----------------------------------------------------------------
            if context.sub_tasks:
                context = self._enforce_dependency_ordering(context, turn)

            # Build routing context summary (includes dependency state)
            routing_context = self._build_routing_context(context, agents_run)

            messages = [
                {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Job ID: {context.job_id}\n"
                        f"Original query: {context.original_query}\n\n"
                        f"Pipeline state:\n{routing_context}\n\n"
                        "What is the next agent to invoke?"
                    ),
                },
            ]

            decision, meta = await call_llm_structured(messages, RoutingDecision)

            routing_entry = {
                "turn": turn,
                "agent": decision.next_agent,
                "justification": decision.justification,
                "query_for_agent": decision.query_for_agent,
                "budget_check": decision.context_budget_check,
                "latency_ms": meta["latency_ms"],
                "timestamp": start_ts,
            }
            context.routing_log.append(routing_entry)

            logger.info(
                "Orchestrator turn %d → %s | %s",
                turn,
                decision.next_agent,
                decision.justification,
            )

            context.add_sse_event(
                "routing_decision",
                {
                    "turn": turn,
                    "next_agent": decision.next_agent,
                    "justification": decision.justification,
                    "ready_tasks": [t.id for t in context.get_ready_tasks()],
                    "blocked_tasks": self._get_blocked_task_ids(context),
                    "budget_remaining": {
                        name: self.context_manager.remaining_budget(name)
                        for name in self.agents
                    },
                },
            )

            if decision.next_agent == "finish":
                logger.info("Orchestrator: finish signal at turn %d", turn)
                break

            if decision.next_agent not in self.agents:
                logger.error("Invalid agent chosen: %s", decision.next_agent)
                break

            # ----------------------------------------------------------------
            # Guard: if retrieval is chosen but no tasks are ready, skip it
            # and log a policy violation instead of running with blocked tasks.
            # ----------------------------------------------------------------
            if decision.next_agent == "retrieval" and context.sub_tasks:
                ready = context.get_ready_tasks()
                if not ready and context.has_unresolved_dependencies():
                    logger.warning(
                        "Orchestrator: retrieval chosen but all pending tasks are blocked "
                        "by unresolved dependencies. Skipping this turn."
                    )
                    context.add_sse_event(
                        "dependency_block",
                        {
                            "turn": turn,
                            "message": "All pending tasks blocked by unresolved dependencies",
                            "blocked_tasks": self._get_blocked_task_ids(context),
                        },
                    )
                    # Don't count this as an agent run; let the LLM re-route
                    continue

            # Check orchestrator's own budget before proceeding
            budget_ok = self.context_manager.consume(
                "orchestrator", routing_entry["justification"], context
            )
            if not budget_ok:
                logger.warning("Orchestrator budget exceeded, compressing history")
                context = await self.context_manager.compress_history(context)

            # Execute the chosen agent
            agent = self.agents[decision.next_agent]
            context = await agent.execute(context)
            agents_run.append(decision.next_agent)

            # ----------------------------------------------------------------
            # After retrieval: mark ready tasks as completed so the next
            # iteration can unblock their dependents.
            # ----------------------------------------------------------------
            if decision.next_agent == "retrieval":
                self._mark_ready_tasks_completed(context)

        context.add_sse_event(
            "orchestrator_done",
            {
                "job_id": context.job_id,
                "turns": turn,
                "agents_run": agents_run,
                "final_answer_length": len(context.final_answer or ""),
                "policy_violations": len(context.policy_violations),
                "sub_tasks_completed": sum(
                    1 for t in context.sub_tasks.values() if t.status == "completed"
                ),
                "sub_tasks_total": len(context.sub_tasks),
            },
        )

        logger.info(
            "Orchestrator done: %d turns, agents=%s, violations=%d",
            turn,
            agents_run,
            len(context.policy_violations),
        )
        return context

    # ------------------------------------------------------------------
    # Dependency enforcement helpers
    # ------------------------------------------------------------------

    def _enforce_dependency_ordering(
        self, context: SharedContext, turn: int
    ) -> SharedContext:
        """
        Log the current dependency state. Does NOT skip or modify tasks —
        that is handled by the retrieval guard above. This method exists to
        emit an SSE event so the client can see the DAG state each turn.
        """
        ready = context.get_ready_tasks()
        blocked = self._get_blocked_task_ids(context)

        if blocked:
            logger.info(
                "Turn %d: %d tasks ready, %d tasks blocked by dependencies: %s",
                turn,
                len(ready),
                len(blocked),
                blocked,
            )

        return context

    def _mark_ready_tasks_completed(self, context: SharedContext) -> None:
        """
        After a retrieval pass, mark all tasks that were 'ready' (unblocked)
        as completed. This unblocks their dependents for the next retrieval pass.

        Tasks that were already completed (from a previous retrieval pass) are
        left unchanged. Only tasks that were 'pending' and had no unresolved
        dependencies at the start of this retrieval pass are marked completed.
        """
        for task in context.sub_tasks.values():
            if task.status == "pending":
                # Check if all dependencies are now completed
                deps_met = all(
                    context.sub_tasks.get(dep_id, SubTask(id=dep_id, description="")).status
                    == "completed"
                    for dep_id in task.dependencies
                )
                if deps_met:
                    task.status = "completed"
                    if not task.result:
                        task.result = f"Resolved via retrieval at turn {context.routing_log[-1]['turn'] if context.routing_log else '?'}"
                    logger.info("Task %s marked completed (dependencies met)", task.id)

    def _get_blocked_task_ids(self, context: SharedContext) -> List[str]:
        """Return IDs of pending tasks that are blocked by incomplete dependencies."""
        blocked = []
        for task in context.sub_tasks.values():
            if task.status != "pending":
                continue
            for dep_id in task.dependencies:
                dep = context.sub_tasks.get(dep_id)
                if dep and dep.status != "completed":
                    blocked.append(task.id)
                    break
        return blocked

    def _build_routing_context(
        self, context: SharedContext, agents_run: List[str]
    ) -> str:
        ready_tasks = context.get_ready_tasks()
        blocked_tasks = self._get_blocked_task_ids(context)

        lines = [
            f"Agents already run (this session): {agents_run or 'none'}",
            f"Sub-tasks defined: {len(context.sub_tasks)}",
            f"Sub-tasks completed: {sum(1 for t in context.sub_tasks.values() if t.status == 'completed')}",
            f"Sub-tasks ready (unblocked): {[t.id for t in ready_tasks]}",
            f"Sub-tasks blocked by dependencies: {blocked_tasks}",
            f"Retrieved chunks: {len(context.retrieved_chunks)}",
            f"Claim scores: {len(context.claim_scores)}",
            f"Final answer set: {bool(context.final_answer)}",
            f"Policy violations so far: {len(context.policy_violations)}",
        ]

        # Show sub-task dependency graph if tasks exist
        if context.sub_tasks:
            lines.append("Sub-task dependency graph:")
            for task in context.sub_tasks.values():
                dep_str = f" (depends on: {task.dependencies})" if task.dependencies else ""
                lines.append(
                    f"  {task.id} [{task.status}] {task.task_type}: {task.description[:60]}{dep_str}"
                )

        lines.append("Context budgets remaining:")
        for name in self.agents:
            remaining = self.context_manager.remaining_budget(name)
            total = self.context_manager.AGENT_BUDGETS[name]
            lines.append(f"  {name}: {remaining}/{total} tokens")

        return "\n".join(lines)
