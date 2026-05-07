"""
Decomposition Agent — breaks ambiguous queries into typed sub-tasks with
an explicit dependency graph. Dependent sub-tasks must not execute until
their dependencies resolve.
"""
from __future__ import annotations

import logging
from typing import List

from pydantic import BaseModel, Field

from core.agents.base import BaseAgent
from core.context import SharedContext, SubTask
from core.llm_client import call_llm_structured

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a query decomposition specialist.

Given a user query, break it into a set of typed sub-tasks with explicit dependencies.
Each sub-task must have:
- A unique short ID (e.g. "t1", "t2")
- A clear description of what needs to be done
- A task_type: one of "factual", "analytical", "code", "comparison", "synthesis"
- A list of dependency IDs (tasks that must complete before this one starts)

Rules:
- Dependent tasks must list their prerequisites in the dependencies field
- Tasks with no dependencies can run in parallel
- Be specific: each task should be independently actionable
- For simple queries, 1-2 tasks is fine; for complex ones, up to 6
- Do NOT include a synthesis task — that is handled by a separate agent
"""


class SubTaskSchema(BaseModel):
    id: str = Field(description="Short unique ID like t1, t2")
    description: str = Field(description="What this sub-task needs to accomplish")
    task_type: str = Field(description="One of: factual, analytical, code, comparison, synthesis")
    dependencies: List[str] = Field(
        default_factory=list,
        description="IDs of tasks that must complete before this one",
    )


class DecompositionResult(BaseModel):
    tasks: List[SubTaskSchema] = Field(description="Ordered list of sub-tasks")
    reasoning: str = Field(description="Why you decomposed the query this way")


class DecompositionAgent(BaseAgent):
    async def execute(self, context: SharedContext) -> SharedContext:
        logger.info("DecompositionAgent executing for job %s", context.job_id)

        context.add_sse_event(
            "agent_start",
            {
                "agent": self.name,
                "job_id": context.job_id,
                "budget_remaining": self._remaining_budget(),
            },
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Query to decompose:\n\n{context.original_query}",
            },
        ]

        result, meta = await call_llm_structured(messages, DecompositionResult)

        # Consume budget
        output_text = result.model_dump_json()
        self._consume_budget(output_text, context)

        # Populate sub-tasks in context
        for task in result.tasks:
            context.sub_tasks[task.id] = SubTask(
                id=task.id,
                description=task.description,
                task_type=task.task_type,
                dependencies=task.dependencies,
                status="pending",
            )

        logger.info(
            "Decomposed into %d sub-tasks: %s",
            len(result.tasks),
            [t.id for t in result.tasks],
        )

        context.add_sse_event(
            "agent_output",
            {
                "agent": self.name,
                "sub_tasks": [t.model_dump() for t in result.tasks],
                "reasoning": result.reasoning,
                "latency_ms": meta["latency_ms"],
                "budget_remaining": self._remaining_budget(),
            },
        )

        return context
