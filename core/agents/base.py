"""
Base agent — all sub-agents inherit from this.
Enforces budget checking and provides shared utilities.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from core.context import SharedContext, ContextWindowManager, ToolCallLog
from tools.registry import tool_registry

logger = logging.getLogger(__name__)

MAX_TOOL_RETRIES = 2  # per spec: up to 2 retries per tool call


class BaseAgent(ABC):
    def __init__(self, name: str, context_manager: ContextWindowManager):
        self.name = name
        self.context_manager = context_manager

    @abstractmethod
    async def execute(self, context: SharedContext) -> SharedContext:
        pass

    # ------------------------------------------------------------------
    # Budget helpers
    # ------------------------------------------------------------------

    def _consume_budget(self, text: str, context: SharedContext) -> bool:
        """Consume tokens; returns False and logs violation on overflow."""
        return self.context_manager.consume(self.name, text, context)

    def _remaining_budget(self) -> int:
        return self.context_manager.remaining_budget(self.name)

    async def _maybe_compress(self, context: SharedContext) -> SharedContext:
        """
        Compress history if budget is running low (< 20% remaining).
        Uses the LLM-based compression agent (lossless for structured data,
        lossy for conversational filler).
        """
        budget = self.context_manager.AGENT_BUDGETS.get(self.name, 2000)
        remaining = self._remaining_budget()
        if remaining < budget * 0.2:
            logger.info(
                "Agent %s: budget low (%d tokens left), invoking compression agent",
                self.name,
                remaining,
            )
            context = await self.context_manager.compress_history(context)
        return context

    # ------------------------------------------------------------------
    # Tool calling with retry logic
    # ------------------------------------------------------------------

    async def _call_tool(
        self,
        tool_name: str,
        kwargs: Dict[str, Any],
        context: SharedContext,
        accept_fn=None,  # callable(output) -> (bool, reason_str)
    ) -> Optional[Any]:
        """
        Call a tool with up to MAX_TOOL_RETRIES retries.
        Each attempt is logged separately with input, output, latency, and
        whether the agent accepted or rejected the result.

        accept_fn: optional callable(output) -> (accepted: bool, reason: str | None)
                   If the agent decides the result is insufficient, it returns
                   (False, reason) and the tool is retried with modified input.

        Failure modes handled explicitly (not via prompt):
          - status == "timeout"  → rejected, retry with same input
          - status == "empty"    → rejected, retry with modified input
          - status == "error"    → rejected, retry with modified input
          - accept_fn returns False → rejected, retry with modified input

        Returns the accepted output, or the last output if all attempts fail.
        """
        last_output = None

        for attempt in range(1, MAX_TOOL_RETRIES + 2):  # attempts 1, 2, 3
            start = time.time()
            result = tool_registry.execute_tool(tool_name, kwargs)
            latency_ms = (time.time() - start) * 1000

            status = result.get("status", "error")
            output = result.get("output")

            # Determine acceptance
            accepted = status == "success"
            rejection_reason: Optional[str] = None

            if accepted and accept_fn is not None:
                accepted, rejection_reason = accept_fn(output)

            if status == "empty":
                accepted = False
                rejection_reason = "Tool returned empty results"
            elif status == "timeout":
                accepted = False
                rejection_reason = "Tool timed out"
            elif status == "error":
                accepted = False
                rejection_reason = str(output)

            log_entry = ToolCallLog(
                tool_name=tool_name,
                attempt=attempt,
                input_kwargs=kwargs,
                output=output,
                latency_ms=latency_ms,
                status=status,
                accepted=accepted,
                rejection_reason=rejection_reason,
            )
            context.tool_call_logs.append(log_entry)

            logger.info(
                "Tool %s attempt %d/%d status=%s accepted=%s latency=%.0fms",
                tool_name,
                attempt,
                MAX_TOOL_RETRIES + 1,
                status,
                accepted,
                latency_ms,
            )

            if accepted:
                return output

            last_output = output
            if attempt <= MAX_TOOL_RETRIES:
                logger.info(
                    "Agent %s retrying tool %s (reason: %s)",
                    self.name,
                    tool_name,
                    rejection_reason,
                )
                # Tag kwargs with retry number so the tool can adjust behaviour
                kwargs = {**kwargs, "_retry": attempt}

        logger.warning(
            "Agent %s: tool %s failed all %d attempts, using last output",
            self.name,
            tool_name,
            MAX_TOOL_RETRIES + 1,
        )
        return last_output
