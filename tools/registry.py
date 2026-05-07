"""
Tool registry — central registry for all tools.
Handles execution, failure contracts, and latency logging.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Callable] = {}

    def register(self, name: str, func: Callable):
        self._tools[name] = func
        logger.debug("Registered tool: %s", name)

    def execute_tool(self, name: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a registered tool with the given kwargs.
        Returns a dict with keys: status, output, latency_ms.

        Status values:
        - "success": tool ran and returned a result
        - "error": tool raised an exception (non-timeout)
        - "timeout": tool raised TimeoutError
        - "empty": tool returned but result is empty (no data)
        - "not_found": tool name not registered
        """
        if name not in self._tools:
            logger.error("Tool not found: %s", name)
            return {
                "status": "not_found",
                "output": f"Tool '{name}' is not registered.",
                "latency_ms": 0.0,
            }

        # Strip internal retry marker before passing to tool
        clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        retry_num = kwargs.get("_retry", 0)
        if retry_num:
            clean_kwargs["_retry"] = retry_num

        start = time.time()
        try:
            output = self._tools[name](**clean_kwargs)
            latency_ms = (time.time() - start) * 1000

            # Detect empty results
            if output is None:
                return {"status": "empty", "output": None, "latency_ms": latency_ms}
            if isinstance(output, dict) and output.get("status") == "empty":
                return {"status": "empty", "output": output, "latency_ms": latency_ms}
            if isinstance(output, (list, str)) and len(output) == 0:
                return {"status": "empty", "output": output, "latency_ms": latency_ms}

            return {"status": "success", "output": output, "latency_ms": latency_ms}

        except TimeoutError as exc:
            latency_ms = (time.time() - start) * 1000
            logger.warning("Tool %s timed out: %s", name, exc)
            return {
                "status": "timeout",
                "output": f"Tool '{name}' timed out: {exc}",
                "latency_ms": latency_ms,
            }
        except ValueError as exc:
            latency_ms = (time.time() - start) * 1000
            logger.warning("Tool %s malformed input: %s", name, exc)
            return {
                "status": "error",
                "output": f"Malformed input: {exc}",
                "latency_ms": latency_ms,
            }
        except Exception as exc:
            latency_ms = (time.time() - start) * 1000
            logger.error("Tool %s unexpected error: %s", name, exc)
            return {
                "status": "error",
                "output": str(exc),
                "latency_ms": latency_ms,
            }

    def list_tools(self) -> list:
        return list(self._tools.keys())


# Singleton registry
tool_registry = ToolRegistry()


def _register_all():
    """Register all tools at import time."""
    from tools.web_search import web_search
    from tools.code_sandbox import execute_python
    from tools.db_lookup import db_lookup
    from tools.self_reflection import self_reflect

    tool_registry.register("web_search", web_search)
    tool_registry.register("execute_python", execute_python)
    tool_registry.register("db_lookup", db_lookup)
    tool_registry.register("self_reflect", self_reflect)


_register_all()
