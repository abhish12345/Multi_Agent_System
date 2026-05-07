"""
Code execution sandbox — runs Python snippets and returns stdout, stderr, exit code.

Failure contract:
- Empty/None code → raises ValueError (malformed input)
- Execution timeout (>5s) → raises TimeoutError
- Runtime error → returns exit_code != 0 with stderr populated
- Dangerous code patterns → raises ValueError before execution
"""
from __future__ import annotations

import logging
import re
import subprocess
import sys
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Patterns that are never allowed in the sandbox
BLOCKED_PATTERNS = [
    r"\bos\.system\b",
    r"\bsubprocess\b",
    r"\bopen\s*\(",
    r"\b__import__\b",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\bimport\s+os\b",
    r"\bimport\s+sys\b",
    r"\bimport\s+subprocess\b",
    r"\bshutil\b",
    r"\bpathlib\b",
    r"\bsocket\b",
    r"\brequests\b",
    r"\bhttpx\b",
]

TIMEOUT_SECONDS = 5


def execute_python(code: str, _retry: int = 0) -> Dict[str, Any]:
    """
    Execute a Python snippet in a subprocess sandbox.
    Returns {"stdout": str, "stderr": str, "exit_code": int}.
    """
    if not code or not code.strip():
        raise ValueError("Malformed input: code cannot be empty")

    # Security check
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, code):
            raise ValueError(
                f"Malformed input: code contains blocked pattern '{pattern}'. "
                "Only pure computation is allowed in the sandbox."
            )

    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        output = {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
        }
        logger.debug(
            "Sandbox execution: exit_code=%d stdout_len=%d",
            result.returncode,
            len(result.stdout),
        )
        return output
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"Code execution exceeded {TIMEOUT_SECONDS}s timeout")
    except Exception as exc:
        logger.error("Sandbox unexpected error: %s", exc)
        return {"stdout": "", "stderr": str(exc), "exit_code": -1}
