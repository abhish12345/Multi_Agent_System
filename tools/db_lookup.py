"""
Structured data lookup tool — queries a local database via natural language
converted to SQL by the agent.

Failure contract:
- Empty query → raises ValueError (malformed input)
- Dangerous SQL (DROP/DELETE/UPDATE/INSERT) → raises ValueError
- No rows returned → returns {"columns": [...], "rows": [], "status": "empty"}
- DB connection error → returns {"columns": [], "rows": [], "status": "error", "message": str(e)}
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Patterns that indicate write/destructive operations
WRITE_PATTERNS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|MERGE)\b",
    re.IGNORECASE,
)


def db_lookup(sql_query: str, _retry: int = 0) -> Dict[str, Any]:
    """
    Execute a SELECT query against the application database.
    Returns {"columns": list, "rows": list_of_lists, "status": str}.
    """
    if not sql_query or not sql_query.strip():
        raise ValueError("Malformed input: sql_query cannot be empty")

    if WRITE_PATTERNS.search(sql_query):
        raise ValueError(
            "Malformed input: only SELECT queries are permitted. "
            f"Detected write operation in: {sql_query[:100]}"
        )

    try:
        from db.database import SessionLocal
        from sqlalchemy import text

        db = SessionLocal()
        try:
            result = db.execute(text(sql_query))
            columns = list(result.keys())
            rows = [list(row) for row in result.fetchall()]

            if not rows:
                return {"columns": columns, "rows": [], "status": "empty"}

            logger.debug("DB lookup: %d rows returned for query", len(rows))
            return {"columns": columns, "rows": rows, "status": "success"}
        finally:
            db.close()

    except ValueError:
        raise
    except Exception as exc:
        logger.error("DB lookup error: %s", exc)
        return {
            "columns": [],
            "rows": [],
            "status": "error",
            "message": str(exc),
        }
