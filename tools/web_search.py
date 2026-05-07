"""
Web search tool — returns structured results with source URLs and relevance scores.

Failure contract:
- Empty query → raises ValueError (malformed input)
- No results found → returns {"results": [], "status": "empty"}
- Timeout → raises TimeoutError (caught by registry)
- Network error → returns {"results": [], "status": "error", "message": str(e)}
"""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List

import httpx

logger = logging.getLogger(__name__)

BRAVE_API_KEY = os.getenv("BRAVE_SEARCH_API_KEY", "")
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")


def web_search(query: str, _retry: int = 0) -> Dict[str, Any]:
    """
    Search the web and return structured results.
    Falls back to a deterministic stub if no API key is configured.
    """
    if not query or not query.strip():
        raise ValueError("Malformed input: query cannot be empty")

    # Try real search APIs if keys are available
    if BRAVE_API_KEY:
        return _brave_search(query)
    if SERPER_API_KEY:
        return _serper_search(query)

    # Deterministic stub — returns plausible-looking results for testing
    return _stub_search(query, _retry)


def _brave_search(query: str) -> Dict[str, Any]:
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": 5},
                headers={"Accept": "application/json", "X-Subscription-Token": BRAVE_API_KEY},
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for item in data.get("web", {}).get("results", []):
                results.append(
                    {
                        "url": item.get("url", ""),
                        "snippet": item.get("description", ""),
                        "title": item.get("title", ""),
                        "relevance": 0.85,
                    }
                )
            if not results:
                return {"results": [], "status": "empty"}
            return {"results": results, "status": "success"}
    except httpx.TimeoutException:
        raise TimeoutError("Brave search timed out")
    except Exception as exc:
        logger.warning("Brave search error: %s", exc)
        return {"results": [], "status": "error", "message": str(exc)}


def _serper_search(query: str) -> Dict[str, Any]:
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                "https://google.serper.dev/search",
                json={"q": query, "num": 5},
                headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            )
            resp.raise_for_status()
            data = resp.json()
            results = []
            for item in data.get("organic", []):
                results.append(
                    {
                        "url": item.get("link", ""),
                        "snippet": item.get("snippet", ""),
                        "title": item.get("title", ""),
                        "relevance": 0.80,
                    }
                )
            if not results:
                return {"results": [], "status": "empty"}
            return {"results": results, "status": "success"}
    except httpx.TimeoutException:
        raise TimeoutError("Serper search timed out")
    except Exception as exc:
        logger.warning("Serper search error: %s", exc)
        return {"results": [], "status": "error", "message": str(exc)}


def _stub_search(query: str, retry: int = 0) -> Dict[str, Any]:
    """
    Deterministic stub that generates plausible results based on query hash.
    Used when no real search API key is configured.
    """
    seed = int(hashlib.md5(query.encode()).hexdigest()[:8], 16)
    topics = [
        "overview", "history", "applications", "recent developments", "key concepts"
    ]
    results: List[Dict[str, Any]] = []
    for i in range(3):
        topic = topics[(seed + i) % len(topics)]
        results.append(
            {
                "url": f"https://example.com/{topic.replace(' ', '-')}-{seed + i}",
                "snippet": (
                    f"Comprehensive information about {query} covering {topic}. "
                    f"This source provides detailed analysis and background on the subject, "
                    f"including key facts, context, and relevant data points. "
                    f"Retry={retry}."
                ),
                "title": f"{query.title()} — {topic.title()}",
                "relevance": round(0.95 - i * 0.1, 2),
            }
        )
    return {"results": results, "status": "success"}
