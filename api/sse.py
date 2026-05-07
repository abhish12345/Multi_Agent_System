"""
Server-Sent Events streaming — subscribes to Redis pub/sub for a job
and streams all events to the client in real time.

Event types the client receives:
  orchestrator_start    — pipeline started, includes agent budgets
  routing_decision      — which agent was chosen and why, ready/blocked tasks
  dependency_block      — a retrieval was skipped due to unresolved dependencies
  agent_start           — an agent began executing, includes budget_remaining
  tool_call             — a tool call is pending or complete
  synthesis_stream_start — synthesis is about to start streaming tokens
  synthesis_token       — one token of the final answer (index, token)
  synthesis_stream_end  — synthesis finished streaming, includes total token count
  agent_output          — an agent finished, includes its output summary
  compression           — context was compressed by the compression agent
  orchestrator_done     — pipeline finished
  job_complete          — job succeeded, includes final_answer
  job_error             — job failed, includes error message
  stream_end            — SSE stream closing (job already done when client connected)
  timeout               — client waited too long
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import AsyncIterator

from fastapi import Request
from sse_starlette.sse import EventSourceResponse

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SSE_TIMEOUT_SECONDS = 300  # 5 minutes — synthesis streaming can take time

# Events that signal the pipeline is done
TERMINAL_EVENTS = {"job_complete", "job_error"}


async def stream_agent_events(request: Request, job_id: str) -> EventSourceResponse:
    """
    Stream all events for a job via SSE.
    Replays past events first (for late subscribers), then subscribes live.
    """
    return EventSourceResponse(
        _event_generator(request, job_id),
        media_type="text/event-stream",
    )


async def _event_generator(
    request: Request, job_id: str
) -> AsyncIterator[dict]:
    """
    Yields SSE dicts: {"event": str, "data": str (JSON)}.

    Phase 1 — Replay: read all events already in the Redis list.
              This handles clients that connect after the job has started
              or even after it has completed.

    Phase 2 — Live: subscribe to the Redis pub/sub channel and forward
              events as they arrive. synthesis_token events arrive here
              in real time as the synthesis LLM streams tokens.
    """
    import redis.asyncio as aioredis

    r = aioredis.from_url(REDIS_URL, decode_responses=True)
    log_key = f"job:{job_id}:event_log"
    channel = f"job:{job_id}:events"

    try:
        # ── Phase 1: replay past events ──────────────────────────────────
        past_events = await r.lrange(log_key, 0, -1)
        seen_terminal = False

        for raw in past_events:
            if await request.is_disconnected():
                return
            try:
                parsed = json.loads(raw)
                event_type = parsed.get("event", "message")
                yield {
                    "event": event_type,
                    "data": json.dumps(parsed.get("data", {})),
                }
                if event_type in TERMINAL_EVENTS:
                    seen_terminal = True
            except Exception:
                pass

        # If the job was already done when the client connected, close stream
        if seen_terminal:
            yield {
                "event": "stream_end",
                "data": json.dumps({"job_id": job_id, "replayed": True}),
            }
            return

        # Double-check DB in case terminal event wasn't in Redis yet
        from db.database import SessionLocal
        from db.models import Job

        db = SessionLocal()
        try:
            job = db.query(Job).filter(Job.id == job_id).first()
            if job and job.status in ("completed", "failed"):
                yield {
                    "event": "stream_end",
                    "data": json.dumps({"job_id": job_id, "status": job.status}),
                }
                return
        finally:
            db.close()

        # ── Phase 2: live subscription ───────────────────────────────────
        pubsub = r.pubsub()
        await pubsub.subscribe(channel)

        deadline = asyncio.get_event_loop().time() + SSE_TIMEOUT_SECONDS

        async for message in pubsub.listen():
            if await request.is_disconnected():
                logger.info("SSE client disconnected for job %s", job_id)
                break

            if asyncio.get_event_loop().time() > deadline:
                yield {
                    "event": "timeout",
                    "data": json.dumps({
                        "job_id": job_id,
                        "message": f"Stream timeout after {SSE_TIMEOUT_SECONDS}s",
                    }),
                }
                break

            if message["type"] != "message":
                continue

            try:
                parsed = json.loads(message["data"])
                event_type = parsed.get("event", "message")

                yield {
                    "event": event_type,
                    "data": json.dumps(parsed.get("data", {})),
                }

                if event_type in TERMINAL_EVENTS:
                    break

            except Exception as exc:
                logger.warning("SSE parse error for job %s: %s", job_id, exc)

        await pubsub.unsubscribe(channel)

    except Exception as exc:
        logger.error("SSE generator error for job %s: %s", job_id, exc)
        yield {
            "event": "error",
            "data": json.dumps({"job_id": job_id, "error": str(exc)}),
        }
    finally:
        await r.aclose()
