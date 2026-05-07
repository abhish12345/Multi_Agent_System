"""
Celery worker tasks — processes agent jobs asynchronously.

Flow:
  1. Receives job_id + query from the API via Celery/Redis queue
  2. Runs the full multi-agent pipeline (orchestrator → agents → tools)
  3. Publishes SSE events to Redis pub/sub in real time as they occur
     (synthesis tokens are published directly by SynthesisAgent during streaming)
  4. Persists execution traces and final result to PostgreSQL
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone

from celery import Celery

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("CELERY_BROKER_URL", os.getenv("REDIS_URL", "redis://localhost:6379/0"))

celery_app = Celery(
    "tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
)


def _get_redis():
    import redis as redis_lib
    return redis_lib.from_url(REDIS_URL, decode_responses=True)


def _publish_event(job_id: str, event_type: str, data: dict) -> None:
    """
    Publish a structured SSE event to Redis pub/sub for this job.
    Also appends to a replay list so late-connecting SSE clients can catch up.
    """
    try:
        r = _get_redis()
        payload = json.dumps({"event": event_type, "data": data})
        r.publish(f"job:{job_id}:events", payload)
        r.rpush(f"job:{job_id}:event_log", payload)
        r.expire(f"job:{job_id}:event_log", 3600)  # 1-hour TTL
        r.close()
    except Exception as exc:
        logger.warning("Failed to publish SSE event: %s", exc)


def _save_trace_events(job_id: str, context, db) -> None:
    """
    Persist all SSE events accumulated in context.sse_events as ExecutionTrace rows.
    Synthesis token events are skipped (too granular for DB storage — they are
    already in the Redis replay log for the SSE stream).
    """
    from db.models import ExecutionTrace

    for event in context.sse_events:
        event_type = event.get("event", "unknown")

        # Skip individual token events — they are stored in Redis, not Postgres
        if event_type == "synthesis_token":
            continue

        data = event.get("data", {})
        trace = ExecutionTrace(
            job_id=job_id,
            agent_id=data.get("agent", "orchestrator"),
            event_type=event_type,
            input_hash=data.get("input_hash"),
            output_hash=data.get("output_hash"),
            latency_ms=data.get("latency_ms"),
            token_count=data.get("token_count"),
            policy_violations=(
                [v.model_dump() for v in context.policy_violations]
                if context.policy_violations
                else None
            ),
            payload=data,
        )
        db.add(trace)


@celery_app.task(bind=True, max_retries=1)
def process_agent_job(self, job_id: str, query: str):
    """
    Main Celery task: runs the full multi-agent pipeline for a query.

    Note on synthesis token streaming:
      SynthesisAgent publishes tokens directly to Redis during its LLM stream,
      so the SSE client receives them in real time without waiting for the task
      to complete. This task then publishes the remaining non-token events and
      the final job_complete event.
    """
    from db.database import SessionLocal
    from db.models import Job
    from core.context import SharedContext
    from core.orchestrator import Orchestrator

    db = SessionLocal()
    try:
        # Mark job as running
        job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            job = Job(id=job_id, query=query, status="running")
            db.add(job)
        else:
            job.status = "running"
        db.commit()

        _publish_event(job_id, "job_status", {"status": "running", "job_id": job_id})

        # Build shared context and run orchestrator
        context = SharedContext(job_id=job_id, original_query=query)
        orchestrator = Orchestrator()

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            context = loop.run_until_complete(orchestrator.run(context))
        finally:
            loop.close()

        # Publish all non-token SSE events that were accumulated in context
        # (synthesis tokens were already published in real time by SynthesisAgent)
        for event in context.sse_events:
            if event.get("event") != "synthesis_token":
                _publish_event(job_id, event["event"], event["data"])

        # Persist execution traces to DB
        _save_trace_events(job_id, context, db)

        # Update job record
        job.status = "completed"
        job.final_answer = context.final_answer
        job.completed_at = datetime.now(timezone.utc)
        db.commit()

        _publish_event(
            job_id,
            "job_complete",
            {
                "job_id": job_id,
                "final_answer": context.final_answer,
                "policy_violations": len(context.policy_violations),
                "sub_tasks_completed": sum(
                    1 for t in context.sub_tasks.values() if t.status == "completed"
                ),
                "sub_tasks_total": len(context.sub_tasks),
            },
        )

        logger.info("Job %s completed successfully", job_id)
        return {"job_id": job_id, "status": "completed"}

    except Exception as exc:
        logger.exception("Job %s failed: %s", job_id, exc)
        try:
            job = db.query(Job).filter(Job.id == job_id).first()
            if job:
                job.status = "failed"
                job.error_message = str(exc)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
        except Exception:
            pass

        _publish_event(
            job_id,
            "job_error",
            {"job_id": job_id, "error": str(exc)},
        )
        raise

    finally:
        db.close()
