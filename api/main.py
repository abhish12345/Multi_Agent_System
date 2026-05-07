"""
FastAPI application — exposes exactly 5 endpoints as specified:

1. POST /query                    — submit query, get streaming SSE response
2. GET  /traces/{job_id}          — full execution trace for a completed job
3. GET  /evals/latest             — latest eval run summary by category and dimension
4. POST /prompts/{prompt_id}/review — approve or reject a pending prompt rewrite
5. POST /evals/targeted           — trigger re-eval on failed cases with latest approved prompts

All endpoints are documented. Error responses include machine-readable error code,
human-readable message, and job_id where applicable.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from db.database import get_db, init_db
from db.models import EvalRun, ExecutionTrace, Job, ProposedPrompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Multi-Agent System API",
    description=(
        "Production-grade multi-agent system with dynamic orchestration, "
        "self-improving eval loop, and adversarial robustness testing."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    init_db()
    logger.info("Multi-Agent System API started")


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------

def error_response(
    status_code: int,
    error_code: str,
    message: str,
    job_id: Optional[str] = None,
) -> JSONResponse:
    body: Dict[str, Any] = {"error_code": error_code, "message": message}
    if job_id:
        body["job_id"] = job_id
    return JSONResponse(status_code=status_code, content=body)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="The query to process")


class QueryResponse(BaseModel):
    job_id: str
    status: str
    stream_url: str


class TraceEvent(BaseModel):
    id: int
    timestamp: str
    agent_id: str
    event_type: str
    latency_ms: Optional[float]
    token_count: Optional[int]
    policy_violations: Optional[List[Any]]
    payload: Optional[Dict[str, Any]]


class TraceResponse(BaseModel):
    job_id: str
    job_status: str
    query: str
    final_answer: Optional[str]
    events: List[TraceEvent]
    total_events: int


class PromptReviewRequest(BaseModel):
    action: str = Field(..., description="'approve' or 'reject'")
    reviewer_note: Optional[str] = Field(None, description="Optional note from reviewer")


class PromptReviewResponse(BaseModel):
    prompt_id: int
    status: str
    message: str
    reeval_triggered: bool = False
    performance_delta: Optional[Dict[str, Any]] = None


class TargetedEvalRequest(BaseModel):
    run_id: Optional[str] = Field(None, description="Specific run_id to re-evaluate; defaults to latest")
    case_ids: Optional[List[str]] = Field(None, description="Specific case IDs to re-evaluate")


# ---------------------------------------------------------------------------
# Endpoint 1: Submit query → streaming SSE
# ---------------------------------------------------------------------------

@app.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a query for multi-agent processing",
    description=(
        "Submits a query to the multi-agent pipeline. Processing happens asynchronously. "
        "Use the returned stream_url to receive real-time SSE events showing agent activity, "
        "tool calls, context budget, and the final answer token by token."
    ),
    tags=["Query"],
)
async def submit_query(req: QueryRequest, db: Session = Depends(get_db)):
    if not req.query.strip():
        return error_response(400, "EMPTY_QUERY", "Query cannot be empty")

    job_id = str(uuid.uuid4())

    # Create job record
    job = Job(id=job_id, query=req.query, status="pending")
    db.add(job)
    db.commit()

    # Enqueue background task
    try:
        from worker.tasks import process_agent_job
        process_agent_job.delay(job_id, req.query)
    except Exception as exc:
        logger.error("Failed to enqueue job %s: %s", job_id, exc)
        job.status = "failed"
        job.error_message = str(exc)
        db.commit()
        return error_response(503, "QUEUE_ERROR", f"Failed to enqueue job: {exc}", job_id)

    return QueryResponse(
        job_id=job_id,
        status="pending",
        stream_url=f"/query/{job_id}/stream",
    )


@app.get(
    "/query/{job_id}/stream",
    summary="Stream real-time agent events via SSE",
    description=(
        "Server-Sent Events stream for a job. Events include: "
        "orchestrator_start, routing_decision, agent_start, tool_call, "
        "agent_output, orchestrator_done, job_complete, job_error. "
        "Each event includes the current context budget remaining."
    ),
    tags=["Query"],
)
async def stream_query(request: Request, job_id: str, db: Session = Depends(get_db)):
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        return error_response(404, "JOB_NOT_FOUND", f"Job {job_id} not found", job_id)

    from api.sse import stream_agent_events
    return await stream_agent_events(request, job_id)


# ---------------------------------------------------------------------------
# Endpoint 2: Full execution trace
# ---------------------------------------------------------------------------

@app.get(
    "/traces/{job_id}",
    response_model=TraceResponse,
    summary="Retrieve full execution trace for a job",
    description=(
        "Returns the complete, ordered sequence of agent decisions, tool calls, "
        "and handoffs for a completed job. Reconstructs the exact execution from "
        "structured logs stored in the database."
    ),
    tags=["Traces"],
)
async def get_execution_trace(job_id: str, db: Session = Depends(get_db)):
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        return error_response(404, "JOB_NOT_FOUND", f"Job {job_id} not found", job_id)

    traces = (
        db.query(ExecutionTrace)
        .filter(ExecutionTrace.job_id == job_id)
        .order_by(ExecutionTrace.timestamp)
        .all()
    )

    events = [
        TraceEvent(
            id=t.id,
            timestamp=t.timestamp.isoformat() if t.timestamp else "",
            agent_id=t.agent_id,
            event_type=t.event_type,
            latency_ms=t.latency_ms,
            token_count=t.token_count,
            policy_violations=t.policy_violations,
            payload=t.payload,
        )
        for t in traces
    ]

    return TraceResponse(
        job_id=job_id,
        job_status=job.status,
        query=job.query,
        final_answer=job.final_answer,
        events=events,
        total_events=len(events),
    )


# ---------------------------------------------------------------------------
# Endpoint 3: Latest eval run summary
# ---------------------------------------------------------------------------

@app.get(
    "/evals/latest",
    summary="Get latest eval run summary",
    description=(
        "Returns the most recent evaluation run summary broken down by test category "
        "(baseline, ambiguous, adversarial) and scoring dimension "
        "(answer_correctness, citation_accuracy, contradiction_resolution, "
        "tool_selection_efficiency, context_budget_compliance, critique_agreement_rate). "
        "Each dimension includes a numeric score and written justification."
    ),
    tags=["Evaluation"],
)
async def get_latest_eval(db: Session = Depends(get_db)):
    # Find the most recent run_id
    latest = (
        db.query(EvalRun.run_id, EvalRun.timestamp)
        .order_by(EvalRun.timestamp.desc())
        .first()
    )
    if not latest:
        return error_response(404, "NO_EVAL_RUNS", "No evaluation runs found")

    run_id = latest.run_id
    rows = db.query(EvalRun).filter(EvalRun.run_id == run_id).all()

    # Build summary by category
    by_category: Dict[str, Any] = {}
    for row in rows:
        cat = row.test_category
        if cat not in by_category:
            by_category[cat] = {"cases": [], "dimension_totals": {}, "count": 0}

        by_category[cat]["count"] += 1
        by_category[cat]["cases"].append(
            {
                "test_case_id": row.test_case_id,
                "query": row.query,
                "overall_score": row.overall_score,
                "scores": row.scores,
                "final_answer": row.final_answer,
            }
        )

        if row.scores:
            for dim, score_data in row.scores.items():
                score = score_data.get("score", 0.0) if isinstance(score_data, dict) else 0.0
                by_category[cat]["dimension_totals"].setdefault(dim, []).append(score)

    # Compute averages
    category_summaries = {}
    for cat, data in by_category.items():
        dim_avgs = {
            dim: round(sum(scores) / len(scores), 3)
            for dim, scores in data["dimension_totals"].items()
        }
        overall_scores = [c["overall_score"] for c in data["cases"] if c["overall_score"]]
        category_summaries[cat] = {
            "case_count": data["count"],
            "avg_overall_score": round(sum(overall_scores) / len(overall_scores), 3) if overall_scores else 0.0,
            "dimension_averages": dim_avgs,
            "cases": data["cases"],
        }

    all_overall = [
        row.overall_score for row in rows if row.overall_score is not None
    ]
    return {
        "run_id": run_id,
        "timestamp": latest.timestamp.isoformat() if latest.timestamp else None,
        "total_cases": len(rows),
        "overall_avg_score": round(sum(all_overall) / len(all_overall), 3) if all_overall else 0.0,
        "by_category": category_summaries,
    }


# ---------------------------------------------------------------------------
# Endpoint 4: Approve or reject a prompt rewrite
# ---------------------------------------------------------------------------

@app.post(
    "/prompts/{prompt_id}/review",
    response_model=PromptReviewResponse,
    summary="Approve or reject a pending prompt rewrite",
    description=(
        "Human review endpoint for meta-agent proposed prompt rewrites. "
        "If approved, the system automatically re-runs the eval on previously failed cases "
        "using the new prompt and logs the performance delta. "
        "Every approval/rejection is stored with timestamp and reviewer note."
    ),
    tags=["Prompts"],
)
async def review_prompt(
    prompt_id: int,
    req: PromptReviewRequest,
    db: Session = Depends(get_db),
):
    if req.action not in ("approve", "reject"):
        return error_response(
            400, "INVALID_ACTION", "action must be 'approve' or 'reject'"
        )

    proposal = db.query(ProposedPrompt).filter(ProposedPrompt.id == prompt_id).first()
    if not proposal:
        return error_response(404, "PROMPT_NOT_FOUND", f"Prompt {prompt_id} not found")

    if proposal.status != "pending":
        return error_response(
            409,
            "ALREADY_REVIEWED",
            f"Prompt {prompt_id} has already been {proposal.status}",
        )

    proposal.status = req.action + "d"  # "approved" or "rejected"
    proposal.reviewed_at = datetime.now(timezone.utc)
    proposal.reviewer_note = req.reviewer_note
    db.commit()

    performance_delta = None
    reeval_triggered = False

    if req.action == "approve":
        try:
            from meta.self_improve import MetaAgent
            meta = MetaAgent()
            performance_delta = await meta.apply_approved_prompt(prompt_id)
            reeval_triggered = True
        except Exception as exc:
            logger.error("Failed to apply approved prompt %d: %s", prompt_id, exc)
            return error_response(
                500,
                "REEVAL_FAILED",
                f"Prompt approved but re-evaluation failed: {exc}",
            )

    return PromptReviewResponse(
        prompt_id=prompt_id,
        status=proposal.status,
        message=f"Prompt {prompt_id} has been {proposal.status}.",
        reeval_triggered=reeval_triggered,
        performance_delta=performance_delta,
    )


# ---------------------------------------------------------------------------
# Endpoint 5: Trigger targeted re-eval
# ---------------------------------------------------------------------------

@app.post(
    "/evals/targeted",
    summary="Trigger targeted re-eval on previously failed cases",
    description=(
        "Re-runs the evaluation pipeline on previously failed test cases using "
        "the latest approved prompts. Useful for verifying that a prompt rewrite "
        "actually improved performance. Returns a run_id for tracking."
    ),
    tags=["Evaluation"],
)
async def trigger_targeted_eval(
    req: TargetedEvalRequest,
    db: Session = Depends(get_db),
):
    from eval.harness import EvalHarness

    # Determine which cases to re-run
    case_ids = req.case_ids
    if not case_ids:
        # Find failed cases from the specified or latest run
        run_id = req.run_id
        if not run_id:
            latest = (
                db.query(EvalRun.run_id)
                .order_by(EvalRun.timestamp.desc())
                .first()
            )
            if not latest:
                return error_response(404, "NO_EVAL_RUNS", "No evaluation runs found")
            run_id = latest.run_id

        failed_rows = (
            db.query(EvalRun)
            .filter(EvalRun.run_id == run_id, EvalRun.overall_score < 0.6)
            .all()
        )
        case_ids = [r.test_case_id for r in failed_rows]

    if not case_ids:
        return {"message": "No failed cases found to re-evaluate", "case_ids": []}

    # Run eval asynchronously
    import asyncio

    harness = EvalHarness()
    try:
        summary = await harness.run_all(case_ids=case_ids)
    except Exception as exc:
        logger.error("Targeted eval failed: %s", exc)
        return error_response(500, "EVAL_FAILED", f"Evaluation failed: {exc}")

    return {
        "status": "completed",
        "run_id": summary["run_id"],
        "cases_evaluated": len(case_ids),
        "case_ids": case_ids,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Health check (bonus, not counted in the 5)
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}
