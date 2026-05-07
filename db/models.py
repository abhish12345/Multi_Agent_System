"""
SQLAlchemy ORM models for the multi-agent system.
All eval runs, execution traces, jobs, and prompt rewrites are stored here
for full reproducibility and auditability.
"""
from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.sql import func

from .database import Base


class Job(Base):
    __tablename__ = "jobs"

    id = Column(String, primary_key=True, index=True)
    status = Column(String, default="pending")  # pending | running | completed | failed
    query = Column(Text, nullable=False)
    final_answer = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    error_message = Column(Text, nullable=True)


class ExecutionTrace(Base):
    """
    Structured log entry for every agent decision, tool call, and handoff.
    Queryable by job_id to reconstruct the exact execution sequence.
    """
    __tablename__ = "execution_traces"

    id = Column(Integer, primary_key=True, index=True)
    job_id = Column(String, ForeignKey("jobs.id"), index=True, nullable=False)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    agent_id = Column(String, nullable=False)
    event_type = Column(String, nullable=False)  # routing_decision | tool_call | agent_output | ...
    input_hash = Column(String, nullable=True)
    output_hash = Column(String, nullable=True)
    latency_ms = Column(Float, nullable=True)
    token_count = Column(Integer, nullable=True)
    policy_violations = Column(JSON, nullable=True)
    payload = Column(JSON, nullable=True)  # Full event payload for reconstruction


class EvalRun(Base):
    """
    One row per test case per eval run.
    Stores exact prompts, tool calls, outputs, and scores for reproducibility.
    Re-running on the same inputs produces a diff-able output.
    """
    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, index=True, nullable=False)  # groups all cases in one run
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    test_case_id = Column(String, nullable=False)
    test_category = Column(String, nullable=False)  # baseline | ambiguous | adversarial
    query = Column(Text, nullable=False)

    # Exact inputs/outputs for reproducibility
    exact_prompts = Column(JSON, nullable=True)   # {agent_id: prompt_text}
    exact_tool_calls = Column(JSON, nullable=True)  # list of tool call logs
    exact_outputs = Column(JSON, nullable=True)   # {agent_id: output_text}
    final_answer = Column(Text, nullable=True)

    # Multi-dimensional scores
    scores = Column(JSON, nullable=True)  # {dimension: {score: float, justification: str}}
    overall_score = Column(Float, nullable=True)

    job_id = Column(String, ForeignKey("jobs.id"), nullable=True)


class ProposedPrompt(Base):
    """
    Meta-agent proposed prompt rewrites.
    Stored but not auto-applied — requires human approval.
    """
    __tablename__ = "proposed_prompts"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, nullable=False)  # which eval run triggered this
    agent_id = Column(String, nullable=False)
    dimension = Column(String, nullable=False)  # which scoring dimension was worst
    old_prompt = Column(Text, nullable=False)
    new_prompt = Column(Text, nullable=False)
    diff = Column(Text, nullable=True)  # unified diff string
    justification = Column(Text, nullable=False)
    status = Column(String, default="pending")  # pending | approved | rejected
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    reviewer_note = Column(Text, nullable=True)


class PromptPerformanceDelta(Base):
    """
    Records the performance delta after a prompt rewrite is approved and re-evaluated.
    """
    __tablename__ = "prompt_performance_deltas"

    id = Column(Integer, primary_key=True, index=True)
    proposed_prompt_id = Column(Integer, ForeignKey("proposed_prompts.id"), nullable=False)
    original_run_id = Column(String, nullable=False)
    reeval_run_id = Column(String, nullable=False)
    dimension = Column(String, nullable=False)
    score_before = Column(Float, nullable=False)
    score_after = Column(Float, nullable=False)
    delta = Column(Float, nullable=False)
    test_case_ids = Column(JSON, nullable=True)  # which cases were re-evaluated
    created_at = Column(DateTime(timezone=True), server_default=func.now())
