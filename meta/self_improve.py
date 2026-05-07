"""
Meta-agent — reads eval failure cases, identifies the worst-performing prompt,
and proposes a rewritten version with a structured diff and justification.

The proposed rewrite is stored but NOT automatically applied.
A human must approve it via the /prompts/{id}/approve endpoint.
If approved, the system re-runs the eval on previously failed cases and logs the delta.
"""
from __future__ import annotations

import difflib
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Current prompt registry — the prompts that can be improved
# ---------------------------------------------------------------------------

AGENT_PROMPTS: Dict[str, str] = {
    "decomposition": (
        "You are a query decomposition specialist.\n\n"
        "Given a user query, break it into a set of typed sub-tasks with explicit dependencies.\n"
        "Each sub-task must have:\n"
        "- A unique short ID (e.g. 't1', 't2')\n"
        "- A clear description of what needs to be done\n"
        "- A task_type: one of 'factual', 'analytical', 'code', 'comparison', 'synthesis'\n"
        "- A list of dependency IDs (tasks that must complete before this one starts)\n\n"
        "Rules:\n"
        "- Dependent tasks must list their prerequisites in the dependencies field\n"
        "- Tasks with no dependencies can run in parallel\n"
        "- Be specific: each task should be independently actionable\n"
        "- For simple queries, 1-2 tasks is fine; for complex ones, up to 6\n"
        "- Do NOT include a synthesis task — that is handled by a separate agent"
    ),
    "retrieval": (
        "You are a retrieval-augmented reasoning agent.\n\n"
        "You have access to retrieved text chunks. Your job is to:\n"
        "1. Perform multi-hop reasoning: use at least TWO chunks to build your answer\n"
        "2. For each part of your answer, cite which chunk_id it came from\n"
        "3. If the chunks are insufficient, note what is missing\n\n"
        "You must NOT answer from prior knowledge alone — ground every claim in a chunk."
    ),
    "critique": (
        "You are a rigorous critique agent.\n\n"
        "Your job is to review the outputs produced by other agents and evaluate each\n"
        "individual claim they make. You must:\n\n"
        "1. Extract each distinct factual or analytical claim from the text\n"
        "2. Assign a confidence score (0.0 = completely wrong, 1.0 = certainly correct)\n"
        "3. Flag specific spans of text you disagree with (not the whole output)\n"
        "4. Provide a brief reason for any flag\n\n"
        "Rules:\n"
        "- Be specific: flag the exact phrase or sentence, not the whole paragraph\n"
        "- A confidence score < 0.6 should always be flagged\n"
        "- Do NOT rewrite the content — only evaluate it\n"
        "- If you have no disagreements, say so explicitly"
    ),
    "synthesis": (
        "You are a synthesis agent responsible for producing the final answer.\n\n"
        "You receive:\n"
        "1. Outputs from other agents (decomposition, retrieval)\n"
        "2. Critique scores and flagged claims\n"
        "3. Retrieved evidence chunks with source URLs\n\n"
        "Your job:\n"
        "1. Merge all agent outputs into a coherent final answer\n"
        "2. Resolve any contradictions flagged by the critique agent — do NOT surface them to the user\n"
        "3. For each sentence in your final answer, identify which agent and which chunk it came from\n"
        "4. If a claim was flagged with low confidence, either correct it or omit it"
    ),
    "orchestrator": (
        "You are the master orchestrator of a multi-agent pipeline.\n\n"
        "Available agents:\n"
        "- decomposition: Breaks complex/ambiguous queries into typed sub-tasks.\n"
        "- retrieval: Performs multi-hop retrieval and grounds answers in evidence.\n"
        "- critique: Reviews all agent outputs, scores claims, flags disagreements.\n"
        "- synthesis: Merges all outputs, resolves contradictions, produces final answer.\n"
        "- finish: End the pipeline.\n\n"
        "Decision rules:\n"
        "1. For simple factual queries: retrieval → critique → synthesis → finish\n"
        "2. For complex queries: decomposition → retrieval → critique → synthesis → finish\n"
        "3. Always run critique before synthesis if retrieval has been done\n"
        "4. Never run synthesis before retrieval\n"
        "5. Never loop back to an agent that has already run\n"
        "6. If synthesis has already run and produced a final_answer, choose finish"
    ),
}


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class PromptRewriteProposal(BaseModel):
    agent_id: str
    dimension: str
    old_prompt: str
    new_prompt: str
    diff: str
    justification: str


class LLMRewriteResult(BaseModel):
    new_prompt: str = Field(description="The rewritten prompt")
    justification: str = Field(description="Why this rewrite should improve performance")
    expected_improvement: str = Field(
        description="Which specific failure cases this addresses and how"
    )


# ---------------------------------------------------------------------------
# Meta-agent
# ---------------------------------------------------------------------------

class MetaAgent:
    async def analyze_and_propose(self, run_id: str) -> List[PromptRewriteProposal]:
        """
        Read the latest eval run, find the worst-performing dimension,
        identify the responsible agent, and propose a prompt rewrite.
        """
        from db.database import SessionLocal
        from db.models import EvalRun, ProposedPrompt

        db = SessionLocal()
        try:
            # Load all results for this run
            rows = db.query(EvalRun).filter(EvalRun.run_id == run_id).all()
            if not rows:
                logger.warning("MetaAgent: no eval rows found for run_id=%s", run_id)
                return []

            # Find worst dimension across all cases
            worst_dim, worst_agent, failure_cases = self._find_worst_dimension(rows)
            if not worst_dim:
                logger.info("MetaAgent: no clear worst dimension found")
                return []

            logger.info(
                "MetaAgent: worst dimension=%s agent=%s failures=%d",
                worst_dim,
                worst_agent,
                len(failure_cases),
            )

            # Generate rewrite proposal
            proposal = await self._generate_rewrite(worst_agent, worst_dim, failure_cases)

            # Store in DB
            db_row = ProposedPrompt(
                run_id=run_id,
                agent_id=proposal.agent_id,
                dimension=proposal.dimension,
                old_prompt=proposal.old_prompt,
                new_prompt=proposal.new_prompt,
                diff=proposal.diff,
                justification=proposal.justification,
                status="pending",
            )
            db.add(db_row)
            db.commit()

            logger.info("MetaAgent: stored proposal id=%d", db_row.id)
            return [proposal]

        finally:
            db.close()

    def _find_worst_dimension(
        self, rows: List[Any]
    ) -> tuple[Optional[str], Optional[str], List[Dict]]:
        """Find the dimension with the lowest average score and map it to an agent."""
        dim_scores: Dict[str, List[float]] = {}
        failure_cases: Dict[str, List[Dict]] = {}

        for row in rows:
            if not row.scores:
                continue
            for dim, score_data in row.scores.items():
                score = score_data.get("score", 1.0) if isinstance(score_data, dict) else 1.0
                dim_scores.setdefault(dim, []).append(score)
                if score < 0.6:
                    failure_cases.setdefault(dim, []).append(
                        {
                            "test_case_id": row.test_case_id,
                            "category": row.test_category,
                            "query": row.query,
                            "score": score,
                            "justification": (
                                score_data.get("justification", "")
                                if isinstance(score_data, dict)
                                else ""
                            ),
                            "final_answer": row.final_answer,
                        }
                    )

        if not dim_scores:
            return None, None, []

        # Find dimension with lowest average
        avg_scores = {
            dim: sum(scores) / len(scores) for dim, scores in dim_scores.items()
        }
        worst_dim = min(avg_scores, key=avg_scores.get)

        # Map dimension to responsible agent
        dim_to_agent = {
            "answer_correctness": "synthesis",
            "citation_accuracy": "retrieval",
            "contradiction_resolution": "synthesis",
            "tool_selection_efficiency": "orchestrator",
            "context_budget_compliance": "orchestrator",
            "critique_agreement_rate": "critique",
        }
        worst_agent = dim_to_agent.get(worst_dim, "orchestrator")

        return worst_dim, worst_agent, failure_cases.get(worst_dim, [])

    async def _generate_rewrite(
        self,
        agent_id: str,
        dimension: str,
        failure_cases: List[Dict],
    ) -> PromptRewriteProposal:
        """Use the LLM to propose a prompt rewrite for the worst-performing agent."""
        from core.llm_client import call_llm_structured

        old_prompt = AGENT_PROMPTS.get(agent_id, "")
        failures_text = "\n".join(
            f"- Case {c['test_case_id']} ({c['category']}): score={c['score']:.2f}\n"
            f"  Query: {c['query']}\n"
            f"  Issue: {c['justification']}"
            for c in failure_cases[:5]  # limit to 5 examples
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a prompt engineering expert. Your job is to rewrite an agent's "
                    "system prompt to fix specific failure cases. "
                    "The rewrite must be targeted and minimal — do not change what is working. "
                    "Focus only on the failing dimension."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Agent: {agent_id}\n"
                    f"Failing dimension: {dimension}\n\n"
                    f"Current prompt:\n{old_prompt}\n\n"
                    f"Failure cases:\n{failures_text}\n\n"
                    "Propose a rewritten prompt that addresses these failures."
                ),
            },
        ]

        result, _ = await call_llm_structured(messages, LLMRewriteResult)

        # Generate unified diff
        diff = "\n".join(
            difflib.unified_diff(
                old_prompt.splitlines(),
                result.new_prompt.splitlines(),
                fromfile=f"{agent_id}_old",
                tofile=f"{agent_id}_new",
                lineterm="",
            )
        )

        return PromptRewriteProposal(
            agent_id=agent_id,
            dimension=dimension,
            old_prompt=old_prompt,
            new_prompt=result.new_prompt,
            diff=diff,
            justification=f"{result.justification}\n\nExpected improvement: {result.expected_improvement}",
        )

    async def apply_approved_prompt(self, proposed_prompt_id: int) -> Dict[str, Any]:
        """
        Apply an approved prompt rewrite and re-run eval on previously failed cases.
        Returns the performance delta.
        """
        from db.database import SessionLocal
        from db.models import EvalRun, ProposedPrompt, PromptPerformanceDelta
        from eval.harness import EvalHarness

        db = SessionLocal()
        try:
            proposal = db.query(ProposedPrompt).filter(
                ProposedPrompt.id == proposed_prompt_id
            ).first()

            if not proposal or proposal.status != "approved":
                raise ValueError(f"Proposal {proposed_prompt_id} not found or not approved")

            # Apply the new prompt to the in-memory registry
            AGENT_PROMPTS[proposal.agent_id] = proposal.new_prompt
            self._apply_prompt_to_agent(proposal.agent_id, proposal.new_prompt)

            # Find previously failed cases for this run
            failed_rows = db.query(EvalRun).filter(
                EvalRun.run_id == proposal.run_id,
                EvalRun.overall_score < 0.6,
            ).all()

            failed_case_ids = [r.test_case_id for r in failed_rows]
            if not failed_case_ids:
                return {"message": "No failed cases to re-evaluate", "delta": 0.0}

            # Re-run eval on failed cases
            reeval_run_id = f"reeval_{uuid.uuid4().hex[:8]}"
            harness = EvalHarness()
            summary = await harness.run_all(case_ids=failed_case_ids, run_id=reeval_run_id)

            # Compute delta per dimension
            old_scores = {}
            for row in failed_rows:
                if row.scores and proposal.dimension in row.scores:
                    score_data = row.scores[proposal.dimension]
                    old_scores[row.test_case_id] = (
                        score_data.get("score", 0.0)
                        if isinstance(score_data, dict)
                        else 0.0
                    )

            new_rows = db.query(EvalRun).filter(EvalRun.run_id == reeval_run_id).all()
            new_scores = {}
            for row in new_rows:
                if row.scores and proposal.dimension in row.scores:
                    score_data = row.scores[proposal.dimension]
                    new_scores[row.test_case_id] = (
                        score_data.get("score", 0.0)
                        if isinstance(score_data, dict)
                        else 0.0
                    )

            avg_before = sum(old_scores.values()) / len(old_scores) if old_scores else 0.0
            avg_after = sum(new_scores.values()) / len(new_scores) if new_scores else 0.0
            delta = avg_after - avg_before

            # Store delta
            perf_delta = PromptPerformanceDelta(
                proposed_prompt_id=proposed_prompt_id,
                original_run_id=proposal.run_id,
                reeval_run_id=reeval_run_id,
                dimension=proposal.dimension,
                score_before=round(avg_before, 3),
                score_after=round(avg_after, 3),
                delta=round(delta, 3),
                test_case_ids=failed_case_ids,
            )
            db.add(perf_delta)
            db.commit()

            logger.info(
                "Prompt rewrite applied: agent=%s dim=%s delta=%.3f",
                proposal.agent_id,
                proposal.dimension,
                delta,
            )

            return {
                "proposed_prompt_id": proposed_prompt_id,
                "agent_id": proposal.agent_id,
                "dimension": proposal.dimension,
                "reeval_run_id": reeval_run_id,
                "cases_reevaluated": len(failed_case_ids),
                "score_before": round(avg_before, 3),
                "score_after": round(avg_after, 3),
                "delta": round(delta, 3),
                "summary": summary,
            }

        finally:
            db.close()

    def _apply_prompt_to_agent(self, agent_id: str, new_prompt: str):
        """Patch the agent's SYSTEM_PROMPT at runtime."""
        import importlib

        module_map = {
            "decomposition": "core.agents.decomposition",
            "retrieval": "core.agents.retrieval",
            "critique": "core.agents.critique",
            "synthesis": "core.agents.synthesis",
            "orchestrator": "core.orchestrator",
        }
        module_name = module_map.get(agent_id)
        if module_name:
            try:
                mod = importlib.import_module(module_name)
                if hasattr(mod, "SYSTEM_PROMPT"):
                    mod.SYSTEM_PROMPT = new_prompt
                    logger.info("Applied new prompt to %s.SYSTEM_PROMPT", module_name)
            except Exception as exc:
                logger.warning("Could not patch prompt for %s: %s", agent_id, exc)
