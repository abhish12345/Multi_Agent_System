"""
Standalone script to run the full evaluation harness.
Usage: python scripts/run_eval.py [--cases b1,b2,adv1]

Run from the multi_agent_system directory:
    python scripts/run_eval.py
    python scripts/run_eval.py --cases b1,adv1,adv2
"""
import asyncio
import json
import sys
import os
import argparse

# Add parent dir to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from db.database import init_db
from eval.harness import EvalHarness


async def main():
    parser = argparse.ArgumentParser(description="Run the multi-agent eval harness")
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help="Comma-separated list of case IDs to run (default: all 15)",
    )
    args = parser.parse_args()

    case_ids = None
    if args.cases:
        case_ids = [c.strip() for c in args.cases.split(",")]

    print("Initializing database...")
    init_db()

    print(f"Running eval harness ({len(case_ids) if case_ids else 15} cases)...")
    harness = EvalHarness()
    summary = await harness.run_all(case_ids=case_ids)

    print("\n" + "=" * 60)
    print(f"Eval Run: {summary['run_id']}")
    print(f"Overall avg score: {summary['overall_avg_score']:.3f}")
    print("=" * 60)

    for category, data in summary["by_category"].items():
        print(f"\n[{category.upper()}] avg={data['avg_overall']:.3f} ({data['case_count']} cases)")
        for dim, avg in data["dimension_averages"].items():
            print(f"  {dim}: {avg:.3f}")

    print("\nFull summary:")
    print(json.dumps(summary, indent=2))

    # Trigger meta-agent analysis
    print("\nRunning meta-agent analysis...")
    from meta.self_improve import MetaAgent
    meta = MetaAgent()
    proposals = await meta.analyze_and_propose(summary["run_id"])
    if proposals:
        print(f"Meta-agent proposed {len(proposals)} prompt rewrite(s):")
        for p in proposals:
            print(f"  Agent: {p.agent_id}, Dimension: {p.dimension}")
            print(f"  Justification: {p.justification[:200]}...")
    else:
        print("No prompt rewrites proposed (all dimensions performing well).")


if __name__ == "__main__":
    asyncio.run(main())
