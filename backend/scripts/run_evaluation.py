"""CLI script to run LangSmith evaluation.

Usage:
    cd backend
    python scripts/run_evaluation.py --mode routing
    python scripts/run_evaluation.py --mode e2e
    python scripts/run_evaluation.py --mode all --output report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, "d:\\project2\\backend")

from app.evaluation.runner import EvaluationRunner, run_full_evaluation
from app.evaluation.datasets import DatasetManager


async def setup_dataset():
    """Import test cases to LangSmith."""
    print("Setting up LangSmith dataset...")
    manager = DatasetManager()
    dataset_id = await manager.import_intent_knowledge_base("financial-routing-v1")
    if dataset_id:
        print(f"✓ Dataset created: {dataset_id}")
    else:
        print("✗ Failed to create dataset")
    return dataset_id


async def run_routing_eval(output_file: str | None = None):
    """Run routing-only evaluation."""
    runner = EvaluationRunner()
    results = await runner.run_routing_evaluation()

    print("\n" + "=" * 60)
    print("ROUTING EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total cases: {results['total']}")
    print(f"Correct: {results['correct']}")
    print(f"Accuracy: {results['accuracy']:.2%}")

    # Show errors
    errors = [r for r in results['results'] if not r.get('match')]
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors[:10]:  # Show first 10
            print(f"  - {e['question'][:50]}...")
            print(f"    Expected: {e['expected']}, Got: {e['predicted']}")

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


async def run_e2e_eval(output_file: str | None = None):
    """Run end-to-end evaluation."""
    runner = EvaluationRunner()
    results = await runner.run_e2e_evaluation(skip_storage=True)
    report = runner.generate_report(results)

    print("\n" + "=" * 60)
    print("END-TO-END EVALUATION RESULTS")
    print("=" * 60)

    for key, value in report['summary'].items():
        print(f"{key}: {value}")

    print("\nMetrics:")
    for name, stats in report['metrics'].items():
        print(f"  {name}: {stats['avg_score']:.2f}")

    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nReport saved to: {output_file}")

    return report


async def main():
    parser = argparse.ArgumentParser(description="Run LangSmith evaluation")
    parser.add_argument(
        "--mode",
        choices=["routing", "e2e", "all", "setup"],
        default="all",
        help="Evaluation mode"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file for results (JSON)"
    )
    parser.add_argument(
        "--with-db",
        action="store_true",
        help="Initialize database (default: run without database)"
    )

    args = parser.parse_args()

    if args.mode == "setup":
        await setup_dataset()
    elif args.mode == "routing":
        await run_routing_eval(args.output)
    elif args.mode == "e2e":
        await run_e2e_eval(args.output)
    elif args.mode == "all":
        await run_full_evaluation(init_db=args.with_db)


if __name__ == "__main__":
    asyncio.run(main())
