"""Compare hallucination rate with and without Tether on the mini benchmark.

Run:
    python examples/compare_with_without.py

Requires GROQ_API_KEY in .env (copy from .env.example).
Writes the report to evals/reports/latest_report.md and .json.
"""

import json
import logging
import sys
import time
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    from evals.datasets import load_mini_set
    from evals.harness import EvalHarness
    from tether.llm import LLMClient

    llm = LLMClient(model="groq/llama-3.3-70b-versatile")
    harness = EvalHarness()
    # Inject the shared LLM client so all components share rate-limit budget
    harness._pipeline = type("_FakePipeline", (), {"_llm": llm})()

    print("Loading mini benchmark (20 examples)...")
    dataset = load_mini_set()

    print(f"Running eval on {len(dataset)} examples. This may take a few minutes...\n")
    start = time.monotonic()
    report = harness.run(dataset)
    elapsed = time.monotonic() - start

    # Print summary
    print("\n" + "=" * 70)
    print("EVAL COMPLETE")
    print("=" * 70)
    print(f"Total time: {elapsed:.1f}s ({elapsed/len(dataset):.1f}s/question)")
    print()
    print(f"Baseline hallucination rate:  {report.baseline_hallucination_rate:.1%}")
    print(f"Tether  hallucination rate:   {report.tether_hallucination_rate:.1%}")
    delta = report.baseline_hallucination_rate - report.tether_hallucination_rate
    if delta > 0:
        print(f"Reduction:                    {delta:.1%} absolute")
    elif delta < 0:
        print(f"Change:                       +{-delta:.1%} (Tether more conservative)")
    else:
        print("Change:                       No difference")
    print()
    print(f"Abstention rate:              {report.abstention_rate:.1%}")
    print(f"Citation accuracy:            {report.citation_accuracy:.1%}")
    print(f"Answer relevance (semantic):  {report.answer_relevance:.3f}")
    print()

    # Save reports
    reports_dir = Path(__file__).parent.parent / "evals" / "reports"
    reports_dir.mkdir(exist_ok=True)

    md_path = reports_dir / "latest_report.md"
    json_path = reports_dir / "latest_report.json"

    md_path.write_text(report.to_markdown(), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    print(f"Markdown report: {md_path}")
    print(f"JSON report:     {json_path}")
    print()
    print(report.to_markdown())


if __name__ == "__main__":
    main()
