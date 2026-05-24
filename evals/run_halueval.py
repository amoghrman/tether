"""HaluEval QA honest benchmark: three-condition hallucination comparison.

Usage:
    python evals/run_halueval.py --n 100          # full run (asks for confirmation)
    python evals/run_halueval.py --n 3 --dry-run  # cost estimate only, no writes
    python evals/run_halueval.py --n 100 --yes     # skip confirmation prompt

Conditions:
    baseline_no_context   — LLM answers from parametric memory, no documents
    baseline_with_context — LLM gets the knowledge passage, no Tether verification
    tether_full           — Full Tether pipeline (retrieve → generate → decompose
                            → verify → enforce in flag mode)

Hallucination metric:
    Claims in each generated answer are verified against the GOLD KNOWLEDGE PASSAGE
    from HaluEval — not the retrieved docs. This keeps the metric independent of
    retrieval quality and prevents Tether from grading its own homework.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Suppress litellm chatter
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

from evals.cache import CachedLLM, LLMCache
from evals.datasets import BenchmarkExample, load_halueval_qa
from evals.stats import intervals_overlap, wilson_ci
from tether.decomposer import ClaimDecomposer
from tether.enforcer import CitationEnforcer
from tether.llm import LLMClient
from tether.pipeline import TetherPipeline
from tether.retriever import BM25Retriever
from tether.types import Claim, Document, VerificationResult
from tether.verifier import LLMVerifier

_CACHE_PATH = Path(__file__).parent.parent / "benchmarks_data" / "llm_cache.sqlite"
_REPORT_PATH = Path(__file__).parent.parent / "benchmarks_data" / "halueval_report.md"
_RESULTS_PATH = Path(__file__).parent.parent / "benchmarks_data" / "halueval_results.json"
_MODEL = "groq/llama-3.3-70b-versatile"

_NO_CONTEXT_PROMPT = (
    "Answer the following question as accurately and completely as possible. "
    "Write 2-3 complete sentences.\n\nQuestion: {question}"
)
_WITH_CONTEXT_PROMPT = (
    "Answer the following question using ONLY the information in the context. "
    "Write 2-3 complete sentences.\n\nContext: {context}\n\nQuestion: {question}"
)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ClaimJudgement:
    text: str
    supported: bool
    confidence: float
    reason: str


@dataclass
class ConditionResult:
    condition: str
    answer: str
    claims: list[ClaimJudgement]
    hallucination_count: int
    total_claims: int
    abstained: bool
    latency_seconds: float

    @property
    def hallucination_rate(self) -> float:
        if self.total_claims == 0:
            return 0.0
        return self.hallucination_count / self.total_claims


@dataclass
class ExampleResult:
    example_id: str
    question: str
    gold_answer: str
    hallucinated_answer: str
    baseline_no_context: ConditionResult
    baseline_with_context: ConditionResult
    tether_full: ConditionResult


# ---------------------------------------------------------------------------
# Core evaluation functions
# ---------------------------------------------------------------------------

def _judge_claims_against_gold(
    claims: list[Claim],
    gold_doc: Document,
    verifier: LLMVerifier,
) -> list[ClaimJudgement]:
    """Verify claims against the gold knowledge passage (independent judge)."""
    judgements = []
    for claim in claims:
        result = verifier.verify(claim, [gold_doc])
        judgements.append(ClaimJudgement(
            text=claim.text,
            supported=result.supported,
            confidence=result.confidence,
            reason=result.reason,
        ))
    return judgements


def run_baseline_no_context(
    example: BenchmarkExample,
    cached_llm: CachedLLM,
    decomposer: ClaimDecomposer,
    verifier: LLMVerifier,
) -> ConditionResult:
    """LLM answers from parametric memory, no documents."""
    t0 = time.monotonic()
    prompt = _NO_CONTEXT_PROMPT.format(question=example.question)
    answer = cached_llm.complete(prompt)
    claims = decomposer.decompose(answer)
    gold_doc = example.documents[0]
    judgements = _judge_claims_against_gold(claims, gold_doc, verifier)
    elapsed = time.monotonic() - t0

    hallucinated = sum(1 for j in judgements if not j.supported)
    return ConditionResult(
        condition="baseline_no_context",
        answer=answer,
        claims=judgements,
        hallucination_count=hallucinated,
        total_claims=len(judgements),
        abstained=False,
        latency_seconds=elapsed,
    )


def run_baseline_with_context(
    example: BenchmarkExample,
    cached_llm: CachedLLM,
    decomposer: ClaimDecomposer,
    verifier: LLMVerifier,
) -> ConditionResult:
    """LLM gets the knowledge passage, no Tether verification."""
    t0 = time.monotonic()
    context = example.documents[0].text
    prompt = _WITH_CONTEXT_PROMPT.format(context=context, question=example.question)
    answer = cached_llm.complete(prompt)
    claims = decomposer.decompose(answer)
    gold_doc = example.documents[0]
    judgements = _judge_claims_against_gold(claims, gold_doc, verifier)
    elapsed = time.monotonic() - t0

    hallucinated = sum(1 for j in judgements if not j.supported)
    return ConditionResult(
        condition="baseline_with_context",
        answer=answer,
        claims=judgements,
        hallucination_count=hallucinated,
        total_claims=len(judgements),
        abstained=False,
        latency_seconds=elapsed,
    )


def run_tether_full(
    example: BenchmarkExample,
    cached_llm: CachedLLM,
    decomposer: ClaimDecomposer,
    verifier: LLMVerifier,
) -> ConditionResult:
    """Full Tether pipeline: retrieve → generate → decompose → verify → enforce."""
    t0 = time.monotonic()
    gold_doc = example.documents[0]

    retriever = BM25Retriever()
    retriever.add_documents([gold_doc])

    pipeline = TetherPipeline(
        llm=cached_llm,
        retriever=retriever,
        decomposer=ClaimDecomposer(llm=cached_llm),
        verifier=LLMVerifier(llm=cached_llm),
        enforcer=CitationEnforcer(mode="flag", confidence_threshold=0.7),
    )

    enforced = pipeline.ask(example.question)
    elapsed = time.monotonic() - t0

    # Independent hallucination judge against gold passage
    claims = decomposer.decompose(enforced.raw_answer)
    judgements = _judge_claims_against_gold(claims, gold_doc, verifier)
    hallucinated = sum(1 for j in judgements if not j.supported)

    return ConditionResult(
        condition="tether_full",
        answer=enforced.text,
        claims=judgements,
        hallucination_count=hallucinated,
        total_claims=len(judgements),
        abstained=enforced.abstained,
        latency_seconds=elapsed,
    )


def run_example(
    example: BenchmarkExample,
    cached_llm: CachedLLM,
    decomposer: ClaimDecomposer,
    verifier: LLMVerifier,
) -> ExampleResult:
    """Run all three conditions on one example."""
    bnc = run_baseline_no_context(example, cached_llm, decomposer, verifier)
    bwc = run_baseline_with_context(example, cached_llm, decomposer, verifier)
    tf = run_tether_full(example, cached_llm, decomposer, verifier)
    return ExampleResult(
        example_id=example.id,
        question=example.question,
        gold_answer=example.gold_answer,
        hallucinated_answer=example.hallucinated_answer,
        baseline_no_context=bnc,
        baseline_with_context=bwc,
        tether_full=tf,
    )


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

@dataclass
class ConditionAggregate:
    condition: str
    n_examples: int
    total_claims: int
    hallucinated_claims: int
    abstention_count: int
    total_latency: float
    answer_relevance: float = 0.0
    wilson_lower: float = 0.0
    wilson_upper: float = 0.0

    @property
    def hallucination_rate(self) -> float:
        if self.total_claims == 0:
            return 0.0
        return self.hallucinated_claims / self.total_claims

    @property
    def abstention_rate(self) -> float:
        return self.abstention_count / self.n_examples if self.n_examples else 0.0

    @property
    def avg_latency(self) -> float:
        return self.total_latency / self.n_examples if self.n_examples else 0.0


def _compute_answer_relevance(results: list[ExampleResult], condition_attr: str) -> float:
    """Compute mean cosine similarity between generated and gold answers."""
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("all-MiniLM-L6-v2")
        pairs = [(getattr(r, condition_attr).answer, r.gold_answer) for r in results
                 if not getattr(r, condition_attr).abstained]
        if not pairs:
            return 0.0
        pred_embs = model.encode([p[0] for p in pairs], convert_to_numpy=True, show_progress_bar=False)
        gold_embs = model.encode([p[1] for p in pairs], convert_to_numpy=True, show_progress_bar=False)
        sims = [float(np.dot(p, g) / (np.linalg.norm(p) * np.linalg.norm(g) + 1e-10))
                for p, g in zip(pred_embs, gold_embs)]
        return float(np.mean(sims))
    except Exception as e:
        logger.warning("answer_relevance computation failed: %s", e)
        return float("nan")


def aggregate(results: list[ExampleResult]) -> dict[str, ConditionAggregate]:
    aggs: dict[str, ConditionAggregate] = {}
    for cond_attr, cond_name in [
        ("baseline_no_context", "baseline_no_context"),
        ("baseline_with_context", "baseline_with_context"),
        ("tether_full", "tether_full"),
    ]:
        crs = [getattr(r, cond_attr) for r in results]
        total_claims = sum(c.total_claims for c in crs)
        hallucinated = sum(c.hallucination_count for c in crs)
        lo, hi = wilson_ci(hallucinated, total_claims)
        agg = ConditionAggregate(
            condition=cond_name,
            n_examples=len(results),
            total_claims=total_claims,
            hallucinated_claims=hallucinated,
            abstention_count=sum(1 for c in crs if c.abstained),
            total_latency=sum(c.latency_seconds for c in crs),
            wilson_lower=lo,
            wilson_upper=hi,
        )
        agg.answer_relevance = _compute_answer_relevance(results, cond_attr)
        aggs[cond_name] = agg
    return aggs


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=str(Path(__file__).parent.parent),
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sample_examples(results: list[ExampleResult]) -> list[tuple[str, ExampleResult]]:
    """Pick 5 examples for the report per the brief's rules:
    - First 2 where Tether reduced hallucination (tether < no_context)
    - First 2 where Tether did NOT reduce hallucination
    - First abstention (or note if none)
    """
    helped, didnt_help, abstained = [], [], []

    for r in results:
        if r.tether_full.abstained and len(abstained) < 1:
            abstained.append(("abstained", r))
        elif (r.tether_full.hallucination_rate < r.baseline_no_context.hallucination_rate
              and len(helped) < 2):
            helped.append(("tether_helped", r))
        elif (r.tether_full.hallucination_rate >= r.baseline_no_context.hallucination_rate
              and len(didnt_help) < 2):
            didnt_help.append(("tether_no_help", r))

        if len(helped) == 2 and len(didnt_help) == 2 and len(abstained) >= 1:
            break

    # Fill up to 5 if categories are sparse
    sampled = helped + didnt_help + abstained
    remaining = [r for r in results if r not in [s[1] for s in sampled]]
    while len(sampled) < 5 and remaining:
        sampled.append(("additional", remaining.pop(0)))
    return sampled[:5]


def build_report(
    results: list[ExampleResult],
    aggs: dict[str, ConditionAggregate],
    n_samples: int,
    seed: int,
    cache_hits: int,
    cache_misses: int,
    total_elapsed: float,
    model: str = _MODEL,
) -> str:
    commit = _git_commit_hash()
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    bnc = aggs["baseline_no_context"]
    bwc = aggs["baseline_with_context"]
    tf = aggs["tether_full"]

    # Determine if Tether is meaningfully better
    ci_bnc = (bnc.wilson_lower, bnc.wilson_upper)
    ci_bwc = (bwc.wilson_lower, bwc.wilson_upper)
    ci_tf = (tf.wilson_lower, tf.wilson_upper)
    overlap_nc = intervals_overlap(ci_bnc, ci_tf)
    overlap_wc = intervals_overlap(ci_bwc, ci_tf)

    if not overlap_nc and tf.hallucination_rate < bnc.hallucination_rate:
        vs_no_context = "✅ Tether's CI does NOT overlap with baseline-no-context — statistically meaningful reduction."
    elif overlap_nc:
        vs_no_context = "⚠️ Tether's CI OVERLAPS with baseline-no-context — difference is NOT statistically significant."
    else:
        vs_no_context = "⚠️ Tether showed HIGHER hallucination rate than baseline-no-context (unexpected — see limitations)."

    if not overlap_wc and tf.hallucination_rate < bwc.hallucination_rate:
        vs_with_context = "✅ Tether's CI does NOT overlap with baseline-with-context — statistically meaningful reduction."
    elif overlap_wc:
        vs_with_context = "⚠️ Tether's CI OVERLAPS with baseline-with-context — difference is NOT statistically significant."
    else:
        vs_with_context = "⚠️ Tether showed HIGHER hallucination rate than baseline-with-context (unexpected — see limitations)."

    lines = [
        "# Tether v0.2 — HaluEval Honest Evaluation",
        "",
        "## Run Metadata",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| Date | {now} |",
        f"| Model | `{model}` |",
        f"| Dataset | HaluEval QA (pminervini/HaluEval) |",
        f"| Sample size | {n_samples} examples |",
        f"| Shuffle seed | {seed} |",
        f"| Git commit | `{commit}` |",
        f"| Total wall time | {total_elapsed:.0f}s |",
        f"| Cache hits / misses | {cache_hits} / {cache_misses} |",
        "",
        "## Hallucination Rate Comparison",
        "",
        "Hallucination rate = fraction of generated claims NOT supported by the gold",
        "knowledge passage. The judge uses the gold passage for all three conditions",
        "(independent of retrieval quality).",
        "",
        "| Condition | Claims | Hallucinated | Rate | 95% Wilson CI |",
        "|-----------|--------|-------------|------|---------------|",
        f"| baseline_no_context | {bnc.total_claims} | {bnc.hallucinated_claims} | "
        f"{bnc.hallucination_rate:.1%} | [{bnc.wilson_lower:.1%}, {bnc.wilson_upper:.1%}] |",
        f"| baseline_with_context | {bwc.total_claims} | {bwc.hallucinated_claims} | "
        f"{bwc.hallucination_rate:.1%} | [{bwc.wilson_lower:.1%}, {bwc.wilson_upper:.1%}] |",
        f"| tether_full | {tf.total_claims} | {tf.hallucinated_claims} | "
        f"{tf.hallucination_rate:.1%} | [{tf.wilson_lower:.1%}, {tf.wilson_upper:.1%}] |",
        "",
        "## Other Metrics",
        "",
        "| Condition | Abstention Rate | Answer Relevance | Avg Latency |",
        "|-----------|----------------|-----------------|-------------|",
        f"| baseline_no_context | {bnc.abstention_rate:.1%} | {bnc.answer_relevance:.3f} | {bnc.avg_latency:.1f}s |",
        f"| baseline_with_context | {bwc.abstention_rate:.1%} | {bwc.answer_relevance:.3f} | {bwc.avg_latency:.1f}s |",
        f"| tether_full | {tf.abstention_rate:.1%} | {tf.answer_relevance:.3f} | {tf.avg_latency:.1f}s |",
        "",
        "## Statistical Verdict",
        "",
        vs_no_context,
        "",
        vs_with_context,
        "",
        "> **Reminder:** Tether reduces but does NOT eliminate hallucinations.",
        "> Hallucinations are a structural property of LLMs.",
        "",
        "## Sampled Examples",
        "",
        "Selection: first 2 where Tether helped, first 2 where it didn't, first abstention.",
        "If a category is absent, we say so.",
        "",
    ]

    sampled = _sample_examples(results)
    if not any(label == "abstained" for label, _ in sampled):
        lines.append("_No abstentions occurred in this run._")
        lines.append("")

    for i, (label, r) in enumerate(sampled, 1):
        bnc_r = r.baseline_no_context
        bwc_r = r.baseline_with_context
        tf_r = r.tether_full
        lines += [
            f"### Example {i} — `{label}` ({r.example_id})",
            "",
            f"**Question:** {r.question}",
            "",
            f"**Gold answer:** {r.gold_answer}",
            "",
            f"| Condition | Answer (truncated) | Hall. rate |",
            f"|-----------|-------------------|------------|",
            f"| baseline_no_context | {bnc_r.answer[:120].replace(chr(10),' ')}… | {bnc_r.hallucination_rate:.0%} |",
            f"| baseline_with_context | {bwc_r.answer[:120].replace(chr(10),' ')}… | {bwc_r.hallucination_rate:.0%} |",
            f"| tether_full | {tf_r.answer[:120].replace(chr(10),' ')}… | {tf_r.hallucination_rate:.0%} |",
            "",
        ]

    lines += [
        "## Limitations",
        "",
        "1. **Sample size:** 100 examples is enough for a first estimate but Wilson CIs are still "
        "wide (~±5-10%). Do not generalize without a larger run.",
        "",
        "2. **LLM-as-judge:** The hallucination verifier is the same LLM that generates answers. "
        "It may be systematically biased — e.g., it might be more lenient when judging its own output. "
        "A separate NLI model (v0.3) would remove this bias.",
        "",
        "3. **Single-document retrieval:** HaluEval provides exactly one knowledge passage per question. "
        "Tether's retrieval advantage may be larger in real settings with larger corpora.",
        "",
        "4. **Groq free-tier rate limiting:** Calls were throttled and retried. "
        "Measured latency includes backoff delays and is not representative of production throughput.",
        "",
        "5. **HaluEval construction:** HaluEval's hallucinated answers were generated by GPT-3.5. "
        "Questions may be biased toward topics where GPT-3.5 hallucinated — not a uniform sample of "
        "real-world queries.",
        "",
        "6. **Flag mode only:** We tested Tether in `flag` mode. Abstain mode would show a very "
        "different profile (higher abstention rate, lower hallucination rate on non-abstained answers).",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def estimate_tokens_per_example(
    example: BenchmarkExample,
    cached_llm: CachedLLM,
    decomposer: ClaimDecomposer,
    verifier: LLMVerifier,
) -> int:
    """Rough estimate: count chars in all prompts for one example, divide by 4."""
    from tether.decomposer import _DECOMPOSE_PROMPT
    from tether.verifier import _VERIFY_PROMPT
    from tether.pipeline import _ANSWER_PROMPT

    context = example.documents[0].text
    question = example.question
    n = 0

    # 3 answer generation prompts
    n += len(_NO_CONTEXT_PROMPT.format(question=question))
    n += len(_WITH_CONTEXT_PROMPT.format(context=context, question=question))
    n += len(_ANSWER_PROMPT.format(context=context, question=question))

    # Assume ~3 claims per answer, 3 conditions = 9 decompose + 9 verify calls
    fake_answer = "This is a sample answer with about twenty words total for estimation purposes here."
    n += len(_DECOMPOSE_PROMPT.format(text=fake_answer)) * 9
    evidence_text = f"[{example.documents[0].id}] ({example.documents[0].source})\n{context}"
    n += len(_VERIFY_PROMPT.format(claim="Sample claim text.", evidence=evidence_text)) * 9

    return n // 4  # chars → approximate tokens


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="HaluEval honest benchmark")
    parser.add_argument("--n", type=int, default=100, help="Number of examples (default 100)")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default 42)")
    parser.add_argument("--dry-run", action="store_true", help="Estimate cost only, don't run")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--model", default=_MODEL, help="LiteLLM model string")
    args = parser.parse_args()

    logger.info("Loading HaluEval QA (seed=%d, n=%d)...", args.seed, args.n)
    examples = load_halueval_qa(max_samples=args.n, seed=args.seed)
    logger.info("Loaded %d examples", len(examples))

    cache = LLMCache(str(_CACHE_PATH))
    base_llm = LLMClient(model=args.model)
    cached_llm = CachedLLM(base_llm, cache, model=args.model)
    decomposer = ClaimDecomposer(llm=cached_llm)
    verifier = LLMVerifier(llm=cached_llm)

    # Dry run: estimate cost on 3 examples
    logger.info("Dry-run cost estimation on 3 examples...")
    total_tokens_3 = sum(
        estimate_tokens_per_example(ex, cached_llm, decomposer, verifier)
        for ex in examples[:3]
    )
    tokens_per_example = total_tokens_3 / 3
    estimated_total = int(tokens_per_example * args.n)
    # Groq free tier: $0 but 100k tokens/day cap
    print(f"\n{'='*60}")
    print(f"COST ESTIMATE")
    print(f"{'='*60}")
    print(f"Examples:              {args.n}")
    print(f"Estimated tokens/ex:   ~{tokens_per_example:,.0f}")
    print(f"Estimated total:       ~{estimated_total:,.0f} tokens")
    print(f"Groq free tier cap:    100,000 tokens/day")
    print(f"Days needed (free):    ~{estimated_total / 100_000:.1f}")
    print(f"Cache size now:        {cache.size()} entries")
    print(f"(Cached calls are FREE and instant)")
    print(f"{'='*60}\n")

    if args.dry_run:
        print("--dry-run specified. Exiting without running.")
        return

    if not args.yes:
        ans = input("Proceed with full run? [y/N] ").strip().lower()
        if ans != "y":
            print("Aborted.")
            return

    # Full run
    results: list[ExampleResult] = []
    errors = 0
    t_start = time.monotonic()

    for i, example in enumerate(examples):
        try:
            result = run_example(example, cached_llm, decomposer, verifier)
            results.append(result)
            bnc = result.baseline_no_context
            bwc = result.baseline_with_context
            tf = result.tether_full
            logger.info(
                "[%d/%d] %s | no_ctx=%.0f%% ctx=%.0f%% tether=%.0f%% | latency=%.1fs",
                i + 1, len(examples), example.id[:20],
                bnc.hallucination_rate * 100,
                bwc.hallucination_rate * 100,
                tf.hallucination_rate * 100,
                bnc.latency_seconds + bwc.latency_seconds + tf.latency_seconds,
            )
        except Exception as e:
            logger.error("[%d/%d] FAILED %s: %s", i + 1, len(examples), example.id, e)
            errors += 1
            continue

    total_elapsed = time.monotonic() - t_start

    if not results:
        print("ERROR: No results collected. Check logs for failures.")
        sys.exit(1)

    # Aggregate
    aggs = aggregate(results)

    # Write JSON results
    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    json_data = {
        "metadata": {
            "model": args.model,
            "n_requested": args.n,
            "n_completed": len(results),
            "n_errors": errors,
            "seed": args.seed,
            "git_commit": _git_commit_hash(),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "aggregates": {
            name: {
                "hallucination_rate": agg.hallucination_rate,
                "wilson_lower": agg.wilson_lower,
                "wilson_upper": agg.wilson_upper,
                "abstention_rate": agg.abstention_rate,
                "answer_relevance": agg.answer_relevance,
                "avg_latency_seconds": agg.avg_latency,
                "total_claims": agg.total_claims,
                "hallucinated_claims": agg.hallucinated_claims,
            }
            for name, agg in aggs.items()
        },
        "per_example": [
            {
                "id": r.example_id,
                "question": r.question,
                "gold_answer": r.gold_answer,
                "conditions": {
                    cond: {
                        "answer": getattr(r, cond).answer,
                        "hallucination_rate": getattr(r, cond).hallucination_rate,
                        "total_claims": getattr(r, cond).total_claims,
                        "hallucinated_claims": getattr(r, cond).hallucination_count,
                        "abstained": getattr(r, cond).abstained,
                        "latency_seconds": getattr(r, cond).latency_seconds,
                        "claims": [
                            {"text": c.text, "supported": c.supported,
                             "confidence": c.confidence, "reason": c.reason}
                            for c in getattr(r, cond).claims
                        ],
                    }
                    for cond in ["baseline_no_context", "baseline_with_context", "tether_full"]
                },
            }
            for r in results
        ],
    }
    _RESULTS_PATH.write_text(json.dumps(json_data, indent=2), encoding="utf-8")
    logger.info("JSON results written: %s", _RESULTS_PATH)

    # Write Markdown report
    report = build_report(
        results, aggs, len(results), args.seed,
        cached_llm.cache_hits, cached_llm.cache_misses, total_elapsed,
        model=args.model,
    )
    _REPORT_PATH.write_text(report, encoding="utf-8")
    logger.info("Markdown report written: %s", _REPORT_PATH)

    # Print summary
    bnc = aggs["baseline_no_context"]
    bwc = aggs["baseline_with_context"]
    tf = aggs["tether_full"]
    ci_bnc = (bnc.wilson_lower, bnc.wilson_upper)
    ci_bwc = (bwc.wilson_lower, bwc.wilson_upper)
    ci_tf = (tf.wilson_lower, tf.wilson_upper)

    print(f"\n{'='*70}")
    print("HALLUCINATION RATE RESULTS")
    print(f"{'='*70}")
    print(f"baseline_no_context:   {bnc.hallucination_rate:.1%}  95% CI [{bnc.wilson_lower:.1%}, {bnc.wilson_upper:.1%}]")
    print(f"baseline_with_context: {bwc.hallucination_rate:.1%}  95% CI [{bwc.wilson_lower:.1%}, {bwc.wilson_upper:.1%}]")
    print(f"tether_full:           {tf.hallucination_rate:.1%}  95% CI [{tf.wilson_lower:.1%}, {tf.wilson_upper:.1%}]")
    print()
    print(f"CIs overlap (tether vs no_context):   {'YES — not significant' if intervals_overlap(ci_bnc, ci_tf) else 'NO — significant'}")
    print(f"CIs overlap (tether vs with_context): {'YES — not significant' if intervals_overlap(ci_bwc, ci_tf) else 'NO — significant'}")
    print()
    print(f"Completed: {len(results)}/{len(examples)} examples  |  Errors: {errors}  |  Wall time: {total_elapsed:.0f}s")
    print(f"Cache: {cached_llm.cache_hits} hits / {cached_llm.cache_misses} misses")
    print(f"\nReport:  {_REPORT_PATH}")
    print(f"Results: {_RESULTS_PATH}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
