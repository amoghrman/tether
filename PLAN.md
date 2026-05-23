# Tether — Build Plan

## v0.1 (complete)
Core pipeline: BM25/hybrid retrieval, claim decomposition, LLM verification, citation enforcement.
51 tests passing. Mini benchmark (hand-crafted) shows 0% hallucination on 20 examples.

## v0.2 — Honest Evaluation on HaluEval (current)

### Goal
Replace the hand-crafted mini benchmark with a real, independent benchmark.
Report whatever number comes out. Do not tune to look good.

### Key design decisions

**Independent hallucination judge**: For all three conditions, claims are verified against
the GOLD KNOWLEDGE PASSAGE from HaluEval — NOT the retrieved docs. This keeps the metric
independent of retrieval quality and prevents Tether from grading its own homework.

**Three conditions**:
- `baseline_no_context`: LLM answers from parametric memory. No context, no Tether.
- `baseline_with_context`: LLM gets the knowledge passage as context. No Tether verification.
- `tether_full`: Full Tether pipeline. Retrieve → generate → decompose → verify → enforce.

**SQLite LLM cache** (`benchmarks_data/llm_cache.sqlite`): Every LLM call is cached by
(model, SHA256(prompt)). Reruns are free. First run consumes quota.

**Wilson score CIs**: All hallucination rates reported with 95% Wilson score confidence
intervals. Correct asymmetry at small n (100 samples).

**Cost gate**: Dry run on 3 examples → estimate → user confirms → full 100.

### Build order

1. ✅ v0.1 tests passing (51)
2. ✅ Branch: v0.2-honest-eval
3. ✅ Install: datasets, pandas, tabulate
4. [ ] evals/cache.py — SQLite LLM call cache
5. [ ] evals/stats.py — Wilson CI, basic stats
6. [ ] evals/datasets.py — BenchmarkExample, load_halueval_qa()
7. [ ] tests/test_halueval_loader.py
8. [ ] tests/test_caching.py
9. [ ] tests/test_wilson.py
10. [ ] Run new tests (should be 54+)
11. [ ] evals/run_halueval.py — full comparison script
12. [ ] Dry run (3 examples) + cost estimate + user confirm
13. [ ] Full run (100 examples)
14. [ ] Commit all changes

### Success criteria
- All previous tests still pass (51)
- New tests pass (3+)
- halueval_report.md exists with Wilson CIs and 5 sampled examples
- halueval_results.json is valid JSON
- Second run completes in <30s (cache)
- Results reported honestly regardless of outcome
