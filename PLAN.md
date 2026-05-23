# Tether v0.1 — Build Plan

## Brief Summary
Tether is a Python hallucination-reduction framework combining retrieval grounding, claim decomposition, entailment verification, and citation enforcement. It does NOT claim to eliminate hallucinations.

## Build Order

### Step 1 — Project skeleton
- `pyproject.toml`, `requirements.txt`, `.gitignore`, `.env.example`, `LICENSE`
- Create all directories and `__init__.py` files
- Set up `.venv` and install dependencies
- Verify: `python -c "import litellm"`

### Step 2 — Core types + LLM wrapper
- `tether/types.py` — `Document`, `Claim`, `VerificationResult` dataclasses
- `tether/llm.py` — `LLMClient` (litellm wrapper) + `MockLLM`
- `tests/test_pipeline.py` (stub) + tests for MockLLM
- Run: `pytest`

### Step 3 — Retriever (BM25 first)
- `tether/retriever.py` — `Retriever` ABC, `BM25Retriever`
- `tests/test_retriever.py`
- Run: `pytest tests/test_retriever.py`

### Step 4 — Decomposer
- `tether/decomposer.py` — `ClaimDecomposer` with robust JSON parsing + fuzzy span matching
- `tests/test_decomposer.py`
- Run: `pytest tests/test_decomposer.py`

### Step 5 — Verifier
- `tether/verifier.py` — `Verifier` ABC, `LLMVerifier`, `NLIVerifier` stub
- `tests/test_verifier.py`
- Run: `pytest tests/test_verifier.py`

### Step 6 — Enforcer
- `tether/enforcer.py` — `CitationEnforcer` with flag/strip/abstain modes
- `tests/test_enforcer.py`
- Run: `pytest tests/test_enforcer.py`

### Step 7 — Pipeline + integration test
- `tether/pipeline.py` — `TetherPipeline` orchestrator
- Integration test using MockLLM end-to-end
- Run: `pytest`

### Step 8 — Mini benchmark data
- `benchmarks_data/mini_set.json` — 20 hand-crafted Q/A/source triples
- Diverse domains: history, science, current_events, trick
- Include adversarial examples

### Step 9 — Eval harness
- `evals/metrics.py` — hallucination_rate, citation_accuracy, abstention_rate, answer_relevance
- `evals/harness.py` — EvalHarness, EvalReport
- `evals/datasets.py` — mini_set loader + HaluEval/TruthfulQA stubs

### Step 10 — Examples
- `examples/quickstart.py` — 30-line demo
- `examples/compare_with_without.py` — shows hallucination rate with vs without Tether

### Step 11 — Dense retrieval
- Add `HybridRetriever` to `retriever.py` (BM25 + sentence-transformers + RRF)
- Make dense model optional

### Step 12 — README
- Install, quickstart code, eval results, explicit "does NOT eliminate hallucinations" disclaimer

### Step 13 — Final run
- Run full eval comparing baseline vs Tether on mini set
- Report honest numbers

## Key Technical Decisions
- litellm for LLM abstraction (provider-agnostic)
- rank_bm25 for lexical retrieval
- sentence-transformers (all-MiniLM-L6-v2) for dense (optional)
- Reciprocal Rank Fusion (RRF) for hybrid scoring
- tenacity for exponential backoff on rate limits
- python-dotenv for .env loading
- pytest + ruff for testing/linting

## Success Criteria
- [ ] `pytest` passes all tests (using MockLLM)
- [ ] `python examples/quickstart.py` runs against Groq in <30s
- [ ] `python examples/compare_with_without.py` outputs Markdown report
- [ ] Numbers are honest
- [ ] README explains project, install, quickstart, eval results, disclaimer
- [ ] All code has docstrings; no `print()` outside CLI scripts
