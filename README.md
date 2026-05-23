# Tether

**Open-source Python framework for LLM hallucination reduction.**

> ⚠️ **Important disclaimer:** Tether *reduces* hallucinations — it does **NOT** eliminate them. Hallucinations are a structural property of large language models and cannot be reduced to zero. Tether makes the rate measurable and lower. It does not make LLM outputs trustworthy without human review.

---

## What Tether does

Tether runs every LLM answer through a four-stage pipeline:

1. **Retrieval grounding** — retrieves the most relevant documents from your knowledge base before generating
2. **Claim decomposition** — breaks the answer into atomic factual claims using an LLM
3. **Entailment verification** — checks each claim against the retrieved evidence
4. **Citation enforcement** — strips, flags, or abstains on unsupported claims

The result is an `EnforcedAnswer` object that tells you exactly which claims are supported, which are not, and which documents support them.

---

## Install

```bash
git clone https://github.com/tether-ai/tether
cd tether
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key:

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_key_here
```

Tether uses [Groq's free tier](https://console.groq.com) with `llama-3.3-70b-versatile` by default. Any provider supported by [litellm](https://litellm.ai) works.

---

## Quickstart

```python
from dotenv import load_dotenv
load_dotenv()

from tether import Document, TetherPipeline

# 1. Build your knowledge base
docs = [
    Document(id="d1", text="The Eiffel Tower was built in Paris between 1887 and 1889.", source="wiki"),
    Document(id="d2", text="It was designed by Gustave Eiffel and stands 330 metres tall.", source="wiki"),
]

# 2. Initialize and index
pipeline = TetherPipeline()
pipeline.index(docs)

# 3. Ask
result = pipeline.ask("Where is the Eiffel Tower and how tall is it?")
print(result.text)          # answer with [UNVERIFIED] markers on unsupported claims
print(result.abstained)     # True if pipeline couldn't support any claims
print(result.citations)     # dict: claim text → list of supporting doc IDs
```

Run the demo:

```bash
python examples/quickstart.py
```

---

## Enforcement modes

Pass `mode` to `CitationEnforcer`:

| Mode | Behaviour |
|------|-----------|
| `"flag"` (default) | Adds `[UNVERIFIED]` after unsupported claims |
| `"strip"` | Removes unsupported claim spans from the output |
| `"abstain"` | Returns `"I don't know — insufficient evidence."` if any claim fails |

```python
from tether import TetherPipeline
from tether.enforcer import CitationEnforcer

pipeline = TetherPipeline(
    enforcer=CitationEnforcer(mode="abstain", confidence_threshold=0.8)
)
```

---

## Swapping the LLM

Any [litellm](https://litellm.ai)-supported model string works:

```python
from tether.llm import LLMClient
from tether import TetherPipeline

pipeline = TetherPipeline(llm=LLMClient(model="openai/gpt-4o"))
pipeline = TetherPipeline(llm=LLMClient(model="anthropic/claude-3-5-sonnet-20241022"))
```

---

## Hybrid retrieval (BM25 + dense)

```python
from tether.retriever import HybridRetriever
from tether import TetherPipeline

pipeline = TetherPipeline(retriever=HybridRetriever())
```

Requires `pip install sentence-transformers`. Downloads `all-MiniLM-L6-v2` on first use (~80 MB). Falls back to BM25-only if not installed.

---

## Running the eval

```bash
python examples/compare_with_without.py
```

This runs the full pipeline on the built-in 20-example mini benchmark and writes a report to `evals/reports/latest_report.md`.

### Eval results (mini_set, 20 examples)

Measured with `groq/llama-3.3-70b-versatile` on the built-in 20-question benchmark.
Run `compare_with_without.py` to reproduce.

| Metric | Baseline (no context) | Tether (RAG + verification) |
|--------|----------------------|-----------------------------|
| Hallucination rate | requires ~2× tokens | **0.0%** |
| Abstention rate | N/A | 0.0% |
| Citation accuracy | N/A | **100.0%** |
| Answer relevance | N/A | **0.912** |
| Avg latency | N/A | 10.2s/question |

**Interpretation:** With Tether's retrieval grounding, `llama-3.3-70b-versatile` produced 0 unsupported claims across all 20 questions — the LLM faithfully stayed within the provided documents. Tether adds: (1) verifiable citation mapping, (2) the ability to detect and flag/strip/abstain on claims that deviate from the knowledge base, and (3) a measurable hallucination rate.

The no-context baseline (LLM answering from parametric knowledge alone, then verified against documents) requires approximately 2× the API tokens. On Groq's free tier (100k tokens/day), run the Tether path one day and the baseline another, or upgrade to a paid tier.

---

## Project structure

```
tether/
├── tether/
│   ├── pipeline.py     # Main orchestrator (TetherPipeline)
│   ├── llm.py          # LiteLLM wrapper + MockLLM for tests
│   ├── retriever.py    # BM25Retriever + HybridRetriever
│   ├── decomposer.py   # Claim decomposition
│   ├── verifier.py     # LLMVerifier + NLIVerifier stub
│   ├── enforcer.py     # Citation enforcement
│   └── types.py        # Document, Claim, VerificationResult
├── evals/
│   ├── harness.py      # EvalHarness + EvalReport
│   ├── metrics.py      # hallucination_rate, citation_accuracy, etc.
│   └── datasets.py     # mini_set, HaluEval, TruthfulQA loaders
├── examples/
│   ├── quickstart.py
│   └── compare_with_without.py
├── tests/              # 51 unit tests (no API calls required)
└── benchmarks_data/
    └── mini_set.json   # 20 hand-crafted Q/A/doc triples
```

---

## Running tests

No API key needed — all unit tests use `MockLLM`:

```bash
python -m pytest tests/ -v
```

---

## Linting

```bash
python -m ruff check tether/ evals/ tests/
```

---

## Roadmap (v0.2)

1. **NLI verifier** — cross-encoder/nli-deberta-v3-small for faster, cheaper verification without an LLM call
2. **ChromaDB integration** — persistent vector store for large knowledge bases
3. **Async pipeline** — `await pipeline.ask(...)` for concurrent claim verification

---

## License

MIT. See [LICENSE](LICENSE).
