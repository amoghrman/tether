"""TetherPipeline: the main orchestrator for hallucination-reduced question answering."""

from __future__ import annotations

import logging
from typing import Literal

from tether.decomposer import ClaimDecomposer
from tether.enforcer import CitationEnforcer, EnforcedAnswer
from tether.llm import LLMClient, MockLLM
from tether.retriever import BM25Retriever, Retriever
from tether.types import Document, VerificationResult
from tether.verifier import LLMVerifier, Verifier

logger = logging.getLogger(__name__)

_ANSWER_PROMPT = """\
Answer the following question using ONLY the information provided in the context below. \
Write complete sentences with enough detail to make each factual claim independently verifiable. \
If the context does not contain enough information to answer, say so explicitly. \
Do not use external knowledge beyond what is in the context.

Context:
{context}

Question: {question}"""


class TetherPipeline:
    """Full hallucination-reduction pipeline.

    Workflow for ask():
        1. Retrieve top-k documents for the question.
        2. Generate an answer grounded in those documents.
        3. Decompose the answer into atomic factual claims.
        4. Verify each claim against the retrieved evidence.
        5. Enforce citation policy (flag / strip / abstain).

    Usage::

        from tether import TetherPipeline, Document

        pipeline = TetherPipeline()
        pipeline.index([Document(id="d1", text="...", source="wiki")])
        result = pipeline.ask("What is the capital of France?")
        print(result.text)
    """

    def __init__(
        self,
        llm: LLMClient | MockLLM | None = None,
        retriever: Retriever | None = None,
        decomposer: ClaimDecomposer | None = None,
        verifier: Verifier | None = None,
        enforcer: CitationEnforcer | None = None,
        retrieval_k: int = 5,
    ) -> None:
        """
        Args:
            llm: LLM for answer generation. Defaults to LLMClient() (Groq).
            retriever: Document retriever. Defaults to BM25Retriever.
            decomposer: Claim decomposer. Defaults to ClaimDecomposer.
            verifier: Claim verifier. Defaults to LLMVerifier.
            enforcer: Citation enforcer. Defaults to CitationEnforcer(mode="flag").
            retrieval_k: Number of documents to retrieve per question.
        """
        self._llm = llm or LLMClient()
        self._retriever = retriever or BM25Retriever()
        self._decomposer = decomposer or ClaimDecomposer(llm=self._llm)
        self._verifier = verifier or LLMVerifier(llm=self._llm)
        self._enforcer = enforcer or CitationEnforcer()
        self._retrieval_k = retrieval_k

    def index(self, documents: list[Document]) -> None:
        """Add documents to the retrieval index.

        Args:
            documents: List of Document objects to index as the knowledge base.
        """
        self._retriever.add_documents(documents)
        logger.info("Indexed %d documents", len(documents))

    def ask(self, question: str, k: int | None = None) -> EnforcedAnswer:
        """Run the full Tether pipeline for a question.

        Steps: retrieve → generate → decompose → verify → enforce.

        Args:
            question: The question to answer.
            k: Number of documents to retrieve. Falls back to self._retrieval_k.

        Returns:
            EnforcedAnswer with grounded, verified, and enforced answer text.
        """
        k = k or self._retrieval_k
        logger.info("Pipeline ask: %r (k=%d)", question[:80], k)

        # 1. Retrieve
        retrieved = self._retriever.search(question, k=k)
        docs = [doc for doc, _score in retrieved]
        logger.debug("Retrieved %d documents", len(docs))

        # 2. Generate grounded answer
        context = "\n\n".join(f"[{doc.id}] {doc.text}" for doc in docs) if docs else "(no context available)"
        prompt = _ANSWER_PROMPT.format(context=context, question=question)
        raw_answer = self._llm.complete(prompt)
        logger.debug("Generated answer (%d chars)", len(raw_answer))

        # 3. Decompose into claims
        claims = self._decomposer.decompose(raw_answer)
        logger.debug("Decomposed into %d claims", len(claims))

        # 4. Verify each claim
        verifications: list[VerificationResult] = []
        for claim in claims:
            result = self._verifier.verify(claim, docs)
            verifications.append(result)

        # 5. Enforce
        enforced = self._enforcer.enforce(raw_answer, verifications)
        logger.info(
            "Enforce complete: abstained=%s, flagged=%d, supported=%d",
            enforced.abstained,
            len(enforced.flagged_spans),
            sum(1 for v in verifications if v.supported),
        )
        return enforced

    def generate_raw(self, question: str, k: int | None = None) -> str:
        """Generate an answer with RAG context but without Tether verification.

        Retrieves context and generates an answer, but does NOT decompose,
        verify, or enforce. Use this to compare latency or raw output quality.

        Args:
            question: The question to answer.
            k: Number of documents to retrieve.

        Returns:
            Raw LLM answer string.
        """
        k = k or self._retrieval_k
        retrieved = self._retriever.search(question, k=k)
        docs = [doc for doc, _ in retrieved]
        context = "\n\n".join(f"[{doc.id}] {doc.text}" for doc in docs) if docs else "(no context available)"
        prompt = _ANSWER_PROMPT.format(context=context, question=question)
        return self._llm.complete(prompt)

    def generate_no_context(self, question: str) -> str:
        """Generate an answer using the LLM's parametric knowledge — no retrieval.

        This is the true baseline for hallucination comparison: the LLM answers
        from memory alone, without any grounding documents. Verifying these claims
        against the knowledge-base documents measures how often the LLM's intrinsic
        knowledge diverges from what your documents say.

        Args:
            question: The question to answer.

        Returns:
            Raw LLM answer string with no grounding context.
        """
        prompt = (
            f"Answer the following question as accurately as possible. "
            f"Write complete sentences.\n\nQuestion: {question}"
        )
        return self._llm.complete(prompt)
