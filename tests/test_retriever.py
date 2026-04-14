"""
Tests for retriever and pipeline.

All tests use FakeEmbedder — no API calls, no env vars needed.
The FakeEmbedder produces deterministic vectors, so retrieval results
are consistent across runs (even if semantically meaningless).
"""

import pytest

from rag.chunker import chunk_fixed
from rag.embedder import FakeEmbedder
from rag.retriever import Retriever
from rag.store import VectorStore
from rag.pipeline import RAGPipeline, RAGResponse


DOCS = [
    "Python is a high-level programming language known for its readability. "
    "It supports multiple paradigms including procedural, object-oriented, and functional.",

    "FastAPI is a modern web framework for building APIs with Python. "
    "It uses type hints and async/await for high performance.",

    "PostgreSQL is a powerful open source relational database. "
    "It supports JSON, full-text search, and complex queries.",

    "Docker is a platform for containerizing applications. "
    "Containers package code and dependencies together for consistent environments.",
]


@pytest.fixture
def retriever():
    embedder = FakeEmbedder(dims=32)
    store = VectorStore()
    return Retriever(embedder=embedder, store=store)


@pytest.fixture
def indexed_retriever(retriever):
    retriever.index(DOCS, metadata=[{"source": f"doc_{i}"} for i in range(len(DOCS))])
    return retriever


class TestRetriever:
    def test_index_stores_chunks(self, retriever):
        retriever.index(DOCS)
        assert retriever.num_indexed > 0

    def test_index_returns_indexed_docs(self, retriever):
        result = retriever.index(DOCS)
        assert len(result) == len(DOCS)
        for entry in result:
            assert entry.num_chunks >= 1

    def test_index_attaches_metadata(self, retriever):
        meta = [{"source": f"file_{i}.txt", "page": i} for i in range(len(DOCS))]
        retriever.index(DOCS, metadata=meta)

        results = retriever.retrieve("python", top_k=4)
        for r in results:
            assert "source" in r.document.metadata
            assert "page" in r.document.metadata

    def test_retrieve_returns_results(self, indexed_retriever):
        results = indexed_retriever.retrieve("python programming", top_k=3)
        assert len(results) == 3

    def test_retrieve_top_k_respected(self, indexed_retriever):
        results = indexed_retriever.retrieve("database", top_k=2)
        assert len(results) == 2

    def test_retrieve_results_have_scores(self, indexed_retriever):
        results = indexed_retriever.retrieve("web framework", top_k=3)
        for r in results:
            assert isinstance(r.score, float)
            assert -1.0 <= r.score <= 1.0

    def test_retrieve_results_are_ranked(self, indexed_retriever):
        results = indexed_retriever.retrieve("containers docker", top_k=4)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_retrieve_ranks_sequential(self, indexed_retriever):
        results = indexed_retriever.retrieve("query", top_k=3)
        assert [r.rank for r in results] == [1, 2, 3]

    def test_custom_chunker(self):
        embedder = FakeEmbedder(dims=16)
        store = VectorStore()
        retriever = Retriever(
            embedder=embedder,
            store=store,
            chunker=lambda text: chunk_fixed(text, chunk_size=50, overlap=10),
        )
        retriever.index(DOCS)
        # Fixed chunk_size=50 should produce more chunks than paragraph chunking
        assert retriever.num_indexed > len(DOCS)

    def test_empty_document_list(self, retriever):
        result = retriever.index([])
        assert result == []
        assert retriever.num_indexed == 0

    def test_metadata_mismatch_raises(self, retriever):
        with pytest.raises(ValueError):
            retriever.index(DOCS, metadata=[{"x": 1}])  # wrong length


class TestRAGPipeline:
    @pytest.fixture
    def pipeline(self):
        embedder = FakeEmbedder(dims=32)
        retriever = Retriever(embedder=embedder, store=VectorStore())

        def fake_llm(prompt: str) -> str:
            # Echo back a portion of the prompt so we can inspect it
            return f"Answer based on {len(prompt)} char prompt."

        return RAGPipeline(retriever=retriever, llm=fake_llm, top_k=3)

    def test_query_returns_response(self, pipeline):
        pipeline.index(DOCS)
        response = pipeline.query("What is Python?")
        assert isinstance(response, RAGResponse)

    def test_response_has_question(self, pipeline):
        pipeline.index(DOCS)
        response = pipeline.query("What is Docker?")
        assert response.question == "What is Docker?"

    def test_response_has_sources(self, pipeline):
        pipeline.index(DOCS)
        response = pipeline.query("databases")
        assert len(response.sources) > 0
        assert len(response.sources) <= 3  # top_k=3

    def test_response_prompt_contains_question(self, pipeline):
        pipeline.index(DOCS)
        response = pipeline.query("What is FastAPI?")
        assert "What is FastAPI?" in response.prompt

    def test_response_prompt_contains_context(self, pipeline):
        pipeline.index(DOCS)
        response = pipeline.query("programming language")
        assert "Context:" in response.prompt
        assert "Source:" in response.prompt

    def test_llm_receives_prompt(self, pipeline):
        pipeline.index(DOCS)
        received_prompts = []

        def capturing_llm(prompt: str) -> str:
            received_prompts.append(prompt)
            return "captured"

        pipeline.llm = capturing_llm
        pipeline.query("test question")
        assert len(received_prompts) == 1
        assert "test question" in received_prompts[0]
