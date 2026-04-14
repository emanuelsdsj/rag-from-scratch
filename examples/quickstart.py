"""
Quickstart example — RAG pipeline with real APIs.

Requires:
    OPENAI_API_KEY  — for embeddings (text-embedding-3-small)
    ANTHROPIC_API_KEY — for generation (claude-haiku-4-5)

Run:
    python examples/quickstart.py
"""

import os
import sys

# Make sure the package is importable when running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import anthropic

from rag.embedder import OpenAIEmbedder, CachedEmbedder
from rag.retriever import Retriever
from rag.store import VectorStore
from rag.pipeline import RAGPipeline


# --- Documents to index ---
# Replace these with anything you want to query against.

DOCUMENTS = [
    """
    Python was created by Guido van Rossum and first released in 1991.
    It emphasizes code readability and uses significant indentation.
    Python supports multiple programming paradigms, including structured,
    object-oriented and functional programming.
    """,

    """
    The Global Interpreter Lock (GIL) is a mechanism in CPython that prevents
    multiple native threads from executing Python bytecodes simultaneously.
    This simplifies memory management but limits parallelism for CPU-bound tasks.
    To achieve true parallelism in Python, use multiprocessing instead of threading.
    """,

    """
    asyncio is Python's built-in library for writing concurrent code using
    the async/await syntax. It's based on an event loop that schedules coroutines.
    Unlike threads, coroutines explicitly yield control at await points.
    asyncio is ideal for I/O-bound tasks like network requests and file operations.
    """,

    """
    List comprehensions provide a concise way to create lists in Python.
    The syntax is: [expression for item in iterable if condition].
    They are generally faster than equivalent for loops because they're
    optimized at the C level in CPython.
    """,

    """
    Python's type hints were introduced in Python 3.5 via PEP 484.
    They don't affect runtime behavior but enable static analysis tools
    like mypy and pyright to catch type errors before running the code.
    Python 3.10 added union types using the | operator: str | None.
    """,
]


def build_llm():
    """Build the LLM callable using Anthropic's API."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic(api_key=api_key)

    def llm(prompt: str) -> str:
        message = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    return llm


def build_pipeline() -> RAGPipeline:
    embedder = CachedEmbedder(
        embedder=OpenAIEmbedder(),
        cache_path=".embeddings.cache.json",
    )
    retriever = Retriever(embedder=embedder, store=VectorStore())
    llm = build_llm()
    return RAGPipeline(retriever=retriever, llm=llm, top_k=3)


def main():
    print("Building pipeline and indexing documents...")
    pipeline = build_pipeline()

    metadata = [{"source": f"python-docs-snippet-{i}"} for i in range(len(DOCUMENTS))]
    indexed = pipeline.index(DOCUMENTS, metadata=metadata)

    print(f"Indexed {len(indexed)} documents → {pipeline.retriever.num_indexed} chunks\n")

    questions = [
        "What is the GIL and why does it matter?",
        "How does asyncio differ from threads?",
        "What are type hints used for?",
    ]

    for question in questions:
        print(f"Q: {question}")
        response = pipeline.query(question)
        print(f"A: {response.answer}")
        print(f"   (sources used: {[r.document.metadata.get('source') for r in response.sources]})")
        print()


if __name__ == "__main__":
    main()
