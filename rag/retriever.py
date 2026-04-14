"""
Retriever — the bridge between documents and the vector store.

Takes raw documents, chunks them, embeds the chunks, and stores them.
At query time, embeds the query and retrieves the most similar chunks.

This is the core of RAG. Everything else (chunking strategy, embedding model,
vector store backend) is pluggable — the retriever just wires them together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .chunker import Chunk, chunk_by_paragraph
from .embedder import Embedder
from .store import Document, SearchResult, VectorStore


ChunkerFn = Callable[[str], list[Chunk]]


@dataclass
class IndexedDocument:
    """Tracks the original document alongside its chunks."""
    source: str
    num_chunks: int
    metadata: dict


class Retriever:
    """
    Indexes documents and retrieves relevant chunks for a query.

    Usage:
        retriever = Retriever(embedder=FakeEmbedder(), store=VectorStore())
        retriever.index(["doc1 text...", "doc2 text..."])
        results = retriever.retrieve("my question", top_k=5)
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore | None = None,
        chunker: ChunkerFn | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store or VectorStore()
        self.chunker = chunker or chunk_by_paragraph
        self._indexed: list[IndexedDocument] = []

    def index(
        self,
        documents: list[str],
        metadata: list[dict] | None = None,
        batch_size: int = 32,
    ) -> list[IndexedDocument]:
        """
        Chunk, embed, and store a list of documents.

        metadata: optional list of dicts (one per document) to attach to chunks.
                  Useful for tracking source filename, page number, etc.
        batch_size: how many chunks to embed in one API call. Larger = fewer
                    roundtrips but bigger payloads.
        """
        if metadata is None:
            metadata = [{} for _ in documents]

        if len(metadata) != len(documents):
            raise ValueError("metadata list must have same length as documents")

        all_chunks: list[Chunk] = []
        chunk_metadata: list[dict] = []

        for i, (doc_text, doc_meta) in enumerate(zip(documents, metadata)):
            chunks = self.chunker(doc_text)
            for chunk in chunks:
                all_chunks.append(chunk)
                chunk_metadata.append({
                    **doc_meta,
                    "_doc_index": i,
                    "_chunk_index": chunk.index,
                })

        if not all_chunks:
            return []

        # Embed in batches to avoid huge single API calls
        texts = [c.text for c in all_chunks]
        vectors = self._embed_batched(texts, batch_size)

        indexed_docs = []
        doc_chunk_counts: dict[int, int] = {}

        for chunk, vector, meta in zip(all_chunks, vectors, chunk_metadata):
            doc = Document(text=chunk.text, vector=vector, metadata=meta)
            self.store.add(doc)
            doc_idx = meta["_doc_index"]
            doc_chunk_counts[doc_idx] = doc_chunk_counts.get(doc_idx, 0) + 1

        for i, (doc_text, doc_meta) in enumerate(zip(documents, metadata)):
            entry = IndexedDocument(
                source=doc_meta.get("source", f"doc_{i}"),
                num_chunks=doc_chunk_counts.get(i, 0),
                metadata=doc_meta,
            )
            indexed_docs.append(entry)
            self._indexed.append(entry)

        return indexed_docs

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """
        Embed the query and return the top_k most similar chunks.

        The returned SearchResult objects contain the chunk text, similarity
        score, and any metadata attached during indexing.
        """
        query_vector = self.embedder.embed(query)
        return self.store.search_numpy(query_vector, top_k=top_k)

    def _embed_batched(self, texts: list[str], batch_size: int) -> list[list[float]]:
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            vectors.extend(self.embedder.embed_batch(batch))
        return vectors

    @property
    def num_indexed(self) -> int:
        return self.store.count()
