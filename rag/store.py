"""
Vector store — storing and searching embeddings.

This is the "database" part of RAG. You put chunks in with their vectors,
and later ask "which chunks are most similar to this query vector?"

The search itself is cosine similarity: two vectors are similar if they
point in the same direction, regardless of magnitude. In practice, cosine
similarity between text embeddings tells you how semantically related
two pieces of text are.

I've implemented both a pure Python version (to show what's actually happening)
and a numpy version (what you'd use in production for speed).

For production at scale: use a proper vector database — Qdrant, Pinecone, pgvector.
The brute-force search here is O(n) and starts to hurt around 100k+ documents.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Document:
    text: str
    vector: list[float]
    metadata: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        dims = len(self.vector)
        return f"Document(id={self.id[:8]}..., dims={dims}, text={preview!r}...)"


@dataclass
class SearchResult:
    document: Document
    score: float
    rank: int

    def __repr__(self) -> str:
        preview = self.document.text[:60].replace("\n", " ")
        return f"SearchResult(rank={self.rank}, score={self.score:.4f}, text={preview!r}...)"


# --- Similarity functions ---

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Pure Python cosine similarity — spelled out so it's obvious what's happening.

    cos(θ) = (A · B) / (|A| * |B|)

    Two identical vectors → score 1.0
    Two perpendicular vectors → score 0.0
    Two opposite vectors → score -1.0

    For well-trained embeddings, semantically similar text clusters
    in the same region of the embedding space, so this works as a
    rough measure of semantic similarity.
    """
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0

    return dot / (mag_a * mag_b)


def cosine_similarity_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """
    Same thing, but with numpy. Faster for large vectors and batch operations.
    The formula is the same — numpy just does the loop in C.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# --- Vector store ---

class VectorStore:
    """
    In-memory vector store with brute-force cosine similarity search.

    Stores documents as a dict (id → Document) and searches by computing
    similarity between the query vector and every stored vector. Simple,
    correct, and fast enough for a few thousand documents.

    Persistence: saves/loads from a JSON file. Not efficient for large
    collections (vectors are big), but fine for prototyping and demos.
    """

    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}

    def add(self, doc: Document) -> None:
        """Add a document. If same id exists, it gets overwritten."""
        self._docs[doc.id] = doc

    def add_many(self, docs: list[Document]) -> None:
        for doc in docs:
            self.add(doc)

    def get(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def delete(self, doc_id: str) -> bool:
        if doc_id in self._docs:
            del self._docs[doc_id]
            return True
        return False

    def count(self) -> int:
        return len(self._docs)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[SearchResult]:
        """
        Brute-force search: compare query against every document.
        O(n * d) where n = number of docs, d = vector dimensions.

        For 1000 docs with 1536-dim vectors this takes ~10ms in Python.
        For 100k docs you want numpy (see search_numpy) or a real vector DB.
        """
        if not self._docs:
            return []

        scored = [
            (cosine_similarity(query_vector, doc.vector), doc)
            for doc in self._docs.values()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            SearchResult(document=doc, score=score, rank=i + 1)
            for i, (score, doc) in enumerate(scored[:top_k])
        ]

    def search_numpy(self, query_vector: list[float], top_k: int = 5) -> list[SearchResult]:
        """
        Vectorized search using numpy matrix operations.
        Same result as search(), roughly 10-50x faster for large collections.

        The trick: normalize all vectors once, then batch similarity is just
        a matrix-vector multiplication (one dot product per stored document, in C).
        """
        if not self._docs:
            return []

        docs = list(self._docs.values())
        # Stack all document vectors into a matrix: shape (n_docs, n_dims)
        matrix = np.array([doc.vector for doc in docs], dtype=np.float32)
        query = np.array(query_vector, dtype=np.float32)

        # Normalize rows and query vector
        row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        row_norms = np.where(row_norms == 0, 1.0, row_norms)  # avoid division by zero
        matrix_norm = matrix / row_norms

        query_norm = query / (np.linalg.norm(query) or 1.0)

        # Cosine similarity = dot product of normalized vectors
        similarities = matrix_norm @ query_norm  # shape: (n_docs,)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            SearchResult(
                document=docs[i],
                score=float(similarities[i]),
                rank=rank + 1,
            )
            for rank, i in enumerate(top_indices)
        ]

    def save(self, path: str | Path) -> None:
        """Persist to disk as JSON. Vectors are just float lists — JSON handles it fine."""
        path = Path(path)
        data = {
            "documents": [
                {
                    "id": doc.id,
                    "text": doc.text,
                    "vector": doc.vector,
                    "metadata": doc.metadata,
                }
                for doc in self._docs.values()
            ]
        }
        path.write_text(json.dumps(data, indent=2))

    def load(self, path: str | Path) -> None:
        """Load from a saved JSON file. Merges with existing docs (doesn't clear first)."""
        path = Path(path)
        data = json.loads(path.read_text())
        for entry in data["documents"]:
            doc = Document(
                id=entry["id"],
                text=entry["text"],
                vector=entry["vector"],
                metadata=entry.get("metadata", {}),
            )
            self._docs[doc.id] = doc

    @classmethod
    def from_file(cls, path: str | Path) -> "VectorStore":
        store = cls()
        store.load(path)
        return store
