"""
Embedders — turning text into vectors.

An embedding is just a list of floats. Semantically similar texts end up
with similar vectors (small cosine distance). That's the whole magic.

Three implementations here:

1. OpenAIEmbedder: calls text-embedding-3-small. Requires OPENAI_API_KEY.
2. CachedEmbedder: wraps any embedder with a disk cache. Avoids re-calling
   the API for text you've already embedded — important because embedding
   can cost money and adds latency.
3. FakeEmbedder: deterministic random vectors based on text hash.
   No API needed. Use for tests and local development.

The Protocol at the top defines the interface all embedders must satisfy.
Type-checking tools will catch if you implement it wrong.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx


@runtime_checkable
class Embedder(Protocol):
    """Interface for all embedders."""

    def embed(self, text: str) -> list[float]:
        """Embed a single text. Returns a list of floats."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts in one call. More efficient than calling embed()
        in a loop because you pay fewer API roundtrips.
        """
        ...


class OpenAIEmbedder:
    """
    Embeds text using OpenAI's embedding API.

    text-embedding-3-small:  1536 dimensions, ~$0.02 per million tokens
    text-embedding-3-large:  3072 dimensions, ~$0.13 per million tokens
    text-embedding-ada-002:  1536 dimensions, older model (still fine)

    small is usually good enough. Go large only if you're seeing retrieval
    quality issues and have ruled out chunking as the cause.
    """

    API_URL = "https://api.openai.com/v1/embeddings"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-3-small",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model

        if not self.api_key:
            raise ValueError(
                "No API key provided. Set OPENAI_API_KEY env var or pass api_key= explicitly."
            )

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        OpenAI allows up to 2048 inputs per request.
        Batching is more efficient than one request per text.
        """
        if not texts:
            return []

        # Clean up texts — newlines degrade embedding quality (per OpenAI docs)
        cleaned = [t.replace("\n", " ").strip() for t in texts]

        response = httpx.post(
            self.API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"input": cleaned, "model": self.model},
            timeout=30.0,
        )
        response.raise_for_status()

        data = response.json()
        # API returns embeddings sorted by index, but let's not assume
        embeddings = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in embeddings]


class CachedEmbedder:
    """
    Wraps any embedder with a disk cache.

    Cache key = SHA-256(model_name + text). If the key is in the cache,
    return the stored vector. If not, call the wrapped embedder and save.

    Cache is stored as a JSON file (good enough for prototyping).
    For production you'd use Redis or SQLite.

    The cache is loaded into memory on init and flushed to disk after
    each batch. Not safe for concurrent writes but fine for single-process use.
    """

    def __init__(self, embedder: Embedder, cache_path: str | Path = ".embeddings.cache.json") -> None:
        self._embedder = embedder
        self._cache_path = Path(cache_path)
        self._cache: dict[str, list[float]] = self._load_cache()

    def _cache_key(self, text: str) -> str:
        model = getattr(self._embedder, "model", "unknown")
        content = f"{model}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache_path.exists():
            try:
                return json.loads(self._cache_path.read_text())
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_cache(self) -> None:
        self._cache_path.write_text(json.dumps(self._cache))

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            new_vectors = self._embedder.embed_batch(uncached_texts)
            for i, (idx, text) in enumerate(zip(uncached_indices, uncached_texts)):
                vector = new_vectors[i]
                results[idx] = vector
                self._cache[self._cache_key(text)] = vector
            self._save_cache()

        return [r for r in results if r is not None]

    @property
    def cache_size(self) -> int:
        return len(self._cache)


class FakeEmbedder:
    """
    Deterministic fake embedder for testing and local development.

    Generates vectors from a seeded random number generator based on
    the text's hash. Same text always produces the same vector.
    Semantically similar texts will NOT have similar vectors — this is
    purely for testing pipeline logic, not retrieval quality.

    dims: vector dimension (1536 matches text-embedding-3-small)
    """

    def __init__(self, dims: int = 16) -> None:
        self.dims = dims
        self.model = f"fake-{dims}d"

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        results = []
        for text in texts:
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)
            rng = random.Random(seed)
            vector = [rng.gauss(0, 1) for _ in range(self.dims)]
            # Normalize to unit length (real embeddings are usually normalized)
            magnitude = sum(x * x for x in vector) ** 0.5
            if magnitude > 0:
                vector = [x / magnitude for x in vector]
            results.append(vector)
        return results
