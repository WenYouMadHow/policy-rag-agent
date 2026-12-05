"""Embeddings via local Ollama (bge-m3, 1024 dimensions, normalized).

Ingestion and search must use the same model, or query vectors will not be
comparable with chunk vectors.
"""

from __future__ import annotations

import json
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL
EMBED_MODEL = "bge-m3"
EMBED_DIM = 1024  # must match chunks.embedding vector(1024)
BATCH_SIZE = 16


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts through Ollama. Raises if the model returns the wrong shape."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        payload = json.dumps({"model": EMBED_MODEL, "input": batch}).encode("utf-8")
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            embeddings = json.load(response)["embeddings"]
        if len(embeddings) != len(batch):
            raise RuntimeError(f"Ollama returned {len(embeddings)} embeddings for {len(batch)} inputs")
        for vector in embeddings:
            if len(vector) != EMBED_DIM:
                raise RuntimeError(f"expected {EMBED_DIM} dimensions, got {len(vector)}")
        vectors.extend(embeddings)
    return vectors


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vector) + "]"
