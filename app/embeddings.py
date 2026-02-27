from __future__ import annotations
from typing import List
import numpy as np
from app.openai_client import get_client

EMBED_MODEL = "text-embedding-3-small"  # OpenAI embeddings model  [oai_citation:6‡platform.openai.com](https://platform.openai.com/docs/guides/embeddings/embedding-models%3B.class?utm_source=chatgpt.com)

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Returns a (n, d) float32 matrix of normalized embeddings.
    Normalizing makes cosine similarity = dot product.
    """
    client = get_client()
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)

    # Normalize vectors (important for cosine similarity)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / norms