from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from app.embeddings import embed_texts
from app.indexer import load_embedding_index, EmbeddingIndex
from app.openai_client import get_client

GEN_MODEL = "gpt-4o"


@dataclass
class RAGAnswer:
    query: str
    sources: List[str]
    response: str


class RAGEngine:
    """
    Pure OpenAI RAG:
      - Retrieval: OpenAI embeddings + cosine similarity
      - Generation: OpenAI Responses API grounded in retrieved chunks
      - Memory: optional chat history in prompt
    """

    def __init__(self, artifacts_dir: str):
        self.artifacts_dir = artifacts_dir
        self.index: EmbeddingIndex = load_embedding_index(artifacts_dir)

    def _search(self, query: str, top_k: int) -> List[int]:
        q = embed_texts([query])[0]      # (D,)
        X = self.index.embeddings        # (N, D)
        sims = np.dot(X, q)              # cosine similarity (vectors are normalized)
        order = np.argsort(-sims)[:top_k]
        return order.tolist()

    def answer(self, query: str, top_k: int = 6, history: Optional[List[dict]] = None) -> RAGAnswer:
        idxs = self._search(query=query, top_k=top_k)

        # Build context
        context_blocks = []
        sources = []
        seen = set()

        for n, i in enumerate(idxs, start=1):
            chunk = self.index.chunks[i]
            meta = self.index.metas[i]
            src = meta.get("source", "unknown")

            context_blocks.append(f"[{n}] SOURCE: {src}\n{chunk}")

            if src not in seen:
                sources.append(src)
                seen.add(src)

        context = "\n\n".join(context_blocks)

        # Build a compact history block for follow-ups
        history = history or []
        history_lines = []
        for m in history[-12:]:
            role = m.get("role", "user")
            content = (m.get("content", "") or "").strip()
            if content:
                history_lines.append(f"{role.upper()}: {content}")
        history_text = "\n".join(history_lines).strip()

        client = get_client()

        prompt = f"""
You are a helpful assistant.

Use ONLY the provided SOURCES to answer.
If the sources do not contain enough information, say:
"I don't know based on the provided documents."

If the user asks follow-up questions, use CHAT HISTORY to understand context,
but still ground the answer in SOURCES.

CHAT HISTORY (may be empty):
{history_text}

USER QUERY:
{query}

SOURCES:
{context}

Return format:
Query: <user query>
Source: <list sources used>
Response: <final answer, concise, cite sources like [1], [2]>
"""

        resp = client.responses.create(model=GEN_MODEL, input=prompt)
        text = resp.output_text.strip()

        return RAGAnswer(query=query, sources=sources[:8], response=text)