from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
import json
import numpy as np

from app.chunking import chunk_text
from app.loaders import iter_supported_files, load_text
from app.embeddings import embed_texts

@dataclass
class EmbeddingIndex:
    embeddings: np.ndarray              # (N, D)
    chunks: List[str]                   # length N
    metas: List[Dict[str, Any]]         # length N

def build_embedding_index(
    input_path: str,
    chunk_size: int,
    overlap: int,
    doc_themes: Dict[str, List[str]],
    batch_size: int = 64,
) -> Tuple[EmbeddingIndex, Dict[str, str]]:
    """
    Build an OpenAI-embeddings index over chunks.

    Saves:
      - chunk texts
      - metadata per chunk (source, doc_id, chunk index, themes)
      - embeddings matrix for fast similarity search
    """
    p = Path(input_path).expanduser().resolve()
    files = iter_supported_files(p)

    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []
    doc_texts: Dict[str, str] = {}

    for f in files:
        doc_id, text = load_text(f)
        doc_texts[doc_id] = text

        parts = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, c in enumerate(parts):
            chunks.append(c)
            metas.append({
                "doc_id": doc_id,
                "source": str(f),
                "chunk_index": i,
                "themes": doc_themes.get(doc_id, []),
            })

    # Embed chunks in batches (important for speed)
    all_vecs: List[np.ndarray] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        vecs = embed_texts(batch)
        all_vecs.append(vecs)

    embeddings = np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float32)
    return EmbeddingIndex(embeddings=embeddings, chunks=chunks, metas=metas), doc_texts

def save_embedding_index(index: EmbeddingIndex, out_dir: str) -> None:
    """
    Persist index to disk:
      - embeddings.npy
      - chunks.jsonl (chunk + meta)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "embeddings.npy", index.embeddings)

    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for chunk, meta in zip(index.chunks, index.metas):
            f.write(json.dumps({"chunk": chunk, "meta": meta}, ensure_ascii=False) + "\n")

def load_embedding_index(dir_path: str) -> EmbeddingIndex:
    """
    Load index from disk.
    """
    d = Path(dir_path)
    embeddings = np.load(d / "embeddings.npy")

    chunks: List[str] = []
    metas: List[Dict[str, Any]] = []
    with open(d / "chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            chunks.append(row["chunk"])
            metas.append(row["meta"])

    return EmbeddingIndex(embeddings=embeddings, chunks=chunks, metas=metas)