from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

@dataclass
class ThemeResult:
    themes: List[dict]
    doc_themes: Dict[str, List[str]]

def extract_themes(
    doc_texts: Dict[str, str],
    n_topics: int = 6,
    top_words: int = 8,
    min_theme_score: float = 0.20,
) -> ThemeResult:
    """
    Extract themes from documents using NMF topic modeling.

    Steps:
    1) TF-IDF over documents (document-level)
    2) Fit NMF to find latent topics
    3) Each topic -> top keywords -> theme name
    4) Assign each document 1..k themes based on topic weights
    """
    doc_ids = list(doc_texts.keys())
    texts = [doc_texts[d] or "" for d in doc_ids]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=60000)
    X = vectorizer.fit_transform(texts)

    n_docs = X.shape[0]
    n_features = X.shape[1]

    # If not enough data for NMF, fallback to single theme
    if n_docs < 2 or n_features < 2:
        return ThemeResult(
            themes=[{"name": "General", "keywords": []}],
            doc_themes={doc_id: ["General"] for doc_id in doc_ids},
        )

    safe_topics = min(n_topics, n_docs, n_features)

    nmf = NMF(
        n_components=safe_topics,
        random_state=42,
        init="nndsvda",
        max_iter=400,
    )
    W = nmf.fit_transform(X)      # document-topic weights
    H = nmf.components_           # topic-word weights

    vocab = np.array(vectorizer.get_feature_names_out())

    themes: List[dict] = []
    for k in range(H.shape[0]):
        top_idx = np.argsort(H[k])[::-1][:top_words]
        keywords = vocab[top_idx].tolist()
        name = " / ".join(keywords[:3]) if keywords else f"Theme {k+1}"
        themes.append({"name": name, "keywords": keywords})

    doc_themes: Dict[str, List[str]] = {}
    for i, doc_id in enumerate(doc_ids):
        scores = W[i]
        s = scores.sum()
        probs = scores / s if s > 0 else scores
        picked = [themes[j]["name"] for j in range(len(themes)) if probs[j] >= min_theme_score]
        if not picked:
            picked = [themes[int(probs.argmax())]["name"]] if themes else ["General"]
        doc_themes[doc_id] = picked

    return ThemeResult(themes=themes, doc_themes=doc_themes)
