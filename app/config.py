from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    # Where to store built artifacts (index + themes)
    artifacts_dir: str = "artifacts"

    # Chunking parameters (characters)
    chunk_size: int = 900
    overlap: int = 150

    # Retrieval parameters
    default_top_k: int = 6

    # Theme extraction parameters
    default_n_topics: int = 6
    theme_keywords: int = 8
