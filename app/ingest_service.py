from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from app.config import Config
from app.loaders import iter_supported_files, load_text
from app.indexer import build_embedding_index, save_embedding_index

cfg = Config()


def _maybe_unzip(input_path: Path) -> Path:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="rag_upload_"))
        with zipfile.ZipFile(str(input_path), "r") as z:
            z.extractall(str(tmp))
        return tmp
    return input_path


def ingest_to_artifacts(input_path: Path, clean: bool = True) -> dict:
    art_dir = Path(cfg.artifacts_dir)

    if clean and art_dir.exists():
        shutil.rmtree(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    work_path = _maybe_unzip(input_path)

    files = iter_supported_files(work_path)
    if not files:
        raise RuntimeError("No supported documents found.")

    # Build embedding index (NO THEMES)
    index_art, _ = build_embedding_index(
        input_path=str(work_path),
        chunk_size=cfg.chunk_size,
        overlap=cfg.overlap,
        doc_themes={},  # empty
    )

    save_embedding_index(index_art, str(art_dir))

    return {
        "files_processed": len(files),
        "chunks_indexed": len(index_art.chunks),
    }