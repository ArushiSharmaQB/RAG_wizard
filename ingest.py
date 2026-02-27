from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from app.config import Config
from app.loaders import iter_supported_files, load_text

# OpenAI theme extraction (you created app/theme_llm.py)
from app.theme_llm import themes_from_text

# Embeddings index builder (your updated indexer)
# IMPORTANT: these names must match your app/indexer.py
from app.indexer import build_embedding_index, save_embedding_index


def maybe_unzip(input_path: Path) -> Path:
    """
    If input is a .zip file, extract it into a temp folder and return that folder.
    Otherwise return original path.
    """
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="rag_docs_"))
        with zipfile.ZipFile(str(input_path), "r") as z:
            z.extractall(str(tmp))
        print(f"✅ Extracted zip to: {tmp}")
        return tmp
    return input_path


def main() -> None:
    cfg = Config()

    parser = argparse.ArgumentParser(
        description="Ingest docs -> OpenAI Themes + OpenAI Embeddings Index (Proper RAG)"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a file/folder/zip containing documents",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete old artifacts first",
    )
    parser.add_argument(
        "--max_themes",
        type=int,
        default=5,
        help="Max themes per document (each theme <= 4 words)",
    )

    args = parser.parse_args()

    # ----- Paths -----
    art_dir = Path(cfg.artifacts_dir)
    themes_path = art_dir / "themes.json"

    if args.clean and art_dir.exists():
        shutil.rmtree(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input).expanduser().resolve()
    work_path = maybe_unzip(input_path)

    # ----- Find supported files -----
    files = iter_supported_files(work_path)
    if not files:
        raise SystemExit(
            "❌ No supported docs found. Supported: pdf, docx, pptx, xlsx/xlsm, csv, txt, md, zip"
        )

    print(f"📄 Found {len(files)} supported file(s). Extracting text...")

    # ----- Load full document texts (for theme extraction) -----
    doc_texts: dict[str, str] = {}
    for f in files:
        doc_id, text = load_text(f)
        doc_texts[doc_id] = text

    # ----- Theme extraction using OpenAI -----
    # doc_themes: {doc_id -> [theme1, theme2, ...]}
    # themes_list: [{"name": theme, "keywords": []}, ...]  (UI expects this structure)
    print("🎯 Detecting themes using OpenAI...")
    doc_themes: dict[str, list[str]] = {}
    all_theme_names: dict[str, bool] = {}

    for doc_id, text in doc_texts.items():
        t = themes_from_text(text, max_themes=args.max_themes)

        # Guarantee at least one theme
        if not t:
            t = ["General"]

        # Enforce <= 4 words per theme (just in case)
        t = [" ".join(x.split()[:4]) for x in t]

        doc_themes[doc_id] = t
        for x in t:
            all_theme_names[x] = True

    themes_list = [{"name": name, "keywords": []} for name in all_theme_names.keys()]

    # Save themes.json (UI reads this)
    themes_path.write_text(
        json.dumps({"themes": themes_list, "doc_themes": doc_themes}, indent=2),
        encoding="utf-8",
    )
    print(f"✅ Saved themes: {themes_path}")

    # ----- Build embedding index using OpenAI embeddings -----
    # This attaches themes to each chunk via doc_themes mapping
    print("🧠 Building OpenAI embeddings index (this may take time for many docs)...")
    index_art, _ = build_embedding_index(
        input_path=str(work_path),
        chunk_size=cfg.chunk_size,
        overlap=cfg.overlap,
        doc_themes=doc_themes,
    )

    # Save index artifacts
    save_embedding_index(index_art, str(art_dir))

    print("\n✅ Ingestion complete")
    print(f" - Files processed : {len(files)}")
    print(f" - Chunks indexed  : {len(index_art.chunks)}")
    print(f" - Themes found    : {len(themes_list)}")
    print(f" - Saved artifacts : {art_dir}")
    print("   (embeddings.npy, chunks.jsonl, themes.json)")

    if work_path != input_path:
        print(f"\nNote: extracted zip folder is at: {work_path}")
        print("You may delete it after indexing if you want.")


if __name__ == "__main__":
    main()