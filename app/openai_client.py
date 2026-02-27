from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Always load the .env from the PROJECT ROOT (folder containing ingest.py)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY env var. Put it in .env or export it.")
    return OpenAI(api_key=api_key)