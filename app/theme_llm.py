from __future__ import annotations
from typing import List
import json

from app.openai_client import get_client

THEME_MODEL = "gpt-4o-mini"

def themes_from_text(text: str, max_themes: int = 5) -> List[str]:
    client = get_client()
    excerpt = (text or "").strip()[:2500]

    prompt = f"""
Return ONLY a JSON array of 1 to {max_themes} themes for this document.
Rules:
- each theme <= 4 words
- be specific (e.g., "Resume / CV", "Medical policy", "Travel reimbursement")
- no extra text, only JSON array

DOCUMENT EXCERPT:
{excerpt}
"""

    resp = client.responses.create(model=THEME_MODEL, input=prompt)
    out = resp.output_text.strip()

    try:
        themes = json.loads(out)
        themes = [t.strip() for t in themes if isinstance(t, str) and t.strip()]
        return themes[:max_themes] or ["General"]
    except Exception:
        return ["General"]