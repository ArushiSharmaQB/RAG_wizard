from __future__ import annotations

from typing import Dict, List

# Simple in-memory session store.
# NOTE: resets when server restarts (intentionally lightweight).
_SESSION: Dict[str, List[dict]] = {}

# Keep only last N messages so prompts don't explode
MAX_TURNS = 12


def get_history(session_id: str) -> List[dict]:
    return _SESSION.get(session_id, [])


def append_turn(session_id: str, role: str, content: str) -> None:
    if session_id not in _SESSION:
        _SESSION[session_id] = []
    _SESSION[session_id].append({"role": role, "content": content})

    # trim
    if len(_SESSION[session_id]) > MAX_TURNS:
        _SESSION[session_id] = _SESSION[session_id][-MAX_TURNS:]


def reset_session(session_id: str) -> None:
    _SESSION[session_id] = []