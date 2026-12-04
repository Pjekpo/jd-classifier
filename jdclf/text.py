"""Text cleaning shared by training, the API and the LLM benchmark."""

from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MARKUP = re.compile(r"[*_#`>|]+")
_SPACE = re.compile(r"\s+")

MAX_CHARS = 8000


def clean_text(text: str) -> str:
    """Normalise a raw job description.

    Removes URLs, email addresses and markdown symbols, collapses whitespace
    and caps the length. Lower-casing and tokenising are left to the
    vectoriser so the cleaned text stays readable.
    """
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", "\n")
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MARKUP.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    return text[:MAX_CHARS]
