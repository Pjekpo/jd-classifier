"""Log each prediction to Supabase (Postgres) through its REST API.

Logging is best-effort: if Supabase is not configured or the insert fails,
the prediction is still returned to the caller and the error is logged.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass

import httpx

log = logging.getLogger("jd-classifier.supabase")
TABLE = "jd_predictions"


@dataclass
class SupabaseSink:
    url: str
    key: str
    store_text: bool = True
    timeout: float = 5.0

    @classmethod
    def from_env(cls) -> "SupabaseSink | None":
        url = os.getenv("SUPABASE_URL", "").rstrip("/")
        key = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        if not url or not key:
            return None
        store_text = os.getenv("LOG_INPUT_TEXT", "true").lower() in ("1", "true", "yes")
        return cls(url, key, store_text)

    def build_row(self, *, text: str, title: str | None, source: str | None, label: str,
                  confidence: float, probabilities: dict[str, float], model_version: str,
                  latency_ms: float) -> dict:
        return {
            "model_version": model_version,
            "predicted_label": label,
            "confidence": confidence,
            "probabilities": probabilities,
            "title": title,
            "source": source,
            "text_chars": len(text),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "input_text": text if self.store_text else None,
            "latency_ms": round(latency_ms, 2),
        }

    def insert(self, row: dict) -> bool:
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
        }
        try:
            resp = httpx.post(f"{self.url}/rest/v1/{TABLE}", json=row, headers=headers,
                              timeout=self.timeout)
            resp.raise_for_status()
            return True
        except httpx.HTTPError as exc:
            log.warning("Supabase insert failed: %s", exc)
            return False
