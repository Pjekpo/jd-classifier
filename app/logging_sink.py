"""Log each prediction to MongoDB (Atlas in production).

Logging is best-effort: if MongoDB is not configured, unreachable or rejects
the write, the prediction is still returned to the caller and the error is
logged.
"""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone

from pymongo import MongoClient
from pymongo.errors import PyMongoError

log = logging.getLogger("jd-classifier.mongo")

DEFAULT_DB = "jd_classifier"
COLLECTION = "predictions"


class MongoSink:
    def __init__(self, uri: str | None = None, db_name: str = DEFAULT_DB, store_text: bool = True,
                 client: MongoClient | None = None):
        # Short timeouts: a slow or unreachable database must not tie up the API.
        self._client = client or MongoClient(uri, serverSelectionTimeoutMS=3000,
                                             connectTimeoutMS=3000, appname="jd-classifier",
                                             tz_aware=True)
        self.collection = self._client[db_name][COLLECTION]
        self.store_text = store_text

    @classmethod
    def from_env(cls) -> "MongoSink | None":
        uri = os.getenv("MONGODB_URI", "").strip()
        if not uri:
            return None
        store_text = os.getenv("LOG_INPUT_TEXT", "true").lower() in ("1", "true", "yes")
        try:
            return cls(uri, os.getenv("MONGODB_DB", DEFAULT_DB), store_text)
        except (PyMongoError, ValueError) as exc:  # bad URI or port, or DNS failure for mongodb+srv://
            log.error("MongoDB logging disabled, could not configure the client: %s", exc)
            return None

    def build_row(self, *, text: str, title: str | None, source: str | None, label: str,
                  confidence: float, probabilities: dict[str, float], model_version: str,
                  latency_ms: float) -> dict:
        return {
            "created_at": datetime.now(timezone.utc),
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
            # Filled in by hand later; turns the log into new labelled training data.
            "true_label": None,
        }

    def insert(self, row: dict) -> bool:
        try:
            self.collection.insert_one(dict(row))  # copy: insert_one adds _id in place
            return True
        except PyMongoError as exc:
            log.warning("MongoDB insert failed: %s", exc)
            return False

    def ensure_collection(self) -> list[str]:
        """Create the collection with its validator and indexes if they are missing.

        Called once at start-up. Best-effort like everything else here: a failure
        is logged and the API carries on without it.
        """
        from app.mongo_setup import setup  # local import: mongo_setup imports this module
        try:
            done = setup(self.collection.database)
            log.info("MongoDB collection ready: %s", "; ".join(done) or "nothing to change")
            return done
        except Exception as exc:  # noqa: BLE001 - never stop the API over logging
            log.warning("MongoDB setup skipped: %s", exc)
            return []

    def close(self) -> None:
        self._client.close()
