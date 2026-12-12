"""One-time setup for the predictions collection: schema validation and indexes.

    export MONGODB_URI="mongodb+srv://..."
    python -m app.mongo_setup

Safe to run again: it updates the validator and skips indexes that exist.
The API runs the same setup on start-up, so on a fresh database this command
is optional. Run it by hand to change the validator on an existing collection:
that needs a user with the dbAdmin role, while the API's own user only needs
readWrite.
"""

from __future__ import annotations

import os

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import CollectionInvalid, OperationFailure

from app.logging_sink import COLLECTION, DEFAULT_DB
from jdclf.labels import ROLE_FAMILIES

PREDICTION_SCHEMA = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["created_at", "model_version", "predicted_label", "confidence",
                     "probabilities", "text_chars", "text_sha256"],
        "properties": {
            "created_at": {"bsonType": "date"},
            "model_version": {"bsonType": "string"},
            "predicted_label": {"enum": ROLE_FAMILIES},
            "confidence": {"bsonType": "double", "minimum": 0, "maximum": 1},
            "probabilities": {"bsonType": "object"},
            "title": {"bsonType": ["string", "null"], "maxLength": 200},
            "source": {"bsonType": ["string", "null"], "maxLength": 100},
            "text_chars": {"bsonType": "int", "minimum": 0},
            "text_sha256": {"bsonType": "string", "minLength": 64, "maxLength": 64},
            "input_text": {"bsonType": ["string", "null"]},
            "latency_ms": {"bsonType": ["double", "int", "null"]},
            "true_label": {"enum": [*ROLE_FAMILIES, None]},
        },
    }
}

INDEXES = [
    ([("created_at", DESCENDING)], "created_at_desc"),
    ([("predicted_label", ASCENDING), ("created_at", DESCENDING)], "label_created_at"),
    ([("true_label", ASCENDING)], "true_label"),
]


def setup(db: Database) -> list[str]:
    """Create or update the collection's validator and indexes. Returns what it did."""
    done = []
    try:
        db.create_collection(COLLECTION, validator=PREDICTION_SCHEMA,
                             validationLevel="strict", validationAction="error")
        done.append(f"created collection '{COLLECTION}' with schema validation")
    except CollectionInvalid:  # already exists: refresh the validator
        try:
            db.command("collMod", COLLECTION, validator=PREDICTION_SCHEMA,
                       validationLevel="strict", validationAction="error")
            done.append(f"updated schema validation on '{COLLECTION}'")
        except OperationFailure as exc:
            if exc.code != 13:  # 13 = Unauthorized: a readWrite user cannot run collMod
                raise
            done.append("kept the existing schema validation (updating it needs dbAdmin)")
    existing = set(db[COLLECTION].index_information())
    for keys, name in INDEXES:
        if name not in existing:
            db[COLLECTION].create_index(keys, name=name)
            done.append(f"created index {name}")
    return done


def main() -> None:
    client = MongoClient(os.environ["MONGODB_URI"], serverSelectionTimeoutMS=10000)
    db = client[os.getenv("MONGODB_DB", DEFAULT_DB)]
    for line in setup(db):
        print(line)
    print(f"Ready: {db.name}.{COLLECTION}")


if __name__ == "__main__":
    main()
