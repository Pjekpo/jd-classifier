"""Integration tests against a real MongoDB server.

Skipped unless MONGODB_TEST_URI is set. CI runs them against a mongo:8
service container; locally:

    docker run -d -p 27017:27017 mongo:8
    MONGODB_TEST_URI=mongodb://localhost:27017 python -m pytest tests/test_mongo_integration.py
"""

import csv
import os

import pytest
from fastapi.testclient import TestClient
from pymongo import MongoClient
from pymongo.errors import WriteError

from app import main
from app.logging_sink import COLLECTION
from app.mongo_setup import setup
from app.monitor import daily_summary, export_labelled, live_accuracy
from tests.test_api import QA_AD, SUPPORT_AD

URI = os.getenv("MONGODB_TEST_URI")
pytestmark = pytest.mark.skipif(not URI, reason="MONGODB_TEST_URI not set")
TEST_DB = "jd_classifier_test"


@pytest.fixture
def db():
    client = MongoClient(URI, tz_aware=True)
    client.drop_database(TEST_DB)
    yield client[TEST_DB]
    client.drop_database(TEST_DB)
    client.close()


def test_setup_is_idempotent(db):
    first = setup(db)
    assert any("created collection" in s for s in first)
    assert {"created_at_desc", "label_created_at", "true_label"} <= set(db[COLLECTION].index_information())
    second = setup(db)
    assert second == [f"updated schema validation on '{COLLECTION}'"]


def test_validator_rejects_bad_documents(db):
    setup(db)
    with pytest.raises(WriteError, match="Document failed validation"):
        db[COLLECTION].insert_one({"predicted_label": "astronaut", "confidence": 3.0})


def test_api_logs_to_real_mongodb_and_monitoring_reads_it(db, monkeypatch, tmp_path):
    setup(db)
    monkeypatch.setenv("MONGODB_URI", URI)
    monkeypatch.setenv("MONGODB_DB", TEST_DB)
    with TestClient(main.app) as c:
        c.app.state.hits.clear()
        for text in (QA_AD, QA_AD, SUPPORT_AD):
            assert c.post("/predict", json={"text": text, "source": "test"}).json()["logged"] is True

    coll = db[COLLECTION]
    assert coll.count_documents({}) == 3  # passed the validator, so the shape is right

    summary = {r["label"]: r for r in daily_summary(coll)}
    assert summary["qa_test"]["predictions"] == 2
    assert summary["it_support"]["predictions"] == 1
    assert 0.5 < summary["qa_test"]["avg_confidence"] <= 1

    # Label two rows by hand: one right, one wrong.
    coll.update_one({"predicted_label": "qa_test"}, {"$set": {"true_label": "qa_test"}})
    coll.update_one({"predicted_label": "it_support"}, {"$set": {"true_label": "devops_cloud"}})
    [acc] = live_accuracy(coll)
    assert acc["labelled"] == 2 and acc["accuracy"] == 0.5

    out = tmp_path / "labelled.csv"
    assert export_labelled(coll, str(out)) == 2
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert {r["label"] for r in rows} == {"qa_test", "devops_cloud"}
    assert all(r["description"] for r in rows)
