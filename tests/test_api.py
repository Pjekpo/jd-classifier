import pytest
from fastapi.testclient import TestClient

from app import main
import mongomock
from pymongo.errors import AutoReconnect

from app.logging_sink import MongoSink
from jdclf.labels import ROLE_FAMILIES

QA_AD = ("We are hiring a Junior QA Engineer to write and execute test cases, run regression "
         "testing, log defects in Jira and grow into test automation with Playwright and Postman.")
SUPPORT_AD = ("1st line IT support engineer for our service desk. Resolve tickets, set up laptops, "
              "manage Microsoft 365 accounts, Active Directory and Intune, and escalate to 2nd line.")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"]
    assert body["logging"] is False


def test_predict_returns_a_valid_distribution(client):
    body = client.post("/predict", json={"text": QA_AD}).json()
    assert body["label"] == "qa_test"
    assert set(body["probabilities"]) == set(ROLE_FAMILIES)
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["confidence"] == max(body["probabilities"].values())
    assert body["logged"] is False


def test_predict_it_support(client):
    assert client.post("/predict", json={"text": SUPPORT_AD}).json()["label"] == "it_support"


def test_rejects_short_text(client):
    assert client.post("/predict", json={"text": "too short"}).status_code == 422


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Job Description Classifier" in r.text


def test_rate_limit(client):
    client.app.state.hits.clear()
    codes = [client.post("/predict", json={"text": QA_AD}).status_code
             for _ in range(main.RATE_LIMIT_PER_MINUTE + 1)]
    assert codes[-1] == 429 and codes[0] == 200
    client.app.state.hits.clear()


def test_logs_prediction_to_mongodb(monkeypatch):
    mongo = mongomock.MongoClient(tz_aware=True)
    monkeypatch.setattr(MongoSink, "from_env", classmethod(lambda cls: MongoSink(client=mongo)))
    with TestClient(main.app) as c:
        assert c.get("/health").json()["logging"] is True
        body = c.post("/predict", json={"text": QA_AD, "title": "Junior QA", "source": "test"}).json()

    assert body["logged"] is True
    doc = mongo["jd_classifier"]["predictions"].find_one()
    assert doc["predicted_label"] == body["label"] == "qa_test"
    assert doc["probabilities"] == body["probabilities"]
    assert doc["title"] == "Junior QA" and doc["source"] == "test"
    assert doc["text_chars"] == len(QA_AD) and len(doc["text_sha256"]) == 64
    assert doc["input_text"] == QA_AD and doc["true_label"] is None
    assert doc["created_at"].tzinfo is not None


def test_mongodb_failure_does_not_break_prediction(monkeypatch):
    class DownCollection:
        def insert_one(self, doc):
            raise AutoReconnect("cluster unreachable")

    sink = MongoSink(client=mongomock.MongoClient())
    sink.collection = DownCollection()
    assert sink.insert({"a": 1}) is False

    monkeypatch.setattr(MongoSink, "from_env", classmethod(lambda cls: sink))
    with TestClient(main.app) as c:
        r = c.post("/predict", json={"text": SUPPORT_AD})
    assert r.status_code == 200 and r.json()["label"] == "it_support"


def test_no_uri_means_no_logging(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    assert MongoSink.from_env() is None


@pytest.mark.parametrize("uri", ["http://example.com", "mongodb://localhost:notaport"])
def test_bad_uri_disables_logging_instead_of_crashing(monkeypatch, uri):
    monkeypatch.setenv("MONGODB_URI", uri)
    assert MongoSink.from_env() is None


def test_text_logging_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
    monkeypatch.setenv("LOG_INPUT_TEXT", "false")
    sink = MongoSink.from_env()
    row = sink.build_row(text="abc", title=None, source=None, label="qa_test", confidence=0.9,
                         probabilities={}, model_version="v", latency_ms=1.0)
    assert row["input_text"] is None and row["text_chars"] == 3
    sink.close()
