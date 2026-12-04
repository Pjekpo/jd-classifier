import pytest
from fastapi.testclient import TestClient

from app import main
from app.logging_sink import SupabaseSink
from jdclf.labels import ROLE_FAMILIES

QA_AD = ("We are hiring a Junior QA Engineer to write and execute test cases, run regression "
         "testing, log defects in Jira and grow into test automation with Playwright and Postman.")
SUPPORT_AD = ("1st line IT support engineer for our service desk. Resolve tickets, set up laptops, "
              "manage Microsoft 365 accounts, Active Directory and Intune, and escalate to 2nd line.")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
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


def test_logs_to_supabase(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_test")
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

    def fake_post(url, json, headers, timeout):
        calls.append((url, json, headers))
        return FakeResponse()

    monkeypatch.setattr("app.logging_sink.httpx.post", fake_post)
    with TestClient(main.app) as c:
        body = c.post("/predict", json={"text": QA_AD, "title": "Junior QA", "source": "test"}).json()

    assert body["logged"] is True
    url, row, headers = calls[0]
    assert url == "https://example.supabase.co/rest/v1/jd_predictions"
    assert headers["apikey"] == "sb_secret_test"
    assert row["predicted_label"] == body["label"]
    assert row["title"] == "Junior QA" and row["source"] == "test"
    assert row["text_chars"] == len(QA_AD) and len(row["text_sha256"]) == 64
    assert row["input_text"] == QA_AD


def test_supabase_failure_does_not_break_prediction(monkeypatch):
    import httpx

    def failing_post(*args, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr("app.logging_sink.httpx.post", failing_post)
    sink = SupabaseSink("https://x.supabase.co", "k")
    assert sink.insert({"a": 1}) is False


def test_text_logging_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://x.supabase.co")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "k")
    monkeypatch.setenv("LOG_INPUT_TEXT", "false")
    sink = SupabaseSink.from_env()
    row = sink.build_row(text="abc", title=None, source=None, label="qa_test", confidence=0.9,
                         probabilities={}, model_version="v", latency_ms=1.0)
    assert row["input_text"] is None
