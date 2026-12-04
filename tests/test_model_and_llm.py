import json
from types import SimpleNamespace

from sklearn.metrics import f1_score

from jdclf.data import load_training_set
from jdclf.llm_baseline import classify_one, cost_usd, summarise
from jdclf.model import JDClassifier


def test_saved_model_still_meets_quality_bar():
    """Guards against a retrain or dependency bump quietly making the model worse."""
    _, test = load_training_set()
    model = JDClassifier.load()
    pred = model.pipeline.predict(test["description"])
    assert f1_score(test["label"], pred, average="macro") >= 0.88


def test_top_terms_are_sensible():
    terms = JDClassifier.load().top_terms(30)
    assert any("test" in t for t in terms["qa_test"])
    assert any(t in ("machine learning", "ml", "data science", "models") for t in terms["ai_ml"])


class FakeOpenAI:
    """Mimics the parts of openai.OpenAI that classify_one uses."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"label": reply})))],
            usage=SimpleNamespace(prompt_tokens=500, completion_tokens=8))


def test_llm_classify_parses_label():
    r = classify_one(FakeOpenAI(["qa_test"]), "Test cases and regression testing")
    assert r.label == "qa_test" and r.input_tokens == 500 and r.error is None


def test_llm_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr("jdclf.llm_baseline.time.sleep", lambda s: None)
    r = classify_one(FakeOpenAI([RuntimeError("rate limit")] * 3), "text", retries=3)
    assert r.label is None and "rate limit" in r.error


def test_llm_cost_and_failed_calls_count_as_wrong():
    assert abs(cost_usd(1_000_000, 1_000_000, "gpt-4o-mini") - 0.75) < 1e-9
    results = [classify_one(FakeOpenAI([l]), "x") for l in ["qa_test", "ai_ml"]]
    results.append(SimpleNamespace(label=None, input_tokens=0, output_tokens=0, seconds=0.0))
    s = summarise("t", ["qa_test", "ai_ml", "it_support"], results, "gpt-4o-mini")
    assert s["failed_calls"] == 1
    assert abs(s["accuracy"] - 2 / 3) < 1e-3
