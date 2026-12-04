"""The classifier: TF-IDF features into a logistic regression."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from jdclf.labels import DISPLAY_NAMES
from jdclf.text import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "jd_classifier.joblib"
MODEL_VERSION = "tfidf-logreg-v1"


def build_pipeline(C: float = 5.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),   # bigrams catch phrases like "test cases" and "service desk"
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
            max_features=40000,
        )),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


@dataclass
class Prediction:
    label: str
    display_name: str
    confidence: float
    probabilities: dict[str, float]


class JDClassifier:
    """Thin wrapper used by the API so it never touches sklearn directly."""

    def __init__(self, pipeline: Pipeline, version: str = MODEL_VERSION):
        self.pipeline = pipeline
        self.version = version
        self.classes = list(pipeline.classes_)

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "JDClassifier":
        bundle = joblib.load(path)
        return cls(bundle["pipeline"], bundle.get("version", MODEL_VERSION))

    def save(self, path: Path = MODEL_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "version": self.version}, path, compress=3)

    def predict(self, text: str) -> Prediction:
        probs = self.pipeline.predict_proba([clean_text(text)])[0]
        best = int(np.argmax(probs))
        label = self.classes[best]
        return Prediction(
            label=label,
            display_name=DISPLAY_NAMES[label],
            confidence=round(float(probs[best]), 4),
            probabilities={c: round(float(p), 4) for c, p in zip(self.classes, probs)},
        )

    def top_terms(self, n: int = 15) -> dict[str, list[str]]:
        """Highest-weighted n-grams per class, for explaining the model."""
        vocab = np.array(self.pipeline.named_steps["tfidf"].get_feature_names_out())
        coefs = self.pipeline.named_steps["clf"].coef_
        return {c: vocab[np.argsort(coefs[i])[::-1][:n]].tolist() for i, c in enumerate(self.classes)}
