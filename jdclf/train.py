"""Train, evaluate and save the classifier.

    python -m jdclf.train

Picks C by 5-fold cross-validation on the training split only, then reports
on the held-out test split and on the UK check set (if the private file is
present). Writes models/jd_classifier.joblib and reports/metrics.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from jdclf.data import load_training_set, load_uk_check
from jdclf.labels import DISPLAY_NAMES, ROLE_FAMILIES
from jdclf.model import JDClassifier, MODEL_VERSION, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
C_GRID = [0.5, 1, 2, 5, 10, 20]


def evaluate(y_true, y_pred) -> dict:
    report = classification_report(y_true, y_pred, labels=ROLE_FAMILIES,
                                   output_dict=True, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=ROLE_FAMILIES,
                                   zero_division=0), 4),
        "per_class": {c: {k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                      for c in ROLE_FAMILIES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ROLE_FAMILIES).tolist(),
    }


def plot_confusion(cm, title: str, path: Path) -> None:
    labels = [DISPLAY_NAMES[c] for c in ROLE_FAMILIES]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(np.asarray(cm), display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False,
                                                           xticks_rotation=35)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def train_and_evaluate(save: bool = True) -> dict:
    train, test = load_training_set()
    X_train, y_train = train["description"], train["label"]
    X_test, y_test = test["description"], test["label"]

    search = GridSearchCV(build_pipeline(), {"clf__C": C_GRID}, scoring="f1_macro",
                          cv=StratifiedKFold(5, shuffle=True, random_state=42), n_jobs=-1)
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0
    model = JDClassifier(search.best_estimator_, MODEL_VERSION)

    t0 = time.perf_counter()
    y_pred = model.pipeline.predict(X_test)
    ms_per_doc = (time.perf_counter() - t0) / len(X_test) * 1000

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    metrics = {
        "model_version": MODEL_VERSION,
        "train_rows": len(train),
        "best_C": search.best_params_["clf__C"],
        "cv_macro_f1": round(search.best_score_, 4),
        "cv_results": {str(c): round(s, 4) for c, s in
                       zip(C_GRID, search.cv_results_["mean_test_score"])},
        "grid_search_seconds": round(fit_seconds, 1),
        "inference_ms_per_doc": round(ms_per_doc, 3),
        "test": evaluate(y_test, y_pred),
        "majority_baseline_test": evaluate(y_test, baseline.predict(X_test)),
    }

    uk = load_uk_check()
    if uk is not None:
        uk_pred = model.pipeline.predict(uk["description"])
        metrics["uk_check"] = evaluate(uk["label"], uk_pred)
        metrics["uk_check"]["rows"] = [
            {"id": i, "title": t, "label": l, "predicted": p}
            for i, t, l, p in zip(uk["id"], uk["title"], uk["label"], uk_pred)]

    if save:
        REPORTS.mkdir(exist_ok=True)
        model.save()
        plot_confusion(metrics["test"]["confusion_matrix"],
                       f"Held-out test set (n={len(y_test)})", REPORTS / "confusion_matrix_test.png")
        if "uk_check" in metrics:
            plot_confusion(metrics["uk_check"]["confusion_matrix"],
                           f"UK check set (n={len(uk)})", REPORTS / "confusion_matrix_uk.png")
        (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    m = train_and_evaluate()
    print(f"best C={m['best_C']}  CV macro-F1={m['cv_macro_f1']}")
    print(f"test: accuracy={m['test']['accuracy']}  macro-F1={m['test']['macro_f1']}  "
          f"(majority baseline accuracy={m['majority_baseline_test']['accuracy']})")
    if "uk_check" in m:
        print(f"UK check: accuracy={m['uk_check']['accuracy']}  macro-F1={m['uk_check']['macro_f1']}")


if __name__ == "__main__":
    main()
