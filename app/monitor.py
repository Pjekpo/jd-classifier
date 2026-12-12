"""Monitor the live model from its prediction log.

    export MONGODB_URI="mongodb+srv://..."
    python -m app.monitor                        # last 30 days
    python -m app.monitor --days 7
    python -m app.monitor --export labelled.csv  # rows you have labelled, for retraining

Shows daily volume, label mix and confidence per model version (to spot
drift), and live accuracy on rows where you have set `true_label`.
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime, timedelta, timezone

from pymongo import MongoClient
from pymongo.collection import Collection

from app.logging_sink import COLLECTION, DEFAULT_DB

LOW_CONFIDENCE = 0.5


def daily_summary(coll: Collection, days: int = 30) -> list[dict]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    pipeline = [
        {"$match": {"created_at": {"$gte": since}}},
        {"$group": {
            "_id": {"day": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}},
                    "model_version": "$model_version", "label": "$predicted_label"},
            "predictions": {"$sum": 1},
            "avg_confidence": {"$avg": "$confidence"},
            "low_confidence": {"$sum": {"$cond": [{"$lt": ["$confidence", LOW_CONFIDENCE]}, 1, 0]}},
        }},
        {"$sort": {"_id.day": -1, "predictions": -1}},
    ]
    return [{**r["_id"], "predictions": r["predictions"],
             "avg_confidence": round(r["avg_confidence"], 3), "low_confidence": r["low_confidence"]}
            for r in coll.aggregate(pipeline)]


def live_accuracy(coll: Collection) -> list[dict]:
    pipeline = [
        {"$match": {"true_label": {"$ne": None}}},
        {"$group": {"_id": "$model_version", "labelled": {"$sum": 1},
                    "correct": {"$sum": {"$cond": [{"$eq": ["$predicted_label", "$true_label"]}, 1, 0]}}}},
        {"$sort": {"_id": 1}},
    ]
    return [{"model_version": r["_id"], "labelled": r["labelled"],
             "accuracy": round(r["correct"] / r["labelled"], 3)} for r in coll.aggregate(pipeline)]


def export_labelled(coll: Collection, path: str) -> int:
    """Write labelled rows (with their text) as new training data."""
    rows = coll.find({"true_label": {"$ne": None}, "input_text": {"$ne": None}},
                     {"_id": 1, "title": 1, "true_label": 1, "input_text": 1})
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "title", "label", "description"])
        for r in rows:
            writer.writerow([str(r["_id"]), r.get("title") or "", r["true_label"], r["input_text"]])
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--export", metavar="CSV", help="Write labelled rows to this CSV")
    args = ap.parse_args()

    coll = MongoClient(os.environ["MONGODB_URI"], serverSelectionTimeoutMS=10000)[
        os.getenv("MONGODB_DB", DEFAULT_DB)][COLLECTION]
    if args.export:
        print(f"Exported {export_labelled(coll, args.export)} labelled rows to {args.export}")
        return
    print(f"{'day':<11} {'model':<16} {'label':<21} {'n':>4} {'avg conf':>9} {'<0.5':>5}")
    for r in daily_summary(coll, args.days):
        print(f"{r['day']:<11} {r['model_version']:<16} {r['label']:<21} {r['predictions']:>4} "
              f"{r['avg_confidence']:>9.3f} {r['low_confidence']:>5}")
    for r in live_accuracy(coll):
        print(f"\nLive accuracy, {r['model_version']}: {r['accuracy']:.1%} on {r['labelled']} labelled rows")


if __name__ == "__main__":
    main()
