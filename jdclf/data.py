"""Build the datasets.

Training data: a balanced, seeded sample of English tech job ads from the
Djinni recruitment dataset (MIT licence), labelled with jdclf.labels.

UK check set: real UK job ads from my own job search, hand-labelled. The ad
text is kept out of the public repo (data/private/ is git-ignored); only the
labels are committed.

    python -m jdclf.data --parquet path/to/djinni.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from jdclf.labels import ROLE_FAMILIES, label_with_keyword
from jdclf.text import clean_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_FILE = DATA / "train.csv.gz"
SPLIT_FILE = DATA / "split.json"
UK_TEXT_FILE = DATA / "private" / "uk_check.txt"
UK_LABELS_FILE = DATA / "uk_check_labels.csv"

DJINNI_PARQUET_URL = (
    "https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english"
    "/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
SEED = 42
PER_CLASS = 500
TEST_SIZE = 0.2


def build_training_set(parquet_path: str | Path, per_class: int = PER_CLASS,
                       seed: int = SEED, min_year: int = 2022) -> pd.DataFrame:
    """Label the Djinni ads, filter, de-duplicate and take a balanced sample."""
    cols = ["id", "Position", "Primary Keyword", "Published", "Long Description",
            "Long Description_lang"]
    df = pd.read_parquet(parquet_path, columns=cols)
    df = df[df["Long Description_lang"] == "en"]
    df = df[pd.to_datetime(df["Published"], utc=True).dt.year >= min_year]
    df["label"] = [label_with_keyword(t, k) for t, k in zip(df["Position"], df["Primary Keyword"])]
    df = df.dropna(subset=["label"])
    df["description"] = df["Long Description"].map(clean_text)
    df = df[df["description"].str.len().between(300, 8000)]
    # Exact and near-exact duplicates (the same ad re-posted) leak between
    # train and test, so keep one copy of each normalised description.
    key = df["description"].str.lower().str.replace(r"[^a-z]", "", regex=True)
    df = df.assign(_hash=key.map(lambda s: hashlib.md5(s.encode()).hexdigest()))
    df = df.drop_duplicates("_hash")

    parts = []
    for family in ROLE_FAMILIES:
        pool = df[df["label"] == family]
        parts.append(pool.sample(n=min(per_class, len(pool)), random_state=seed))
    out = pd.concat(parts).sample(frac=1, random_state=seed)
    out = out.rename(columns={"Position": "title", "Primary Keyword": "keyword",
                              "Published": "published"})
    out["published"] = pd.to_datetime(out["published"], utc=True).dt.date.astype(str)
    return out[["id", "title", "keyword", "published", "label", "description"]].reset_index(drop=True)


def make_split(df: pd.DataFrame, seed: int = SEED) -> dict[str, list[str]]:
    """Stratified train/test split, saved by id so every model uses the same rows."""
    train_ids, test_ids = train_test_split(
        df["id"], test_size=TEST_SIZE, stratify=df["label"], random_state=seed)
    return {"train": sorted(train_ids), "test": sorted(test_ids)}


def load_training_set() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) dataframes using the saved split."""
    df = pd.read_csv(TRAIN_FILE)
    split = json.loads(SPLIT_FILE.read_text())
    test_ids = set(split["test"])
    is_test = df["id"].isin(test_ids)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


_HEADER = re.compile(r"^### (.+)$", re.M)


def load_uk_check(path: Path = UK_TEXT_FILE) -> pd.DataFrame | None:
    """Parse the private UK check file, or return None if it is not present."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    headers = list(_HEADER.finditer(text))
    rows = []
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        uid, source, title, company, location, label = [p.strip() for p in m.group(1).split("|")]
        rows.append({"id": uid, "source": source, "title": title, "company": company,
                     "location": location, "label": label,
                     "description": clean_text(text[m.end():end])})
    df = pd.DataFrame(rows)
    unknown = set(df["label"]) - set(ROLE_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown labels in UK check set: {unknown}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default=DJINNI_PARQUET_URL,
                    help="Local path or URL of the Djinni parquet file")
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    args = ap.parse_args()

    df = build_training_set(args.parquet, per_class=args.per_class)
    DATA.mkdir(exist_ok=True)
    df.to_csv(TRAIN_FILE, index=False)
    SPLIT_FILE.write_text(json.dumps(make_split(df), indent=1))
    print(f"Saved {len(df)} rows to {TRAIN_FILE.relative_to(ROOT)}")
    print(df["label"].value_counts().to_string())

    uk = load_uk_check()
    if uk is not None:
        uk.drop(columns="description").to_csv(UK_LABELS_FILE, index=False)
        print(f"UK check set: {len(uk)} rows, labels saved to {UK_LABELS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
