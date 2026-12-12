# Job Description Classifier

[![CI](https://github.com/Pjekpo/jd-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Pjekpo/jd-classifier/actions/workflows/ci.yml)

A machine learning model that reads a tech job description and predicts its role family: software engineering, data & BI, AI/ML, QA & testing, DevOps & cloud, or IT support. Built with pandas and scikit-learn, benchmarked against a zero-shot gpt-4o-mini classifier, and served from a FastAPI container that logs every prediction to MongoDB Atlas.

## Why I built it

I run a daily job search that has logged over 340 tech roles. I wanted to sort them by role family automatically, and to answer a practical question: **is a small, classic ML model good enough, or do you need an LLM?**

## Results

| | TF-IDF + logistic regression | gpt-4o-mini, zero-shot |
|---|---|---|
| Test accuracy (600 held-out ads) | **92.0%** | 91.3% |
| Test macro-F1 | **0.920** | 0.914 |
| Real UK ads from my own search (20, hand-labelled) | 18 of 20 correct | **19 of 20 correct** |
| Cost per 1,000 predictions | about $0 (CPU) | $0.089 |
| Latency per prediction | 0.2 ms | 721 ms (a network round trip to OpenAI) |

**The answer: the small model is good enough.** It matches the LLM on the 600 test ads (92.0% vs 91.3%) with no per-prediction cost and no network call. The LLM gets one more of the 20 UK ads right, which is too few ads to separate the two. By role family, the LLM is slightly ahead on four of the six (by at most 0.017 F1), while the classic model is clearly ahead on DevOps (0.924 vs 0.885) and IT support (0.966 vs 0.914). The LLM's scores also move a little between runs: three runs scored 91.5%, 91.2% and 91.3% on the same test ads, even at temperature 0.

A majority-class baseline scores 16.7%. Full per-class results: [reports/benchmark.md](reports/benchmark.md) and [reports/metrics.json](reports/metrics.json).

![Confusion matrix on the held-out test set](reports/confusion_matrix_test.png)

QA and IT support are the easiest families to recognise. Most mistakes are AI/ML ads predicted as Data & BI, because data science and data engineering ads share most of their vocabulary. The [notebook](notebooks/01_eda_and_model.ipynb) has the EDA, tuning, error analysis and the top-weighted terms for each class.

## How it works

```mermaid
flowchart LR
    A[Djinni job ads<br/>142k, MIT licence] --> B[Label from title<br/>+ keyword cross-check]
    B --> C[Clean, de-duplicate,<br/>balanced sample: 3,000]
    C --> D[80/20 stratified split<br/>saved by id]
    D --> E[TF-IDF 1-2 grams<br/>+ logistic regression]
    E -->|5-fold CV picks C| F[models/jd_classifier.joblib]
    D --> G[gpt-4o-mini zero-shot<br/>same test rows]
    F --> H[FastAPI in Docker<br/>on Render]
    H --> I[(MongoDB Atlas<br/>prediction log)]
```

1. **Data** (`jdclf/data.py`): English tech job ads from the [Djinni recruitment dataset](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english) (2022 and 2023). Cleaned (URLs, emails and markup removed), near-duplicate ads removed, then a balanced, seeded sample of 500 ads per role family.
2. **Labels** (`jdclf/labels.py`): assigned from the job title with rules, then cross-checked against Djinni's own keyword field. Rows where the two disagree are dropped as ambiguous. The model never sees the title, only the description.
3. **Model** (`jdclf/model.py`, `jdclf/train.py`): TF-IDF on unigrams and bigrams into a logistic regression. The regularisation strength is chosen by 5-fold cross-validation on the training split only; the test split is used once.
4. **UK check set**: 20 real UK ads from my own job search on Indeed, labelled by hand. Five came from my Daily Job Matches Log (most of the rest had expired), and 15 are current listings from the same kinds of searches. The ad text belongs to the employers, so it stays out of this repo; only the labels are in [data/uk_check_labels.csv](data/uk_check_labels.csv).
5. **LLM baseline** (`jdclf/llm_baseline.py`): gpt-4o-mini gets only the label definitions (zero-shot), at temperature 0, with a JSON schema that forces one of the six labels. It records accuracy, tokens, cost and latency on exactly the same rows.
6. **Serving** (`app/`): FastAPI loads the model once at start-up. Each prediction is written to MongoDB in a background task after the response is sent, with 3-second timeouts, so logging never slows down or breaks a prediction.

## Run it locally

```bash
pip install -r requirements-dev.txt
python -m pytest                    # 36 tests: labels, API, MongoDB logging, model quality bar, LLM client
python -m jdclf.train               # retrain and rewrite reports/metrics.json
uvicorn app.main:app --reload       # web page at http://localhost:8000, API docs at /docs
```

Or with Docker:

```bash
docker build -t jd-classifier .
docker run -p 8000:8000 jd-classifier
```

To rebuild the training set from scratch (downloads about 146 MB): `python -m jdclf.data`.

## API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Junior QA engineer to write test cases, run regression testing and log defects in Jira.", "source": "linkedin"}'
```

```json
{
  "label": "qa_test",
  "display_name": "QA & testing",
  "confidence": 0.9941,
  "probabilities": {"ai_ml": 0.0016, "data_bi": 0.0008, "devops_cloud": 0.0009,
                    "it_support": 0.0014, "qa_test": 0.9941, "software_engineering": 0.0012},
  "model_version": "tfidf-logreg-v1",
  "logged": false
}
```

| Endpoint | What it does |
|---|---|
| `GET /` | A small web page: paste an ad, see the prediction |
| `POST /predict` | Classify a description (50 to 20,000 characters). Rate limited to 30 requests per minute per IP |
| `GET /labels` | The six role families |
| `GET /health` | Model version and whether MongoDB logging is on |

## Deploy

**1. MongoDB Atlas.** Create a free cluster on AWS in Frankfurt (the same region as the Render service, so every write stays in one region) and a database user with only the `readWrite` role on the `jd_classifier` database. Copy the `mongodb+srv://...` connection string with that user's password in it.

There is no manual database step. On its first start, the API creates the `jd_classifier.predictions` collection with indexes on time, label and `true_label`, plus a JSON Schema validator, so MongoDB rejects any document that doesn't match: the label must be one of the six families, confidence must be between 0 and 1, and so on. `python -m app.mongo_setup` runs the same setup by hand; changing the validator on an existing collection needs a user with `dbAdmin`.

Each document holds the time, model version, predicted label, confidence, all six probabilities, title, source, input length and SHA-256 hash, the input text, latency, and an empty `true_label` for labelling later (in Atlas Data Explorer).

**2. Render.** New > Blueprint > this repo. [`render.yaml`](render.yaml) creates a free Docker web service with a `/health` check that only deploys commits whose GitHub Actions checks passed. In the Render dashboard, set:

| Variable | Value |
|---|---|
| `MONGODB_URI` | the Atlas connection string. Server-side only |
| `MONGODB_DB` | `jd_classifier` (set by the blueprint) |
| `LOG_INPUT_TEXT` | `true` to store the pasted text (needed to turn logs into training data), `false` to store only its hash |

**3. Let Render reach Atlas.** In Render, open the service's Connect menu > Outbound tab and copy its outbound IP ranges. Add each one to Atlas Network Access. Then remove any `0.0.0.0/0` entry. That keeps the cluster closed to everyone except Render's region and any IPs you add yourself, instead of the whole internet.

The container uses about 120 MB of RAM, well inside the free plan's 512 MB.

## Monitor it

```bash
python -m app.monitor                       # daily volume, label mix, confidence, live accuracy
python -m app.monitor --export labelled.csv # rows you've labelled, ready to retrain on
```

The daily summary shows predictions, average confidence and low-confidence counts per label and model version, so a shift in the kind of ads coming in shows up as drift. Once you've set `true_label` on some rows, it also shows the model's live accuracy.

## Run the LLM benchmark

```bash
export OPENAI_API_KEY=sk-...
python -m jdclf.llm_baseline --limit 20   # quick check
python -m jdclf.llm_baseline              # all 600 test ads + the UK check set
```

The full run is 620 calls, roughly 400,000 input tokens, which costs about 7 US cents at gpt-4o-mini's price of $0.15 per million input tokens and $0.60 per million output tokens. It writes `reports/llm_benchmark.json` and fills in the LLM column of `reports/benchmark.md`.

**From GitHub instead:** Actions tab > **LLM benchmark** > **Run workflow**. It needs two repository secrets: `OPENAI_API_KEY`, and `UK_CHECK_TXT` holding the contents of the private UK check file, which the workflow writes back into `data/private/` for the run. It commits the new results to `reports/` when it finishes.

OpenAI has deprecated gpt-4o-mini, with API shutdown on 14 January 2027. After that, pass its replacement with `--model` and add the price to `PRICES` in `jdclf/llm_baseline.py`.

## CI

Every push runs [GitHub Actions](.github/workflows/ci.yml):
1. The test suite, including a quality bar (the saved model must score at least 0.88 macro-F1 on the test split) and integration tests against a real MongoDB 8 service container with authentication on, including a check that the API can set up a fresh database with only the `readWrite` role.
2. A full retrain from the committed data, checking the result still meets that bar.
3. A Docker build and a smoke test that calls `/predict` on the running container.

## Project structure

```
jdclf/            data building, labelling rules, model, training, LLM baseline, report
app/              FastAPI service, MongoDB logger, collection setup, monitoring, web page
notebooks/        EDA, tuning, evaluation and error analysis (executed)
data/             training sample, saved split, UK check labels
models/           the trained model served by the API
reports/          metrics, confusion matrices, ML vs LLM benchmark
tests/            pytest suite
```

## Limitations

- **Weak labels.** Labels come from job titles and a keyword field, not from a person reading each ad, so some test "errors" are label noise.
- **Different market.** Training ads are from Djinni (mostly Eastern European and remote roles, 2022 and 2023). The UK check set suggests the model transfers, but 20 ads is too small for a precise number.
- **No "other" class.** Every input gets one of the six labels, even a non-tech ad. Use the confidence score to flag uncertain predictions.
- **Next step.** Label the rows the API logs to MongoDB (`true_label`), export them with `python -m app.monitor --export`, and retrain on real UK ads.

## Data and licence

Training data: [lang-uk/recruitment-dataset-job-descriptions-english](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english), Djinni job postings, MIT licence. The sample in `data/train.csv.gz` is a cleaned subset of it.
