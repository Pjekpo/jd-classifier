"""FastAPI service that classifies a job description into a role family.

    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.logging_sink import MongoSink
from jdclf.labels import DISPLAY_NAMES, ROLE_FAMILIES
from jdclf.model import JDClassifier

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("jd-classifier")

RATE_LIMIT_PER_MINUTE = 30
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = JDClassifier.load()
    app.state.sink = MongoSink.from_env()
    if app.state.sink:
        # Creates the collection, validator and indexes on a fresh database.
        # Bounded by the client's 3-second timeouts if the cluster is unreachable.
        app.state.sink.ensure_collection()
    app.state.hits = defaultdict(deque)
    log.info("Loaded model %s; MongoDB logging %s", app.state.model.version,
             "on" if app.state.sink else "off")
    yield
    if app.state.sink:
        app.state.sink.close()


app = FastAPI(
    title="Job Description Classifier",
    description="Classifies a tech job description into one of six role families. "
                "TF-IDF + logistic regression, trained with scikit-learn.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=50, max_length=20000,
                      description="The job description text (at least 50 characters)")
    title: str | None = Field(None, max_length=200, description="Optional job title, logged only")
    source: str | None = Field(None, max_length=100, description="Optional source, e.g. 'linkedin'")


class PredictResponse(BaseModel):
    label: str
    display_name: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    logged: bool


def _check_rate_limit(request: Request) -> None:
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    ip = ip.split(",")[0].strip()
    now = time.monotonic()
    hits = request.app.state.hits[ip]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(429, "Too many requests, try again in a minute")
    hits.append(now)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.model.version,
            "logging": request.app.state.sink is not None}


@app.get("/labels")
def labels() -> dict[str, str]:
    return {c: DISPLAY_NAMES[c] for c in ROLE_FAMILIES}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request, background: BackgroundTasks) -> PredictResponse:
    _check_rate_limit(request)
    model: JDClassifier = request.app.state.model
    t0 = time.perf_counter()
    pred = model.predict(body.text)
    latency_ms = (time.perf_counter() - t0) * 1000

    sink: MongoSink | None = request.app.state.sink
    if sink:
        row = sink.build_row(text=body.text, title=body.title, source=body.source, label=pred.label,
                             confidence=pred.confidence, probabilities=pred.probabilities,
                             model_version=model.version, latency_ms=latency_ms)
        background.add_task(sink.insert, row)  # runs after the response is sent

    return PredictResponse(label=pred.label, display_name=pred.display_name,
                           confidence=pred.confidence, probabilities=pred.probabilities,
                           model_version=model.version, logged=sink is not None)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")
