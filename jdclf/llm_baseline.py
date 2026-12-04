"""Zero-shot LLM baseline: classify the same test rows with gpt-4o-mini.

    export OPENAI_API_KEY=sk-...
    python -m jdclf.llm_baseline            # full test split + UK check set
    python -m jdclf.llm_baseline --limit 20 # quick smoke run

No examples are given to the model (zero-shot); it only gets the label
definitions. Output is forced to one of the six labels with a JSON schema.
Writes reports/llm_benchmark.json and refreshes reports/benchmark.md.

Note: OpenAI has deprecated gpt-4o-mini, with API shutdown on 14 Jan 2027.
Use --model to benchmark its replacement after that date.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from jdclf.labels import ROLE_FAMILIES
from jdclf.text import clean_text

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT_FILE = REPORTS / "llm_benchmark.json"

DEFAULT_MODEL = "gpt-4o-mini"
# USD per 1M tokens, from OpenAI's model page (checked 4 Dec 2026).
PRICES = {"gpt-4o-mini": {"input": 0.15, "output": 0.60}}
MAX_INPUT_CHARS = 4000

SYSTEM_PROMPT = """You classify tech job descriptions into exactly one role family.

Role families:
- software_engineering: building software or web applications (front-end, back-end, full-stack, mobile, general developer roles).
- data_bi: data analysis, data engineering, BI, reporting, dashboards, SQL/ETL and databases.
- ai_ml: machine learning, data science, AI/LLM engineering, AI agents and AI-driven automation (RPA, Power Automate).
- qa_test: software testing and quality assurance, manual or automated.
- devops_cloud: DevOps, SRE, cloud platforms, infrastructure as code, CI/CD and platform operations.
- it_support: IT support, service desk, helpdesk, system and network administration.

Pick the family that best describes the job's main day-to-day work."""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "role_family",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": ROLE_FAMILIES}},
            "required": ["label"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class LLMResult:
    label: str | None
    input_tokens: int
    output_tokens: int
    seconds: float
    error: str | None = None


def classify_one(client, text: str, model: str = DEFAULT_MODEL, retries: int = 3) -> LLMResult:
    """Classify one description. `client` is an openai.OpenAI (or a test fake)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": clean_text(text)[:MAX_INPUT_CHARS]}]
    last_error = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(model=model, messages=messages, temperature=0,
                                                  response_format=RESPONSE_FORMAT, max_tokens=20)
            label = json.loads(resp.choices[0].message.content)["label"]
            return LLMResult(label if label in ROLE_FAMILIES else None,
                             resp.usage.prompt_tokens, resp.usage.completion_tokens,
                             time.perf_counter() - t0)
        except Exception as exc:  # network errors, rate limits, bad JSON
            last_error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(2 ** attempt)
    return LLMResult(None, 0, 0, 0.0, last_error)


def cost_usd(input_tokens: int, output_tokens: int, model: str) -> float | None:
    price = PRICES.get(model)
    if not price:
        return None
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


def run(client, texts: list[str], model: str, workers: int = 8) -> list[LLMResult]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda t: classify_one(client, t, model), texts))


def summarise(name: str, y_true: list[str], results: list[LLMResult], model: str) -> dict:
    from jdclf.train import evaluate  # local import keeps the API image free of matplotlib

    # A failed call counts as wrong: it is a real cost of using an API.
    y_pred = [r.label or "failed" for r in results]
    inp = sum(r.input_tokens for r in results)
    out = sum(r.output_tokens for r in results)
    total = cost_usd(inp, out, model)
    metrics = evaluate(y_true, y_pred)
    metrics.update({
        "set": name,
        "failed_calls": sum(r.label is None for r in results),
        "input_tokens": inp,
        "output_tokens": out,
        "cost_usd": round(total, 4) if total is not None else None,
        "cost_per_1000_usd": round(total / len(results) * 1000, 4) if total is not None else None,
        "mean_latency_ms": round(sum(r.seconds for r in results) / len(results) * 1000, 1),
    })
    return metrics


def main() -> None:
    from openai import OpenAI

    from jdclf.data import load_training_set, load_uk_check
    from jdclf.report import write_benchmark_report

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="Only classify the first N test rows")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    client = OpenAI()
    _, test = load_training_set()
    if args.limit:
        test = test.head(args.limit)
    out = {"model": args.model, "prompt": SYSTEM_PROMPT, "max_input_chars": MAX_INPUT_CHARS,
           "prices_per_1m_tokens": PRICES.get(args.model), "run_at": time.strftime("%Y-%m-%d %H:%M")}

    results = run(client, test["description"].tolist(), args.model, args.workers)
    out["test"] = summarise("test", test["label"].tolist(), results, args.model)
    print(f"test: accuracy={out['test']['accuracy']} macro-F1={out['test']['macro_f1']} "
          f"cost=${out['test']['cost_usd']} failed={out['test']['failed_calls']}")

    uk = load_uk_check()
    if uk is not None and not args.limit:
        uk_results = run(client, uk["description"].tolist(), args.model, args.workers)
        out["uk_check"] = summarise("uk_check", uk["label"].tolist(), uk_results, args.model)
        out["uk_check"]["rows"] = [{"id": i, "label": l, "predicted": r.label}
                                   for i, l, r in zip(uk["id"], uk["label"], uk_results)]
        print(f"UK check: accuracy={out['uk_check']['accuracy']} macro-F1={out['uk_check']['macro_f1']}")

    REPORTS.mkdir(exist_ok=True)
    OUT_FILE.write_text(json.dumps(out, indent=2))
    write_benchmark_report()
    print(f"Wrote {OUT_FILE.relative_to(ROOT)} and reports/benchmark.md")


if __name__ == "__main__":
    main()
