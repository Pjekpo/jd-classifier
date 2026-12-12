"""Write reports/benchmark.md from metrics.json and llm_benchmark.json."""

from __future__ import annotations

import json
from pathlib import Path

from jdclf.labels import DISPLAY_NAMES, ROLE_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _pct(x: float | None) -> str:
    return "not run" if x is None else f"{x * 100:.1f}%"


def _f1(x: float | None) -> str:
    return "not run" if x is None else f"{x:.3f}"


def write_benchmark_report() -> str:
    ml = json.loads((REPORTS / "metrics.json").read_text())
    llm_path = REPORTS / "llm_benchmark.json"
    llm = json.loads(llm_path.read_text()) if llm_path.exists() else None
    llm_model = llm["model"] if llm else "gpt-4o-mini"

    def llm_get(split: str, key: str):
        return llm[split][key] if llm and split in llm else None

    lines = [
        "# Benchmark: TF-IDF + logistic regression vs zero-shot LLM",
        "",
        f"Both models classify the same {ml['test']['n']} held-out test ads"
        + (f" and the same {ml['uk_check']['n']} hand-labelled UK ads." if "uk_check" in ml else "."),
        "",
        f"| Metric | TF-IDF + LogReg | {llm_model} (zero-shot) |",
        "|---|---|---|",
        f"| Test accuracy | {_pct(ml['test']['accuracy'])} | {_pct(llm_get('test', 'accuracy'))} |",
        f"| Test macro-F1 | {_f1(ml['test']['macro_f1'])} | {_f1(llm_get('test', 'macro_f1'))} |",
    ]
    if "uk_check" in ml:
        lines += [
            f"| UK check accuracy | {_pct(ml['uk_check']['accuracy'])} | {_pct(llm_get('uk_check', 'accuracy'))} |",
            f"| UK check macro-F1 | {_f1(ml['uk_check']['macro_f1'])} | {_f1(llm_get('uk_check', 'macro_f1'))} |",
        ]
    llm_cost = llm_get("test", "cost_per_1000_usd")
    llm_latency = llm_get("test", "mean_latency_ms")
    lines += [
        f"| Cost per 1,000 predictions | about $0 (runs on the API's own CPU) | "
        f"{'not run' if llm is None else 'price not set in PRICES' if llm_cost is None else f'${llm_cost:.3f}'} |",
        f"| Latency per prediction | {ml['inference_ms_per_doc']:.2f} ms (batch, CPU) | "
        f"{'not run' if llm_latency is None else f'{llm_latency:.0f} ms (network round trip)'} |",
        f"| Training data needed | {ml['train_rows']} labelled ads | none |",
        "",
        f"Majority-class baseline accuracy on the test set: {_pct(ml['majority_baseline_test']['accuracy'])}.",
        "",
        "## Per-class F1 on the test set",
        "",
        f"| Role family | TF-IDF + LogReg | {llm_model} |",
        "|---|---|---|",
    ]
    for c in ROLE_FAMILIES:
        llm_f1 = llm["test"]["per_class"][c]["f1-score"] if llm else None
        lines.append(f"| {DISPLAY_NAMES[c]} | {_f1(ml['test']['per_class'][c]['f1-score'])} | {_f1(llm_f1)} |")
    if llm is None:
        lines += ["", "The LLM column fills in when you run `python -m jdclf.llm_baseline` "
                      "with `OPENAI_API_KEY` set."]
    text = "\n".join(lines) + "\n"
    (REPORTS / "benchmark.md").write_text(text)
    return text


if __name__ == "__main__":
    print(write_benchmark_report())
