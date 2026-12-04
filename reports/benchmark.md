# Benchmark: TF-IDF + logistic regression vs zero-shot LLM

Both models classify the same 600 held-out test ads and the same 20 hand-labelled UK ads.

| Metric | TF-IDF + LogReg | gpt-4o-mini (zero-shot) |
|---|---|---|
| Test accuracy | 92.0% | not run |
| Test macro-F1 | 0.920 | not run |
| UK check accuracy | 90.0% | not run |
| UK check macro-F1 | 0.905 | not run |
| Cost per 1,000 predictions | about $0 (runs on the API's own CPU) | not run |
| Latency per prediction | 0.20 ms (batch, CPU) | not run |
| Training data needed | 2400 labelled ads | none |

Majority-class baseline accuracy on the test set: 16.7%.

## Per-class F1 on the test set

| Role family | TF-IDF + LogReg | gpt-4o-mini |
|---|---|---|
| Software engineering | 0.899 | not run |
| Data & BI | 0.873 | not run |
| AI / ML / automation | 0.883 | not run |
| QA & testing | 0.975 | not run |
| DevOps & cloud | 0.924 | not run |
| IT support & systems | 0.966 | not run |

The LLM column fills in when you run `python -m jdclf.llm_baseline` with `OPENAI_API_KEY` set.
