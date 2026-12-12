# Benchmark: TF-IDF + logistic regression vs zero-shot LLM

Both models classify the same 600 held-out test ads and the same 20 hand-labelled UK ads.

| Metric | TF-IDF + LogReg | gpt-4o-mini (zero-shot) |
|---|---|---|
| Test accuracy | 92.0% | 91.5% |
| Test macro-F1 | 0.920 | 0.915 |
| UK check accuracy | 90.0% | not run |
| UK check macro-F1 | 0.905 | not run |
| Cost per 1,000 predictions | about $0 (runs on the API's own CPU) | $0.089 |
| Latency per prediction | 0.20 ms (batch, CPU) | 721 ms (network round trip) |
| Training data needed | 2400 labelled ads | none |

Majority-class baseline accuracy on the test set: 16.7%.

## Per-class F1 on the test set

| Role family | TF-IDF + LogReg | gpt-4o-mini |
|---|---|---|
| Software engineering | 0.899 | 0.916 |
| Data & BI | 0.873 | 0.876 |
| AI / ML / automation | 0.883 | 0.891 |
| QA & testing | 0.975 | 0.990 |
| DevOps & cloud | 0.924 | 0.893 |
| IT support & systems | 0.966 | 0.925 |
