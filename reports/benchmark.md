# Benchmark: TF-IDF + logistic regression vs zero-shot LLM

Both models classify the same 600 held-out test ads and the same 20 hand-labelled UK ads.

| Metric | TF-IDF + LogReg | gpt-4o-mini (zero-shot) |
|---|---|---|
| Test accuracy | 92.0% | 91.3% |
| Test macro-F1 | 0.920 | 0.914 |
| UK check accuracy | 90.0% | 95.0% |
| UK check macro-F1 | 0.905 | 0.952 |
| Cost per 1,000 predictions | about $0 (runs on the API's own CPU) | $0.089 |
| Latency per prediction | 0.20 ms (batch, CPU) | 721 ms (network round trip) |
| Training data needed | 2400 labelled ads | none |

Majority-class baseline accuracy on the test set: 16.7%.

## Per-class F1 on the test set

| Role family | TF-IDF + LogReg | gpt-4o-mini |
|---|---|---|
| Software engineering | 0.899 | 0.916 |
| Data & BI | 0.873 | 0.886 |
| AI / ML / automation | 0.883 | 0.896 |
| QA & testing | 0.975 | 0.985 |
| DevOps & cloud | 0.924 | 0.885 |
| IT support & systems | 0.966 | 0.914 |
