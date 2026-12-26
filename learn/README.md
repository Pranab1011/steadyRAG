# learn/

Small from-scratch versions of pieces the pipeline gets from packages, for reading
alongside the lessons. The pipeline never imports from here.

Each file has a test proving it gives the same numbers as the package it stands in for.

| File | Stands in for | Test |
|---|---|---|
| `metrics.py` | ranx: recall@k, hit rate@k, MRR@k, nDCG@k | `tests/test_learn_metrics.py` |
