<h1 align="center">steadyRAG</h1>

<p align="center">
  <b>A production-style RAG service, tested and benchmarked end to end.</b><br>
  Hybrid search, a cross-encoder reranker and cited answers from Claude, measured stage by stage
  on public data, deployed on a GPU, load-tested, fault-injected, and kept running through an embedding-model outage.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-streaming-009688?logo=fastapi&logoColor=white">
  <img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-HNSW-DC244C">
  <img alt="Claude Haiku" src="https://img.shields.io/badge/answers-Claude%20Haiku-D97757">
  <img alt="Modal T4" src="https://img.shields.io/badge/deployed-Modal%20%C2%B7%20T4-7FEE64">
  <img alt="125 tests passing" src="https://img.shields.io/badge/tests-125%20passing-2EA44F">
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-was-tested">Testing</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="reports/report.md">Full report</a>
</p>

---

## At a glance

| | Result |
|---|---|
| 🎯 **Retrieval** | **0.816** nDCG@10 on 399 held-out questions, up from 0.743 for vector search alone and 0.530 for BM25 |
| 📝 **Answers** | **95.2%** faithful to their sources and **92.0%** correctly cited (judged by Claude Sonnet); **100%** refusals when the evidence is missing |
| 🛟 **Embedding model down** | **0.8161** nDCG@10 against 0.8160 normally, with 0 of 399 requests failing: [SteadyVec](https://github.com/Pranab1011/steadyvec) translates a backup model's vectors into the live index |
| 🔁 **Injected failures** | **0 of 70** requests failed with 30% of database and LLM calls failing |
| ⚡ **Answer cache** | **78.7%** hit rate (the maximum possible); chat p50 down from 4.32 s to 0.51 s |
| 📈 **Load** | **0 errors** from 1 to 20 concurrent users; one T4 serves about 1.2–1.4 answers a second |
| 💵 **Cost** | about 0.0006 USD per uncached answer; **14.66 USD** of Claude API for the whole project |

Every number comes from a measured run on MIRACL-en, a public benchmark with human relevance labels. Tuning used one set of questions and every result is reported on another. Bad numbers are reported too: see [Limitations](#limitations).

## Benchmarks

### Retrieval quality

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/retrieval-dark.svg">
  <img alt="Held-out nDCG@10: BM25 0.5300, hybrid 0.6992, bge-m3 0.7429, hybrid plus reranker 0.8160, served with bge-m3 down 0.8161" src="reports/figures/retrieval-light.svg" width="760">
</picture>

| Held-out, 399 questions | nDCG@10 | recall@5 | recall@50 | vs bge-m3 (wins / ties / losses) |
|---|---|---|---|---|
| BM25 | 0.5300 | 0.4870 | 0.9664 | 91 / 39 / 269 |
| bge-m3 vector search | 0.7429 | 0.7123 | 0.9932 | – |
| Hybrid, BM25 + bge-m3 (RRF) | 0.6992 | 0.6823 | 0.9987 | 140 / 78 / 181 |
| **Hybrid + bge-reranker-v2-m3** | **0.8157** | **0.7885** | **0.9987** | **212 / 108 / 79** (p < 0.0001) |
| Served on Modal | 0.8160 | 0.7885 | 0.9987 | |
| Served on Modal, bge-m3 down | 0.8161 | 0.7895 | 0.9978 | |

Hybrid search alone loses to vector search at the top 10, yet it's kept on purpose. It finds the most relevant passages in its top 50, which is all the reranker reads, and its keyword half keeps working when the embedding model doesn't.

### Latency

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/latency-dark.svg">
  <img alt="Server time per search, p50: reranker 670.6 ms, embedding 19.4 ms, Qdrant 7.5 ms, BM25 5.1 ms, fusion 4.3 ms" src="reports/figures/latency-light.svg" width="760">
</picture>

| Per request | p50 | p95 |
|---|---|---|
| Search, server | 721 ms | 826 ms |
| Search, from the client (Vietnam to us-east) | 1.03 s | 1.15 s |
| Chat, uncached | 4.32 s | – |
| Chat, cached | 0.51 s | – |
| Index lookup, HNSW against exact search | 1.73 ms vs 37.0 ms (21× faster, −0.0003 nDCG@10) | 1.93 ms |

The reranker accounts for 93% of server time. It is also the biggest quality gain (+0.07 nDCG@10), which makes it the first place to optimise.

### Load

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/load-dark.svg">
  <img alt="Chat p50 by concurrent users: 3.99 s at 1, 6.40 s at 10, 10.85 s at 16, 13.62 s at 20" src="reports/figures/load-light.svg" width="760">
</picture>

| Concurrent users | Requests | Errors | p50 | p95 | Answers / s |
|---|---|---|---|---|---|
| 1 | 5 | 0 | 3.99 s | – † | – |
| 10 | 50 | 0 | 6.40 s | 9.68 s | 1.39 |
| 16 | 80 | 0 | 10.85 s | 12.96 s | 1.35 |
| 20 | 100 | 0 | 13.62 s | 27.44 s | 1.20 |

Embedding and reranking queue on the single GPU while Claude's time stays flat (2.8–3.3 s). Each answer needs about 0.83 s of the T4, so extra users wait rather than fail.

† At 1 user, the first request waited 92 s before reaching the server, most likely a cold start.

### Answers

| Held-out, 399 questions | Claude Opus 5.6 | **Claude Haiku 5.5 (served)** |
|---|---|---|
| Refused | 8.5% | 11.8% |
| Citations pointing at a passage it was given | 100% | 100% |
| Answers citing a labelled relevant passage | 94.0% | 92.3% |
| Refused when given the wrong passages (100 questions) | 100% | 100% |
| p50 per answer | 1.94 s | 1.05 s |
| Cost of 899 replies | 8.39 USD | 0.22 USD |

## How it was tested

**125 automated tests** run in about 15 seconds, with no GPU, network or API key, using stand-ins for the models, Qdrant and Claude. They cover:
- the metrics, checked against ranx;
- the subset builder, BM25, hybrid fusion, HNSW and reranking;
- answers and the judge;
- the API: auth, rate limits, both caches, retries, streaming and the outage fallback;
- the load tester.

```bash
pytest
```

**System tests ran against the deployed service**, every one with its result recorded:

| Test | What it does | Result |
|---|---|---|
| API parity | All 399 held-out questions through the deployed `/search`, scored against the offline pipeline | nDCG@10 0.8160 vs 0.8157, top-5 overlap 0.997, 0 errors |
| Answer judge | Claude Sonnet splits every answer into claims and checks each against the passages | 95.2% faithful, 92.0% correctly cited |
| Missing evidence | Each question is given another question's passages | 100% refusals |
| Fault injection | 30% of Qdrant and 30% of Claude calls fail on purpose | 0 / 70 requests failed (retries with backoff and jitter) |
| Rate limit | One user bursts 40 requests at a 30-a-minute limit | 30 answered, 10 × `429` with `Retry-After` |
| Answer cache | 150 chats drawn Zipf-style from 40 questions, some retyped | 78.7% hits, the maximum |
| Load | 1, 10, 16 and 20 concurrent users, uncached | 0 / 235 errors |
| Embedding outage | bge-m3 fails on every call | 0 / 399 errors, nDCG@10 0.8161 |

## Architecture

```mermaid
flowchart TB
    Q([Question]) --> API["FastAPI on Modal<br/>one T4 GPU"]
    API --> C{"Answer<br/>cache"}
    C -- hit --> A([Cited answer])
    C -- miss --> E["bge-m3<br/>embedding"]
    E -. "if down" .-> F["e5 + SteadyVec<br/>translator"]
    E --> V[("Qdrant HNSW<br/>top 100")]
    F --> V
    C -- miss --> B["BM25<br/>top 100"]
    V --> R["Reciprocal<br/>rank fusion"]
    B --> R
    R --> RR["bge-reranker-v2-m3<br/>top 50 → 5"]
    RR --> L["Claude Haiku<br/>streamed, with citations"]
    L --> A
    API -.-> T[("Traces<br/>Postgres")]
```

| Layer | Choice |
|---|---|
| Data | [MIRACL](https://huggingface.co/datasets/miracl/miracl) v1.0 English: 799 questions with human labels (400 for tuning, 399 held out) over 100,000 Wikipedia passages, every source pinned to a commit |
| Keyword search | [bm25s](https://github.com/xhluca/bm25s) |
| Vector search | [bge-m3](https://huggingface.co/BAAI/bge-m3) in [Qdrant](https://qdrant.tech): HNSW, M16, float16, ef 64 |
| Reranker | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) over the fused top 50 |
| Answers | Claude Haiku with structured output: the answer, its citations, or a refusal |
| Service | [FastAPI](https://fastapi.tiangolo.com) with server-sent events, chat history, hashed per-user keys, rate limits, retries and two caches |
| Outage fallback | [SteadyVec](https://github.com/Pranab1011/steadyvec): multilingual-e5-large plus an e5 → bge-m3 translator, with bge-m3 retried every 60 s |
| Hosting | [Modal](https://modal.com) (one T4, scales to zero), Qdrant Cloud, Supabase Postgres for traces |
| Evaluation | [ranx](https://github.com/AmenRa/ranx), paired randomization tests, an LLM judge |

## Quickstart

```bash
git clone https://github.com/Pranab1011/steadyRAG.git && cd steadyRAG
pip install -e ".[embed,service,postgres,judge,dev]"
```

The outage fallback also needs `pip install -e ".[outage]"`, which requires Python 3.11.

**Run the whole pipeline.** [`notebooks/pipeline.ipynb`](notebooks/pipeline.ipynb) runs stages 1–13 top to bottom on a Kaggle GPU (T4 x2). It downloads the pinned data, then builds, searches, reranks, answers and tests. Finished sections skip themselves. The Claude steps need an `ANTHROPIC_API_KEY`; each prints its estimated cost first and stops at a budget cap.

**Serve the API locally:**

```bash
python -m steadyrag.search.reindex miracl-en --subset subset-100k-sib10-seed0 --url http://localhost:6333
python -m steadyrag.service.keys --users 20 --out data/keys
STEADYRAG_QDRANT_URL=http://localhost:6333 STEADYRAG_KEYS_FILE=data/keys/keys.json python -m steadyrag.service
```

```bash
curl -N http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "user_id": "user01", "message": "How much of the atmosphere is oxygen?"}'
```

`/chat` streams `meta`, `token`, `citation` and `done` events. `/search` returns the ranked passages. Every setting is an environment variable; see [`config.py`](src/steadyrag/service/config.py).

**Deploy:**

```bash
modal deploy deploy/modal_app.py
```

<details>
<summary><b>Reproduce each stage from the command line</b></summary>

```bash
S=subset-100k-sib10-seed0
python -m steadyrag.datasets.fetch miracl-en qrels-dev                           # 1  labels (and topics-dev)
python -m steadyrag.datasets.subset miracl-en --size 100000 --siblings 10 --seed 0   # 2  passage subset
python -m steadyrag.embed miracl-en --subset $S --model bge-m3                     # 3  embeddings (GPU)
python -m steadyrag.search.compare miracl-en --subset $S                           # 4  BM25, vector, hybrid
python -m steadyrag.search.hnsw miracl-en --subset $S --qdrant-dir data/qdrant     # 5  HNSW sweep
python -m steadyrag.eval.errors miracl-en --subset $S                              # 6  error analysis
python -m steadyrag.search.rerank miracl-en --subset $S                            # 7  reranking (GPU)
python -m steadyrag.answer miracl-en --subset $S --tag haiku                       # 8  cited answers
python -m steadyrag.service.check miracl-en --subset $S --base-url URL --users data/keys/users.json   # 9  API parity
python -m steadyrag.eval.judge miracl-en --subset $S --answers-tag haiku --model claude-sonnet-5-6   # 10 judge
python -m steadyrag.service.bench cache miracl-en --subset $S --base-url URL --users data/keys/users.json --admin-key K   # 11
python -m steadyrag.loadtest --base-url URL --users data/keys/users.json --levels 1,10,16,20 --out stage12_load.json    # 12
python -m steadyrag.outage miracl-en --subset $S                                   # 13 outage
```

Results go to `data/miracl-en/results/<subset>/`, which is kept out of git. A run is reused while its inputs are unchanged.

</details>

## The 14 stages

Each stage measured its piece before the next one was built on it. The full write-up is in [`reports/report.md`](reports/report.md).

| # | Stage | Key result |
|---|---|---|
| 1 | Metrics and labels | Best possible recall@5 is 0.9664 |
| 2 | 100K-passage subset | 0 labelled passages lost from 32.9M |
| 3 | Embeddings on a T4 | bge-m3 0.7326, e5 0.7236 nDCG@10 |
| 4 | BM25, vector, hybrid | Hybrid: best recall@50 (0.9987), weaker top 10 |
| 5 | HNSW against exact search | 21× faster, −0.0003 nDCG@10 |
| 6 | Error analysis | 21 of 23 misses are within the top 50 |
| 7 | Reranking | +0.07 nDCG@10 |
| 8 | Cited answers | 100% refusals without evidence |
| 9 | API on Modal | Matches offline quality, 721 ms p50 |
| 10 | LLM judge | 95.2% faithful |
| 11 | Caching and reliability | 0 / 70 failures under injected faults |
| 12 | Load test | 0 errors at 20 users; 1.2 answers/s ceiling |
| 13 | Embedding outage | No measurable loss after reranking |
| 14 | Report | [`reports/report.md`](reports/report.md) |

To browse every stage with charts, download [`reports/dashboard.html`](reports/dashboard.html) and open it in a browser. [`stage10_judge_haiku.html`](reports/stage10_judge_haiku.html) shows every answer next to the judge's verdict.

## Limitations

- **MIRACL's labels are incomplete.** About 27% of top-5 passages were never judged, so every retrieval score is a lower bound.
- **The judge isn't checked against a person.** Its hand-label sheet was exported but not filled in.
- **One GPU, one container.** At 20 users p95 is 27 s. Chat history, caches and rate limits live in memory, so scaling out needs a shared store first.
- **Not measured yet:** re-indexing under live traffic. The code exists and the test is planned with a new embedding model.
- **Small samples in places:** 10 chats in the fault test, 5 requests at 1 user.

## Repository layout

```
src/steadyrag/
├── datasets/     pinned downloads, labels, the 100K subset
├── embed.py      bge-m3 and e5 embeddings
├── search/       BM25, exact search, HNSW, hybrid fusion, reranking, re-indexing
├── answer.py     cited answers and refusals with Claude
├── eval/         retrieval metrics, splits, error analysis, the LLM judge and its report
├── service/      the FastAPI app, caches, retries, keys, traces, checks and benchmarks
├── loadtest.py   concurrent users against any deployment
└── outage.py     the SteadyVec outage test
deploy/           Modal app
notebooks/        pipeline.ipynb, stages 1–13 in one run
reports/          report, dashboard, judge browser, figures
scripts/          README figures, recall ceiling
learn/            from-scratch versions of library pieces, tested against the libraries
datasets/         pinned sources with checksums
tests/            125 tests, no GPU or network needed
```
