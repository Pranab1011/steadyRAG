# steadyRAG: what was built and what it measured

steadyRAG is a retrieval-augmented question-answering service built in 14 stages, from 25 to 30 December 2026. Each stage measured its own piece before the next one was built on top. The service runs on public data: 100,000 English Wikipedia passages and 799 questions with human relevance labels, from MIRACL. Every number below was measured, including the bad ones. Where something was not measured, the report says so.

The project is also the first real test of [SteadyVec](https://github.com/Pranab1011/steadyvec), a library for surviving embedding-model outages (stage 13).

## Contents

- [Setup](#setup)
- [Headline](#headline)
- [Stages 1–8: search quality and answers](#stages-18-search-quality-and-answers)
- [Stages 9–13: the service in production](#stages-913-the-service-in-production)
- [Costs](#costs)
- [What is weak or unmeasured](#what-is-weak-or-unmeasured)
- [What came out of it](#what-came-out-of-it)
- [Next experiments](#next-experiments)

## Setup

| | |
|---|---|
| Questions and labels | MIRACL v1.0 English dev set: 799 questions, 8,350 judgments, 2,326 judged relevant. Pinned to revision `5be20db9`. |
| Passages | 100,000 out of MIRACL's 32,893,221 English passages (subset sha `97788f1d…`; see stage 2) |
| Split | 400 tuning questions and 399 held-out, split by hash. Every choice was made on the tuning set and reported on the held-out set. |
| Metrics | recall@5, recall@50, hit@5, MRR@10 and nDCG@10 from [ranx](https://github.com/AmenRa/ranx); latency p50 and p95; cost |
| Significance | Paired Fisher randomization test on per-question nDCG@10, with wins/ties/losses |
| Hardware | One NVIDIA T4. Stages 1–8 ran on Kaggle; stages 9–13 ran on Modal, with some steps on a Mac (noted). |
| Code | Stages 1–6 at commit `41d7277` (Kaggle Version 2) and stages 7–8 at `18d76a5` (Version 4). The API was at `3134029` for stage 9, `31d5d93` for stages 11–12 and `4126bff` for stage 13. |

**About the labels.** MIRACL's annotators judged only some passages, and an unjudged passage counts as not relevant. About 27% of bge-m3's top-5 passages are unjudged, so some measured "misses" are really right answers. Every retrieval number here is a lower bound.

## Headline

| Held-out, 399 questions | nDCG@10 | recall@5 | recall@50 |
|---|---|---|---|
| BM25 (keywords only) | 0.5300 | 0.4870 | 0.9664 |
| bge-m3 vector search | 0.7429 | 0.7123 | 0.9932 |
| Hybrid (BM25 + bge-m3, RRF) | 0.6992 | 0.6823 | 0.9987 |
| **Hybrid + bge-reranker-v2-m3 (served)** | **0.8157** | **0.7885** | **0.9987** |
| Served on Modal, normal | 0.8160 | 0.7885 | 0.9987 |
| Served on Modal, bge-m3 down (e5 + SteadyVec translator) | 0.8161 | 0.7895 | 0.9978 |

- **Answers** come from claude-haiku-5-5, with citations.
  - claude-sonnet-5-6 judged 95.2% of held-out answers faithful to their passages, and 92.0% correctly cited.
  - Every reply with the evidence removed was a refusal (100%).
- **Speed:** a search takes 721 ms p50 on the server, and the reranker is 671 ms of that. An uncached chat takes about 4 s from Vietnam to us-east.
- **Reliability:**
  - The answer cache hit the maximum possible 78.7% and cut chat p50 from 4.32 s to 0.51 s.
  - With 30% of Qdrant and 30% of Claude calls failing, no request failed.
  - With 20 concurrent users, there were 0 errors but p50 rose to 13.6 s. One T4 tops out at about 1.2–1.4 answers a second.
  - With the embedding model down, retrieval quality was unchanged.

## Stages 1–8: search quality and answers

### 1. Metrics and labels

- Metrics come from ranx. A hand-written copy in `learn/metrics.py` is tested to give the same numbers.
- 91 of the 799 questions have more than 5 relevant passages, so even a perfect search tops out at **recall@5 = 0.9664**. nDCG@10 is the main metric because it rewards order and has no such ceiling.

### 2. A 100K-passage subset

Searching all 32.9M passages would mostly measure the hardware. The subset is built to stay hard:

- every labelled passage;
- up to 10 nearest sibling passages from each answer's article, so wrong passages from the right article compete;
- a seeded random fill.

All 32,893,221 passages were streamed, and 100,000 kept with **0 labelled passages missing**. There are 1,838 answer articles, 396 of which had fewer than 10 siblings. The build took 6 min 7 s on a Kaggle CPU.

### 3. Embeddings

| Model, T4, float16, batch 128 | Passages/s | Time | Peak GPU | nDCG@10 (exact, all 799) |
|---|---|---|---|---|
| BAAI/bge-m3 | 185.6 | 539 s | 2.79 GB | 0.7326 |
| intfloat/multilingual-e5-large | 180.5 | 554 s | 2.78 GB | 0.7236 |
| e5, without its `query: ` prefix | – | – | – | 0.6923 |

- bge-m3 became the main model and e5 the backup for stage 13.
- Dropping e5's required prefix costs about 0.03 nDCG@10 (0.7236 to 0.6923).
- recall@50 is about 0.99 for both models, so the right passage is almost always in the top 50. What's left to fix is the order, which is the reranker's job.

### 4. BM25, vector and hybrid search (held-out, exact search)

| Method | nDCG@10 | recall@50 | p50 | vs bge-m3 (W/T/L, p) |
|---|---|---|---|---|
| BM25 ([bm25s](https://github.com/xhluca/bm25s)) | 0.5300 | 0.9664 | 1.8 ms | 91/39/269, p < 0.0001 |
| bge-m3 | 0.7429 | 0.9932 | 14.8 ms | – |
| e5-large | 0.7223 | 0.9921 | 14.9 ms | 119/116/164, p = 0.024 |
| Hybrid RRF (k = 60) | 0.6992 | 0.9987 | 20.6 ms | 140/78/181, p = 0.0002 |

**A bad number, kept on purpose.** Hybrid search is significantly *worse* than bge-m3 alone at the top 10, because BM25 pulls weak passages up. It was kept for two reasons:

- It has the best recall@50, and the reranker only ever sees the top 50.
- Its BM25 half doesn't depend on any embedding model (stage 13).

### 5. HNSW in Qdrant

Every setting was tested against exact search. For each setting, the chosen ef is the smallest one whose tuning overlap@10 is at least 0.99.

| Setting | ef | overlap@10 | Held-out nDCG@10 | p50 | p95 |
|---|---|---|---|---|---|
| Exact | – | 1.0000 | 0.7429 | 37.0 ms | 38.4 ms |
| M8 | 128 | 0.9940 | 0.7380 | 2.07 ms | 2.43 ms |
| M16 | 64 | 0.9919 | 0.7407 | 1.90 ms | 2.31 ms |
| M32 | 64 | 0.9954 | 0.7410 | 2.00 ms | 2.28 ms |
| **M16, float16 (chosen)** | 64 | 0.9940 | 0.7426 | 1.73 ms | 1.93 ms |
| M16, int8 | 256 | 0.9870 | 0.7428 | 2.22 ms | 2.51 ms |

- The approximate index is about 21× faster than exact search and loses 0.0003 nDCG@10.
- **A bug in the measurement:** the sweep reported 1,137 MB on disk for M16. Measured by hand, it is 587 MB, so the sweep's disk sizes are wrong and are not used.

### 6. Why bge-m3 misses (tuning set)

- **The misses are mostly near misses.** 23 of the 400 questions have no relevant passage in the top 5. For 21 of them, the first relevant passage is within the top 50, where a reranker can reach it; 16 are at ranks 6–10.
- **BM25 rarely rescues them.** It hits 11 questions that bge-m3 misses, while bge-m3 hits 89 that BM25 misses.
- **The top 5 holds many unjudged passages:**

  | What the passage is | Share of bge-m3's top 5 |
  |---|---|
  | judged relevant | 35.0% |
  | unjudged, from the answer's article | 22.7% |
  | judged not relevant, from another article | 21.0% |
  | judged not relevant, from the answer's article | 16.6% |
  | unjudged, from another article | 4.9% |

  So many "wrong" passages are labelling gaps, not search errors.

### 7. Reranking the top 50 (bge-reranker-v2-m3, float16)

| Method | Held-out nDCG@10 | recall@5 | Tuning misses@5 | p50 | p95 |
|---|---|---|---|---|---|
| bge-m3 | 0.7429 | 0.7123 | 23 | – | – |
| bge-m3 + rerank | 0.8142 | 0.7869 | 18 | 866 ms | 968 ms |
| **Hybrid + rerank** | **0.8157** | 0.7885 | 18 | 826 ms | 956 ms |

- **The biggest single gain in the project:** +0.07 nDCG@10 over bge-m3 alone (212/108/79, p < 0.0001).
- **It also costs the most:** about 0.83 s per question on a T4 on Kaggle, 40 times the hybrid search itself (20.6 ms).
- Hybrid + rerank was chosen on the tuning set (0.7982 against 0.7951). The two are close.

### 8. Cited answers and refusals

Claude gets the reranked top 5 and must answer only from them. The reply is JSON (answer, citation numbers, refused or not), enforced by structured outputs. A third condition, "evidence removed", gives each question another question's passages, and the right reply is then a refusal.

| Held-out, 399 | claude-opus-5-6 | claude-haiku-5-5 (production) |
|---|---|---|
| Refused | 8.5% | 11.8% |
| Refused although a labelled relevant passage was in the top 5 | 25 | 38 |
| Answers citing a labelled relevant passage | 94.0% | 92.3% |
| Citations pointing at a passage it was given | 100% | 100% |
| Refused with the evidence removed (100 questions) | 100% | 100% |
| p50 per answer | 1.94 s | 1.05 s |
| Cost of 899 replies | 8.39 USD | 0.22 USD |

- Haiku is 38 times cheaper and almost twice as fast.
- It refuses more often: 38 times against 25, a relevant passage was there and it refused anyway.
- Stage 10 checks whether the answers are true.

## Stages 9–13: the service in production

```
question ─► FastAPI on Modal, one T4 ─► answer cache ── hit ──► reply (0.5 s)
                    │ miss
                    ├─► follow-up rewritten with the last 3 turns
                    ├─► bge-m3 ─► Qdrant Cloud HNSW, top 100 ─┐
                    │    └ if bge-m3 is down: e5 + SteadyVec   │
                    │      translator, into the same index ───┤
                    ├─► BM25, top 100 ─────────────────────────┴─► RRF ─► rerank top 50 ─► top 5
                    │                                                                       │
                    │              claude-haiku-5-5: streamed, cited answer, or a refusal ◄─┘
                    └─► one trace per request ─► Supabase Postgres
```

| Piece | Where it runs |
|---|---|
| API, bge-m3, the reranker, BM25 | Modal: one T4 in us-east, scaled to zero after 600 s idle, behind proxy auth |
| Vectors (100K, HNSW M16, float16) | Qdrant Cloud free cluster, AWS us-east-1 |
| Passages, BM25 index, users' key hashes | Modal Volume |
| Answers | claude-haiku-5-5 |
| Traces | Supabase Postgres, table `request_traces` |

### 9. The API: streaming, short chat history, a trace per request

- **Endpoints:**
  - `POST /search` returns the ranked passages.
  - `POST /chat` streams server-sent events: `meta`, then `token`, `citation`, `done` or `error`.
  - `GET /health`.
- **Users:**
  - Each of 20 dummy users has a random key, and the server stores only the keys' SHA-256 hashes.
  - Modal's proxy auth turns away any request without a token before a GPU starts.
- **Check:** all 399 held-out questions were sent through the deployed `/search`.

| | Stage 7 offline | Served on Modal |
|---|---|---|
| nDCG@10 | 0.8157 | 0.8160 |
| recall@50 | 0.9987 | 0.9987 |
| Top-5 overlap with stage 7 | – | 0.997 |
| Errors | – | 0 / 399 |

| Latency per search | p50 | p95 |
|---|---|---|
| Server total | 721 ms | 826 ms |
| of which the reranker | 671 ms (93%) | – |
| From the Mac in Vietnam | 1.03 s | 1.15 s |
| First cold start | 124.5 s | – |

- On Modal the reranker took 671 ms, against about 850 ms on Kaggle, 21% faster. The cause wasn't tested.
- A later cold start took 88.5 s.

### 10. Judging the answers

claude-sonnet-5-6 judged every Haiku reply, at a cost of 5.82 USD. It splits each answer into claims and checks each claim against the five passages and against the passages the answer cites. The judge is a stronger model than the answerer, so no model grades its own answers.

| | Held-out | Tuning |
|---|---|---|
| Faithful (every claim supported by a passage) | **95.2%** | 96.7% |
| Correctly cited (every claim supported by a passage it cites) | **92.0%** | 93.7% |
| Refusals judged answerable | 14 / 47 (29.8%) | – |
| Evidence-removed refusals judged answerable | 0 / 100 | – |

- Of the 29 unfaithful answers, 27 have exactly one unsupported claim. Most are small inferences such as "the 1975 film" or "it is no longer airing".
- Many of the wrong refusals are about dates, because the prompt gives no current date.
- All 19 answers with no labelled relevant passage in their top 5 were judged faithful, another sign of MIRACL's missing labels.
- Every reply and verdict can be browsed with filters in [`stage10_judge_haiku.html`](stage10_judge_haiku.html).
- **Not measured:** the 63 replies exported for hand labels were never labelled, so the judge's agreement with a person is unknown (see weaknesses).

### 11. Caching, timeouts, retries, rate limits

Tested on production, with traces in Supabase.

**Answer cache.** The test sent 150 chats drawn Zipf-style from 40 held-out questions: 32 distinct questions came up, and 33 requests were retyped (lowercase, no question mark, extra spaces).

| | Cache off | Cache on |
|---|---|---|
| Hit rate | – | 78.7% (118 / 150, the maximum: each question misses once) |
| Chat p50 from the Mac | 4.32 s | 0.505 s |
| Time to first token p50 | 3.82 s | 0.50 s |
| Haiku cost | 0.084 USD | 0.017 USD |

**Uncached chat.** From the traces, Haiku takes 2.84 s p50 and its first token arrives at 2.79 s. So the wait before the first token is Haiku thinking silently (effort medium), not writing.

**Rate limit.** One user sent a burst of 40 requests, against a limit of 30 a minute. They got 30 answers and 10 `429` responses with `Retry-After`.

**Faults.** A copy of the service failed 30% of Qdrant calls and 30% of Claude calls on purpose.

| | Searches | Chats |
|---|---|---|
| Requests | 60 | 10 |
| Failed for the user | **0** | **0** |
| Qdrant retries | 16 | 1 |
| Claude retries | – | 1 |
| p50 / p95 | 1.35 s / 1.76 s | 4.25 s / 5.64 s |

- Qdrant gets up to 3 retries and Claude 2, with exponential backoff and jitter starting at 0.2 s. They absorbed every failure, at about 0.35 s of extra latency.
- 10 chats is a small sample: 1 Claude retry is fewer than the roughly 4 that a 30% failure rate would predict.
- The embedding cache got 0 hits in this test. That is expected: an answer-cache hit returns before embedding, and the cache-off run skips both caches.

### 12. Load test

Each dummy user sent 5 uncached chats, one after another, to the production API from the Mac, with no retries on the client.

| Users | Requests | Errors | p50 | p95 | First token p50 | Answers / s |
|---|---|---|---|---|---|---|
| 1 | 5 | 0 | 3.99 s | 77.3 s* | 3.51 s | – |
| 10 | 50 | 0 | 6.40 s | 9.68 s | 5.87 s | 1.39 |
| 16 | 80 | 0 | 10.85 s | 12.96 s | 10.47 s | 1.35 |
| 20 | 100 | 0 | 13.62 s | 27.44 s | 13.27 s | 1.20 |

\* With 1 user, the first request waited 92 s outside the server, while the server itself took 3.4 s. A second cold start is the likely cause, but that wasn't confirmed. The other four requests took 3.7–4.4 s.

**Server time per step, p50 (ms):**

| Users | Embed | Rerank | Qdrant | Claude |
|---|---|---|---|---|
| 1 | 25 | 802 | 8.6 | 2,782 |
| 10 | 1,427 | 1,260 | 12.6 | 2,941 |
| 16 | 5,916 | 1,508 | 12.5 | 3,294 |
| 20 | 2,671 | 7,321 | 11.7 | 2,752 |

- **Waiting, not slower models.** Embedding and reranking share the one GPU, so their times grow with users, while Claude and Qdrant stay flat.
- **The ceiling.** Each answer needs about 0.83 s of the T4, so throughput stops at about 1 ÷ 0.83 s ≈ 1.2 answers a second, and extra users only queue.
- **Raising it, cheapest first:** less GPU per request (a smaller or shorter-input reranker), then batching, then more containers. More containers need chat history, caches and rate limits moved to a shared store first.
- **Postponed:** the re-index test (a second collection built behind the alias while traffic runs) was moved to a later experiment with a new embedding model. The code exists (`search/reindex.py`, `bench.py swap`) but wasn't measured.
- **Cost:** 0.13 USD of Haiku for all 235 chats.

### 13. Embedding-model outage with SteadyVec

bge-m3 was made to fail on every call. SteadyVec's `Embedder` switched to multilingual-e5-large and passed its vectors through an e5 → bge-m3 translator ([`QuerynAi/queryn-adapter-me5-large_to_bge-m3`](https://huggingface.co/QuerynAi/queryn-adapter-me5-large_to_bge-m3) at `753ba72`). The existing bge-m3 index kept serving with no re-index.

**First stage alone** (held-out, exact search, on the Mac):

| Question vectors | nDCG@10 |
|---|---|
| bge-m3 (normal) | 0.7429 |
| e5 → translator, with `query: ` prefix | **0.6963** (94% of normal) |
| e5 → translator, plain | 0.6588 |
| e5 untranslated, against the bge-m3 index, with / without prefix | 0.5801 / 0.5571 |
| BM25 only | 0.5299 |
| Hybrid, normal | 0.6994 |
| Hybrid, translated (plain) | 0.6773 |

- **Choosing the prefix.** It was picked on the tuning set, where translated nDCG@10 was 0.6747 with it against 0.6429 without, before any held-out run.
- **Against BM25:** translation wins 249, ties 29 and loses 121 (p < 0.0001).
- **Closeness to the real vector.** Translation raises the cosine to the real bge-m3 vector from 0.47 to 0.79. It takes 0.12 ms per question on CPU.
- **Untranslated e5 still works somewhat:** it scores above BM25 even though its vectors don't match the index, probably because both models share an XLM-RoBERTa base. That's significant only with the prefix (p = 0.017; without it, p = 0.19).

**Full production path on Modal** (hybrid, then rerank, 399 held-out):

| | Normal | bge-m3 down |
|---|---|---|
| Embedded by | bge-m3 × 399 | e5 → bge-m3 × 399 |
| Errors | 0 | 0 |
| recall@5 | 0.7885 | 0.7895 |
| recall@50 | 0.9987 | 0.9978 |
| nDCG@10 | 0.8160 | **0.8161** |
| Top-5 overlap with stage 7 | 0.997 | 0.988 |
| Embed p50 | 19.5 ms | 20.1 ms |

- **Why the outage cost nothing.** The translated vectors still bring the right passages into the top 50 (recall@50 0.9978), and the reranker reads the question's text, not its vector. The 6% first-stage loss disappears after reranking.
- **The service now falls back on its own** (commit `4126bff`). bge-m3 is retried every 60 s, `/health` reports which model is serving, and translated vectors are kept out of the embedding cache so they never outlive the outage.
- **Unexplained:** Qdrant's p50 was 145 ms in the normal run and 8.7 ms in the outage run, on the free cluster. Server totals of the two runs are therefore not compared.
- **Installing SteadyVec:** it requires Python 3.11. Installing it into the 3.10 environment pulled in 3.11-only dependencies that broke FastAPI, until they were pinned back. SteadyVec's own 94 tests pass on 3.10.

## Costs

| What | Claude API cost |
|---|---|
| Stage 8: claude-opus-5-6 answers, 899 replies | 8.39 USD |
| Stage 8 rerun: claude-haiku-5-5 answers, 899 replies | 0.22 USD |
| Stage 10: claude-sonnet-5-6 judge, every reply | 5.82 USD |
| Stage 11: cache test, both runs | 0.10 USD |
| Stage 12: load test, 235 chats | 0.13 USD |
| **Recorded total** | **14.66 USD** |

- **Not in the total:** the 10 fault-test chats and a handful of smoke-test chats, which aren't recorded in the results files. At about 0.0006 USD a chat, together they come to about a cent.
- **Modal GPU time** is billed separately, about 0.54 USD per hour while a T4 container is up, and isn't tallied here.
- **Free:** Kaggle, and the free tiers of Qdrant Cloud and Supabase.
- **In production**, one uncached Haiku chat costs about 0.0006 USD, and a cached one costs nothing.

## What is weak or unmeasured

- **The labels are incomplete.** About 27% of top-5 passages are unjudged, so every retrieval metric is a lower bound. Real gains may show up as "misses".
- **The judge isn't checked against a person.** The hand-label sheet (63 replies) was exported but never filled in, so the 95.2% faithfulness has no human agreement figure.
- **One GPU, one container.** Throughput tops out at about 1.2–1.4 answers a second, and at 20 users p95 is 27 s. Chat history, caches and rate limits live in the app's memory, so the service can't scale out as it stands.
- **The re-index under traffic wasn't measured** (stage 12, postponed).
- **Small samples in places:** 10 chats in the fault test, 5 requests at 1 user, 150 chats over 40 questions in the cache test.
- **Latency is measured from one place.** Client times include about 300 ms of Vietnam to us-east round trip. The 92 s wait at 1 user and Qdrant's 145 ms in one run were not explained.
- **The questions are simple.** All are single-turn MIRACL questions. The follow-up rewriting was spot-checked, not scored.

## What came out of it

1. **The reranker earns the most and costs the most.** It adds +0.07 nDCG@10 and takes 93% of server time. It is the first place to spend effort on latency or throughput.
2. **Hybrid search can lose at the top 10 and still be right to keep.** Judge a first stage by what the next stage needs: recall@50 for the reranker, and independence from the embedding model for outages.
3. **Measure each step under load.** Comparing a step's time at 1 user and at N users tells queueing (embed, rerank) apart from a slow model (Claude stays flat).
4. **Measure your own measuring tools.** The HNSW sweep's disk sizes were wrong, and only a hand check caught it.
5. **A translator plus a reranker makes an embedding outage invisible here.** That holds while the translated first stage keeps recall@50 high. It would show if the reranker were removed or the top 50 got smaller.
6. **Choose on tuning, report on held-out.** Every setting (ef, the fusion method, the e5 prefix) was picked on the 400 tuning questions before the 399 held-out ones were looked at.

## Next experiments

Logged for later, outside this report:

- benchmark smaller and faster rerankers;
- cap the passage length fed to the reranker;
- TensorRT or ONNX for the reranker, and an int8 cascade;
- late interaction;
- practice production reliability testing;
- re-index under live traffic with a new embedding model, using SteadyVec.
