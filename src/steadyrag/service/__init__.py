"""Stage 9 onwards: the chat service.

A FastAPI app (app.py) answers questions over the 100K subset: hybrid retrieval
(BM25 + bge-m3 on Qdrant HNSW), bge-reranker-v2-m3 over the top 50, and a cited answer
streamed from Claude over the top 5. Every setting comes from environment variables
(config.py), so the same code runs on a laptop, in a notebook or on a cloud host.

Run it with `python -m steadyrag.service`.
"""
