"""steadyRAG: retrieval-augmented generation, measured stage by stage."""

import os

# bm25s imports JAX for its top-k selection when JAX is installed (it is on Kaggle). On a GPU host
# JAX then reserves most of the GPU's memory, and torch in the same or another process fails with
# CUBLAS_STATUS_ALLOC_FAILED. BM25 top-k runs fine on the CPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
