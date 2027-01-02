"""The steadyRAG API on Modal: one GPU (a T4) holding bge-m3 and the reranker, scaled to zero when idle.

Where things live:
- Code: the GitHub repo at a pinned commit, cloned into the image (push before deploying).
- Models: bge-m3, the reranker and, for a bge-m3 outage, multilingual-e5-large and SteadyVec's
  e5 -> bge-m3 translator, downloaded into the image at their pinned revisions, so a cold start
  reads them from disk.
- Passages, the BM25 index and the dummy users' key hashes: the Modal Volume `steadyrag-data`,
  mounted at /data in the same layout as data/ in the repo.
- Vectors: Qdrant Cloud, filled by `python -m steadyrag.search.reindex ... --url <cluster URL>`.
- Secrets: the Modal Secret `steadyrag` holds STEADYRAG_QDRANT_URL, QDRANT_API_KEY,
  ANTHROPIC_API_KEY, STEADYRAG_ADMIN_KEY and, for traces in Postgres, DATABASE_URL.

Proxy auth is on: Modal turns away any request without a proxy auth token (headers Modal-Key
and Modal-Secret, from MODAL_PROXY_KEY and MODAL_PROXY_SECRET in the clients) before a GPU
container starts, so a stray request costs nothing. The users' API keys are checked behind it.

One container only: chat history, caches and rate limits live in the app's memory, so a
second container would not know a session's earlier turns.

A second copy with injected failures runs as its own app beside the real one (its own
container and URL; stop it afterwards). Stage 11's fault test, and stage 13's bge-m3 outage:
  STEADYRAG_APP=steadyrag-faults STEADYRAG_FAULTS=qdrant:0.3,llm:0.3 modal deploy deploy/modal_app.py
  STEADYRAG_APP=steadyrag-outage STEADYRAG_FAULTS=embed:1 modal deploy deploy/modal_app.py
  modal app stop steadyrag-faults

Phase 1's documents are served the same way, as their own app with their own collection, after
deploy/modal_documents.py has loaded them. STEADYRAG_GPU picks the GPU (T4 unless set):
  STEADYRAG_APP=steadyrag-documents STEADYRAG_KIND=documents modal deploy deploy/modal_app.py

Usage (from the repo root, after `modal token new`):
  modal deploy deploy/modal_app.py                          # code at the local HEAD commit
  STEADYRAG_COMMIT=<sha> modal deploy deploy/modal_app.py   # or a named commit
"""

import os
import subprocess

import modal

REPO = "https://github.com/Pranab1011/steadyRAG"
DATA_DIR = "/data"
HF_HOME = "/models"

if modal.is_local():
    COMMIT = os.environ.get("STEADYRAG_COMMIT") or subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
else:
    COMMIT = os.environ.get("STEADYRAG_COMMIT", "")
APP_NAME = os.environ.get("STEADYRAG_APP", "steadyrag")
FAULTS = os.environ.get("STEADYRAG_FAULTS", "")
KIND = os.environ.get("STEADYRAG_KIND", "passages")
GPU = os.environ.get("STEADYRAG_GPU", "T4")


def download_models():
    """Load every model once on the CPU so its files land in the image's Hugging Face cache."""
    from steadyrag.chunking import count_tokens
    from steadyrag.embed import load_encoder
    from steadyrag.outage import load_translator
    from steadyrag.search.rerank import RERANKER, load_reranker
    from steadyrag.service.retrieval import BACKUP_MODEL, EMBEDDING_MODEL

    load_encoder(EMBEDDING_MODEL, "cpu")
    load_encoder(BACKUP_MODEL, "cpu")
    load_reranker(RERANKER, "cpu")
    load_translator()
    count_tokens("the tokenizer that measures the documents' token budget")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        f"git clone {REPO} /repo && git -C /repo checkout {COMMIT}",
        "pip install -e '/repo[embed,service,postgres,outage]'",
    )
    .env({"HF_HOME": HF_HOME, "STEADYRAG_DATA_DIR": DATA_DIR, "STEADYRAG_COMMIT": COMMIT})
    .run_function(download_models)
)

app = modal.App(APP_NAME, image=image)
data = modal.Volume.from_name("steadyrag-data", create_if_missing=True)


@app.function(
    gpu=GPU,
    volumes={DATA_DIR: data},
    secrets=[modal.Secret.from_name("steadyrag")],
    env={"STEADYRAG_KEYS_FILE": f"{DATA_DIR}/keys/keys.json", "STEADYRAG_APP": APP_NAME, "STEADYRAG_FAULTS": FAULTS,
         "STEADYRAG_KIND": KIND},
    max_containers=1,
    scaledown_window=600,  # idle seconds billed before the GPU is released; fewer cold starts
    startup_timeout=600,  # two models, the BM25 index, 100K passages and a warm-up query
    timeout=600,
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app(requires_proxy_auth=True)
def api():
    from steadyrag.service.app import create_app
    from steadyrag.service.config import Settings

    return create_app(Settings.from_env())
