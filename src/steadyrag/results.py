"""Saved experiment results, and whether a saved one is still valid.

Each results file stores the `inputs` that produced it: the subset checksum and every
setting. A notebook section skips its experiment when the saved inputs equal the
current ones, so rerunning the notebook costs nothing until something changes.
"""

import json
from pathlib import Path


def load_if_fresh(path: Path, inputs: dict) -> dict | None:
    """The saved result at `path` if it was produced from exactly `inputs`, else None."""
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    return saved if saved.get("inputs") == inputs else None


def save(path: Path, inputs: dict, result: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    full = {"inputs": inputs, **result}
    path.write_text(json.dumps(full, indent=2) + "\n")
    return full
