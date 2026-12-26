"""Split questions into a tuning set and a held-out set, the same way on every run.

Each question ID is hashed with a fixed salt and the IDs are ordered by hash; the
first `n_tune` go to tuning. The split depends only on the IDs, not on file order,
random state or the machine, and adding questions later does not move existing ones
between sets unless they cross the cut.
"""

import hashlib

SALT = "steadyrag-split-v1"


def _key(query_id: str) -> str:
    return hashlib.sha256(f"{SALT}:{query_id}".encode()).hexdigest()


def split_questions(query_ids, n_tune: int) -> tuple[list[str], list[str]]:
    """Return (tuning IDs, held-out IDs), each in hash order."""
    ordered = sorted(set(query_ids), key=_key)
    if not 0 < n_tune < len(ordered):
        raise ValueError(f"n_tune must be between 1 and {len(ordered) - 1}, got {n_tune}")
    return ordered[:n_tune], ordered[n_tune:]
