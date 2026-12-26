"""Download one file listed in a dataset manifest and check its SHA-256.

Usage: python -m steadyrag.datasets.fetch <dataset> <file-key>
If the manifest has no sha256 yet, the computed one is printed so it can be pinned.
"""

import hashlib
import shutil
import sys
import urllib.request

from steadyrag.datasets import dataset_dir, load_manifest


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dataset: str, key: str):
    manifest = load_manifest(dataset)
    files = manifest.get("files", {})
    if key not in files:
        raise KeyError(f"{dataset} has no file {key!r}. Known: {sorted(files)}")
    entry = files[key]
    target = dataset_dir(dataset) / entry["path"]
    expected = entry.get("sha256") or None

    if target.exists() and expected and sha256_of(target) == expected:
        print(f"Already present and verified: {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(entry["url"], timeout=60) as resp, open(partial, "wb") as out:
        shutil.copyfileobj(resp, out)

    actual = sha256_of(partial)
    if expected and actual != expected:
        partial.unlink()
        raise ValueError(f"Checksum mismatch for {key}: expected {expected}, got {actual}")
    partial.replace(target)

    print(f"Saved {target} ({target.stat().st_size:,} bytes)")
    if not expected:
        print(f'sha256 not pinned yet. Add to the manifest: sha256 = "{actual}"')
    return target


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    fetch(sys.argv[1], sys.argv[2])
