"""Datasets: manifests in datasets/*.toml describe where each corpus comes from."""

import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = REPO_ROOT / "datasets"
# Set STEADYRAG_DATA_DIR to keep data elsewhere, e.g. on Google Drive in Colab.
DATA_DIR = Path(os.environ.get("STEADYRAG_DATA_DIR", REPO_ROOT / "data"))


def load_manifest(name: str) -> dict:
    """Read datasets/<name>.toml."""
    path = MANIFEST_DIR / f"{name}.toml"
    if not path.exists():
        known = sorted(p.stem for p in MANIFEST_DIR.glob("*.toml"))
        raise FileNotFoundError(f"No manifest {path.name}. Known datasets: {known}")
    with path.open("rb") as f:
        return tomllib.load(f)


def dataset_dir(name: str) -> Path:
    """Where a dataset's downloaded and processed files live (git-ignored)."""
    return DATA_DIR / name
