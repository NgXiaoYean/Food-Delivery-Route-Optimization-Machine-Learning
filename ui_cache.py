"""Bounded UI caches with file-version keys and isolated result copies."""
from pathlib import Path
from threading import RLock

import pandas as pd
import streamlit as st

# Cached policies contain per-trip tracking state. Serialize cache misses so
# simultaneous visitors cannot interleave updates to those shared closures.
_ROUTE_LOCK = RLock()


def file_versions(paths):
    versions = []
    for path in sorted({Path(p).resolve() for p in paths}):
        try:
            stat = path.stat()
            versions.append((str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
        except FileNotFoundError:
            versions.append((str(path), None, None, None))
    return tuple(versions)


def app_versions(root, model_directories):
    """Cheap metadata checks, including new/deleted checkpoints and source edits."""
    root = Path(root)
    paths = [root / "data/dataset_clean.csv"]
    for directory in ("", "compare", "dqn", "d3qn", "q_learning", "pages"):
        paths.extend((root / directory).glob("*.py"))
    for directory in model_directories:
        for pattern in ("*.pt", "*.pkl", "*.json", "*.csv"):
            paths.extend((root / directory).glob(pattern))
    return file_versions(paths)


@st.cache_data(show_spinner=False, max_entries=128, ttl=3600)
def route_result(namespace, versions, request, _compute):
    """Caller supplies a complete key; Streamlit returns a separate result copy.

    Exclude the callback (which captures model objects) from hashing. Its data,
    model, code versions and all trip inputs MUST be represented in the key.
    Nothing is persisted to disk; older entries expire or are evicted.
    """
    with _ROUTE_LOCK:
        return _compute()


@st.cache_data(show_spinner=False, max_entries=128)
def _read_csv(path, versions, options):
    return pd.read_csv(path, **options)


def read_csv(path, **options):
    path = str(Path(path).resolve())
    return _read_csv(path, file_versions([path]), options)
