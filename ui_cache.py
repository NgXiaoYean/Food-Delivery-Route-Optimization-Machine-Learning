"""Bounded UI caches with file-version keys and isolated result copies."""
import json
from pathlib import Path
from threading import RLock
import urllib.request

import pandas as pd
import streamlit as st

# Cached policies contain per-trip tracking state. Serialize cache misses so
# simultaneous visitors cannot interleave updates to those shared closures.
_ROUTE_LOCK = RLock()
_OSRM_LOCK = RLock()
_OSRM_CACHE_PATH = Path(__file__).resolve().parent / "data" / "osrm_road_cache.json"
_OSRM_MEM: dict[str, list[list[float]]] | None = None


def _load_osrm_disk_cache() -> dict[str, list[list[float]]]:
    global _OSRM_MEM
    if _OSRM_MEM is None:
        try:
            _OSRM_MEM = json.loads(_OSRM_CACHE_PATH.read_text(encoding="utf-8")) if _OSRM_CACHE_PATH.is_file() else {}
        except Exception:
            _OSRM_MEM = {}
    return _OSRM_MEM


def fetch_osrm_road_cached(waypoints, timeout: float = 8.0):
    """Fetch real road geometry via OSRM (overview=simplified) with persistent local disk cache.

    Only genuine OSRM road responses are cached; offline/timeout fallbacks are returned
    without poisoning the cache so they recover automatically when OSRM responds.
    """
    if len(waypoints) < 2:
        return [list(pt) for pt in waypoints]
    coord_str = ";".join(f"{float(lon):.5f},{float(lat):.5f}" for lat, lon in waypoints)
    with _OSRM_LOCK:
        cache = _load_osrm_disk_cache()
        if coord_str in cache:
            return [list(pt) for pt in cache[coord_str]]

    url = f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=simplified&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FoodDeliveryRouteApp/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("code") == "Ok" and data.get("routes"):
                coords = [[round(float(c[1]), 6), round(float(c[0]), 6)] for c in data["routes"][0]["geometry"]["coordinates"]]
                if len(coords) >= 2:
                    with _OSRM_LOCK:
                        cache = _load_osrm_disk_cache()
                        cache[coord_str] = coords
                        try:
                            if len(cache) <= 2000:
                                _OSRM_CACHE_PATH.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
                        except OSError:
                            pass
                    return [list(pt) for pt in coords]
    except Exception:
        pass
    return [list(pt) for pt in waypoints]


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


@st.cache_data(show_spinner=False, max_entries=4)
def _load_orders_cached(path, versions):
    from env import load_orders
    return load_orders(Path(path))


def load_orders_cached(path):
    """Cached wrapper around env.load_orders so 45k rows parse once across all pages."""
    resolved = str(Path(path).resolve())
    return _load_orders_cached(resolved, file_versions([resolved]))
