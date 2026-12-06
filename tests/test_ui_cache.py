"""Caching must save work without returning stale or shared mutable results."""
import os
from unittest.mock import Mock

import pytest

from ui_cache import app_versions, file_versions, read_csv, route_result


@pytest.fixture(autouse=True)
def fresh_routes():
    route_result.clear()
    yield
    route_result.clear()


def test_repeat_route_reuses_work_and_returns_independent_copy():
    compute = Mock(return_value={"trail": [[1, 2]], "reward": 3})
    first = route_result("trip", (), {"seed": 1, "model": "A"}, compute)
    first["trail"][0][0] = 99
    again = route_result("trip", (), {"seed": 1, "model": "A"}, compute)
    assert again["trail"] == [[1, 2]]
    assert compute.call_count == 1


@pytest.mark.parametrize("changed", [
    {"seed": 2}, {"model": "B"}, {"scenario": "dynamic"},
    {"setup": {"traffic": 3}}, {"stage": "early"},
])
def test_changed_trip_or_model_recomputes(changed):
    request = dict(seed=1, model="A", scenario="normal", setup={"traffic": 0}, stage="best")
    compute = Mock(return_value={"result": 1})
    route_result("trip", (), request, compute)
    route_result("trip", (), {**request, **changed}, compute)
    assert compute.call_count == 2


def test_model_data_and_code_changes_invalidate_routes(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    files = [tmp_path / "data/dataset_clean.csv", tmp_path / "models/model.pt", tmp_path / "env.py"]
    for file in files:
        file.write_text("old")
    compute = Mock(return_value={"result": 1})
    route_result("trip", app_versions(tmp_path, ["models"]), {}, compute)
    for i, file in enumerate(files):
        stat = file.stat()
        file.write_text("new")
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + (i + 1) * 1000000))
        route_result("trip", app_versions(tmp_path, ["models"]), {}, compute)
    assert compute.call_count == 4
    (tmp_path / "models/added.pt").write_text("new")
    route_result("trip", app_versions(tmp_path, ["models"]), {}, compute)
    assert compute.call_count == 5
    (tmp_path / "models/added.pt").unlink()
    assert file_versions([tmp_path / "models/added.pt"])[0][1] is None


def test_result_csv_refreshes_and_is_not_shared(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("reward\n1\n")
    first = read_csv(path)
    first.loc[0, "reward"] = 99
    assert read_csv(path).loc[0, "reward"] == 1
    stat = path.stat()
    path.write_text("reward\n2\n")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
    assert read_csv(path).loc[0, "reward"] == 2


def test_failed_computation_is_not_saved():
    compute = Mock(side_effect=[ValueError("invalid trip"), {"ok": True}])
    with pytest.raises(ValueError):
        route_result("trip", (), {}, compute)
    assert route_result("trip", (), {}, compute) == {"ok": True}
    assert compute.call_count == 2
