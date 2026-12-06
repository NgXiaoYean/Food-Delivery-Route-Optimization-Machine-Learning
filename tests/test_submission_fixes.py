"""Regression checks for experiment provenance and fair held-out comparisons."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from compare.part_a_comparison import evaluate_one, TABULAR_NAME
from d3qn.ensemble_multi import artifact_prefix
from d3qn.tune_single_shortlist import validate_run_cache, _search_worker, _final_seed_worker
from missing_data_study import transform_strategy, compare_strategies
from q_learning.q_learning_pipeline import TabularQLearningAgent
from env import load_orders


def test_ensemble_budgets_match_report_names_without_overwriting_500():
    assert artifact_prefix(500) + "_summary.csv" == "ensemble_summary.csv"
    assert artifact_prefix(2000) + "_summary.csv" == "2000trips_ensemble_summary.csv"
    assert artifact_prefix(2000) + "_comparison.png" == "2000trips_ensemble_comparison.png"
    assert artifact_prefix(2000, "_default") == "2000trips_ensemble_default"
    with pytest.raises(ValueError):
        artifact_prefix(0)


def test_run_cache_rejects_changed_or_unverified_protocol(tmp_path):
    protocol = {"settings": {"gamma": 0.9}, "eval_episodes": 500, "data_sha256": "a"}
    validate_run_cache(tmp_path, protocol)
    validate_run_cache(tmp_path, protocol)
    original = (tmp_path / "run_protocol.json").read_bytes()
    for change in ({"eval_episodes": 40}, {"settings": {"gamma": 0.95}}, {"data_sha256": "b"}):
        with pytest.raises(ValueError, match="differs"):
            validate_run_cache(tmp_path, {**protocol, **change})
    assert (tmp_path / "run_protocol.json").read_bytes() == original
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "old.csv").write_text("old")
    with pytest.raises(ValueError, match="Legacy"):
        validate_run_cache(legacy, protocol)


def test_workers_validate_config_before_cached_early_return(tmp_path):
    cfg = {"gamma": 0.95}
    torch.save({"config": {"gamma": 0.9}}, tmp_path / "d3qn_search_cfg1.pt")
    (tmp_path / "d3qn_search_cfg1.json").write_text("{}")
    with pytest.raises(ValueError, match="config mismatch"):
        _search_worker(("d3qn", 1, {}, cfg, str(tmp_path), 500))
    torch.save({"config": {"gamma": 0.9}}, tmp_path / "d3qn_tuned_seed0.pt")
    (tmp_path / "d3qn_test_seed0.csv").write_text("model\nx")
    (tmp_path / "d3qn_test_seed0_episodes.csv").write_text("seed\n0")
    with pytest.raises(ValueError, match="config mismatch"):
        _final_seed_worker(("d3qn", 0, cfg, str(tmp_path), 500))


def sample_data():
    n = 100
    df = pd.DataFrame(dict(distance_km=np.arange(n) / 10 + 1,
        Road_traffic_density=["Low", "High"] * 50, weather_clean=["Sunny"] * n,
        multi_num=[1.] * n, age_num=np.arange(n) % 20 + 20., rating_num=[4.] * n,
        time_taken=np.arange(n) / 2 + 10, City=["A"] * n, order_hour=[18.] * n))
    df.loc[[0, 5, 10, 15], "age_num"] = np.nan
    df.loc[[1, 6], "Road_traffic_density"] = None
    return df


@pytest.mark.parametrize("strategy", ["global", "pattern"])
def test_imputation_never_learns_from_test_rows(strategy):
    train = sample_data().iloc[:20].copy()
    test = sample_data().iloc[20:24].copy()
    test["age_num"] = [np.nan, 9999., 9999., 9999.]
    test["Road_traffic_density"] = None
    test["City"] = "unseen"
    transformed = transform_strategy(test, train, strategy)
    assert transformed.loc[20, "age_num"] == train.age_num.median()
    assert transformed.Road_traffic_density.eq(train.Road_traffic_density.mode().iloc[0]).all()
    altered = test.copy()
    altered["time_taken"] = 999999.
    pd.testing.assert_frame_equal(transformed.drop(columns="time_taken"),
        transform_strategy(altered, train, strategy).drop(columns="time_taken"))


def test_missing_data_scores_share_heldout_rows_and_do_not_refit_on_labels():
    data = sample_data()
    summary, predictions, manifest = compare_strategies(data)
    assert not set(manifest["train_row_ids"]) & set(manifest["test_row_ids"])
    ids = predictions.groupby("strategy").row_id.apply(list)
    assert all(value == ids.iloc[0] for value in ids)
    changed = data.copy()
    changed.loc[manifest["test_row_ids"], "time_taken"] += 1000
    _, changed_predictions, _ = compare_strategies(changed)
    np.testing.assert_allclose(predictions.predicted, changed_predictions.predicted)
    assert summary.common_test_rows.nunique() == 1
    assert summary.loc[0, "test_coverage_pct"] <= summary.loc[1, "test_coverage_pct"]


@pytest.mark.parametrize("rule", ["greedy", "safe"])
def test_identical_tabular_and_neural_q_values_produce_identical_routes(rule):
    class FixedNet(torch.nn.Module):
        def forward(self, states):
            return torch.tensor([[4., 3., 2., 1.]]).repeat(len(states), 1)
    agent = TabularQLearningAgent()
    from collections import defaultdict
    agent.q_table = defaultdict(lambda: np.array([4., 3., 2., 1.]))
    orders = load_orders(Path(__file__).resolve().parents[1] / "data/dataset_clean.csv").iloc[:30]
    common = dict(training_seed=0, partition="validation", episodes=3, action_rule=rule)
    tabular = evaluate_one(agent, orders, 10., name=TABULAR_NAME, **common)
    neural = evaluate_one(FixedNet(), orders, 10., name="DQN", **common)
    for left, right in zip(tabular, neural):
        for key in ("reward", "steps", "delivered", "elapsed_min", "hotspot_steps"):
            assert left[key] == right[key]


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("multi", [False, True])
def test_training_loops_use_tested_bellman_helper(double, multi):
    from unittest.mock import patch
    from d3qn import d3qn_multi, d3qn_pipeline
    from env import DeliveryEnv
    from env_multi import MultiDeliveryEnv
    orders = load_orders(Path(__file__).resolve().parents[1] / "data/dataset_clean.csv").iloc[:30]
    cfg = dict(d3qn_multi.BASE_CFG, lr=.001, gamma=.95, hidden=16,
        dropout=.1, weight_decay=0., tau=.02, dueling=True, double=double,
        seed=0, episodes=2, batch_size=2, warmup=2, buffer_size=20)
    module = d3qn_multi if multi else d3qn_pipeline
    env = (MultiDeliveryEnv if multi else DeliveryEnv)(orders, max_steps=5)
    train = module.train_agent if multi else module.train_d3qn
    with patch.object(module, "bellman_targets", wraps=module.bellman_targets) as targets:
        result = train(env, cfg)
    assert targets.call_count > 0
    assert all(call.kwargs["double"] == double for call in targets.call_args_list)
    assert all(torch.isfinite(p).all() for p in result[0].parameters())
