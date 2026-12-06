"""Unit tests for the DQN Part B search (random search, successive halving, ensemble weights).

Run from the project root:
    python -B -m pytest tests/test_dqn_part_b.py -q
"""
import random
import unittest

import numpy as np
import torch

from dqn.part_b_refine import (BASELINE_TRIAL, QUICK, SEARCH_SPACE, RunSettings, grid_run_count,
                               make_config, make_ensemble_policy, sample_trial, sample_trials,
                               successive_halving, train_dqn, weight_grid)
from dqn.dqn_v2 import OBS_DIM, QNetwork
from dqn.dqn_v3 import OBS_DIM_V3
from env import DeliveryEnv
import pandas as pd


def tiny_orders(n=40):
    return pd.DataFrame(dict(traffic=[1] * n, weather=[0] * n, multi=[0] * n,
                             time_taken=[30.0] * n, distance_km=np.linspace(1, 8, n)))


class SearchSpaceTests(unittest.TestCase):
    def test_trials_are_reproducible_and_inside_the_space(self):
        first = sample_trials(10, seed=3)
        self.assertEqual(first, sample_trials(10, seed=3))
        self.assertNotEqual(first, sample_trials(10, seed=4))
        for trial in first.values():
            self.assertEqual(set(trial), set(SEARCH_SPACE))
            for name, (kind, *spec) in SEARCH_SPACE.items():
                if kind == "choice":
                    self.assertIn(trial[name], spec[0])
                else:
                    self.assertTrue(spec[0] * 0.99 <= trial[name] <= spec[1] * 1.01, (name, trial[name]))

    def test_trials_use_plain_python_types_so_the_checkpoint_loads_safely(self):
        # torch.load(..., weights_only=True) in app.py rejects numpy scalars in the saved config.
        cfg = make_config(sample_trial(random.Random(0)), episodes=100)
        for key, value in cfg.items():
            self.assertIn(type(value), (bool, int, float, str), key)

    def test_search_includes_regularisation_and_double_dqn(self):
        self.assertIn("weight_decay", SEARCH_SPACE)
        self.assertIn(0.0, SEARCH_SPACE["weight_decay"][1])  # "no regularisation" stays a candidate
        self.assertIn("double_dqn", SEARCH_SPACE)
        self.assertGreater(grid_run_count(), 1000)  # random search is far smaller than a grid

    def test_epsilon_decay_scales_with_the_budget(self):
        self.assertEqual(make_config(BASELINE_TRIAL, 4000)["eps_decay_episodes"], 2000)
        self.assertEqual(make_config(BASELINE_TRIAL, 1000)["eps_decay_episodes"], 500)

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            RunSettings(trials=2, finalists=3)
        with self.assertRaises(ValueError):
            RunSettings(seeds=(1, 1))
        with self.assertRaises(ValueError):
            RunSettings(weight_step=0.3)


class SuccessiveHalvingTests(unittest.TestCase):
    def test_keeps_best_and_drops_weak_trials_early(self):
        quality = {"a": 30.0, "b": 5.0, "c": 20.0, "d": 25.0}
        calls = []

        def score_round(names, episodes):
            calls.append((sorted(names), episodes))
            return {n: dict(trial=n, success_rate=1.0, avg_reward=quality[n]) for n in names}

        finalists, rows = successive_halving({n: {} for n in quality}, score_round, (100, 200), keep=1)
        self.assertEqual(finalists, ["a"])
        self.assertEqual(calls[0], (["a", "b", "c", "d"], 100))
        self.assertEqual(calls[1], (["a", "d"], 200))  # the weaker half never gets the longer budget
        self.assertEqual(sum(r["promoted"] for r in rows if r["rung"] == 0), 2)

    def test_delivery_success_outranks_reward(self):
        def score_round(names, episodes):
            return {"safe": dict(success_rate=1.0, avg_reward=10.0),
                    "risky": dict(success_rate=0.9, avg_reward=50.0)}

        finalists, _ = successive_halving({"safe": {}, "risky": {}}, score_round, (10,), keep=1)
        self.assertEqual(finalists, ["safe"])


class EnsembleAndTrainingTests(unittest.TestCase):
    def test_weight_grid_sums_to_one_and_always_uses_the_tuned_model(self):
        grid = weight_grid(0.1)
        self.assertEqual(len(grid), 55)
        for w in grid:
            self.assertAlmostEqual(sum(w), 1.0)
            self.assertGreater(w[2], 0)

    def test_ensemble_rejects_weights_that_do_not_sum_to_one(self):
        nets = (QNetwork(obs_dim=OBS_DIM), QNetwork(obs_dim=OBS_DIM_V3), QNetwork(obs_dim=OBS_DIM_V3))
        with self.assertRaises(ValueError):
            make_ensemble_policy(*nets, 0.5, 0.5, 0.5)

    def test_short_training_run_is_reproducible(self):
        torch.set_num_threads(1)
        cfg = {**make_config(dict(BASELINE_TRIAL, weight_decay=1e-4, double_dqn=True), episodes=8),
               "warmup": 16, "batch_size": 8, "target_update_steps": 20, "hidden": 16}
        nets = []
        for _ in range(2):
            env = DeliveryEnv(tiny_orders(), max_steps=10)
            net, rewards = train_dqn(env, cfg, seed=5)
            self.assertEqual(len(rewards), 8)
            nets.append(net)
        for a, b in zip(nets[0].parameters(), nets[1].parameters()):
            torch.testing.assert_close(a, b)

    def test_quick_settings_are_valid(self):
        self.assertLess(QUICK.final_episodes, RunSettings().final_episodes)


if __name__ == "__main__":
    unittest.main()
