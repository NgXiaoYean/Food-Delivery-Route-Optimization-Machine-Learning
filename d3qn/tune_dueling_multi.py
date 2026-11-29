"""Part B tuning for standalone Dueling DQN on the multi-delivery task.

Uses the same eight sampled configurations, train/validation/test split, episode
budget, and validation reward selection rule as d3qn_multi.py's D3QN Part B.
Only the Double-DQN switch changes (double=False). Workers write separate files
so configurations and final seeds may run in parallel without CSV races.

Run from the project root:
    python d3qn/tune_dueling_multi.py --config 1   # repeat for 1..8
    python d3qn/tune_dueling_multi.py --select
    python d3qn/tune_dueling_multi.py --seed 0     # repeat for 0..4
    python d3qn/tune_dueling_multi.py --summary
"""

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import pandas as pd
import torch

import d3qn_multi as dm
from env_multi import evaluate_multi

OUT = BASE_DIR / "d3qn" / "result_multi" / "dueling_part_b"
N_CONFIGS = 8
N_SEEDS = 5
FLAGS = {"dueling": True, "double": False}
SCENARIOS = (("normal test", "test_env"),
             ("new order mid-trip", "dynamic_env"),
             ("unseen hotspot map", "unseen_map_env"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def search_one(config_id):
    candidates = dm.sample_configs(N_CONFIGS)
    if not 1 <= config_id <= len(candidates):
        raise ValueError(f"config must be 1..{len(candidates)}")
    hp = candidates[config_id - 1]
    cfg = {**dm.BASE_CFG, **hp, **FLAGS, "abort_if_failing": True}
    model_path = OUT / f"search_config_{config_id}.pt"
    result_path = OUT / f"search_config_{config_id}.json"
    if result_path.exists():
        print(f"Already complete: {result_path}", flush=True)
        return
    t0 = time.time()
    if model_path.exists():
        net, saved_cfg = dm.load_model(model_path)
        if saved_cfg != cfg:
            raise ValueError(f"Saved settings differ: {model_path}")
        completed = None  # A resumed checkpoint does not record how many episodes ran.
    else:
        ctx = dm.make_context(False)
        net, rewards, _ = dm.train_agent(ctx["factory"](), cfg, verbose=True)
        completed = len(rewards)
        dm.save_model(net, cfg, model_path)
    ctx = dm.make_context(False)
    res = evaluate_multi(dm.make_policy(net), ctx["val_env"], dm.EVAL_EPISODES,
                         f"Dueling DQN config {config_id}", dm.VAL_SEED_OFFSET)
    record = {"config_id": config_id, **hp, **FLAGS,
              "completed_episodes": completed, "train_and_eval_s": round(time.time() - t0, 1),
              **{key: value for key, value in res.items() if key != "agent"}}
    _write_json(result_path, record)
    print(f"Config {config_id}: validation reward {res['avg_reward']:.3f}, "
          f"success {res['success_rate']:.1%}, on-time {res['on_time_order_rate']:.1%}", flush=True)


def select_best():
    paths = [OUT / f"search_config_{i}.json" for i in range(1, N_CONFIGS + 1)]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Finish all eight configurations first: {missing}")
    results = pd.DataFrame([json.loads(path.read_text(encoding="utf-8")) for path in paths])
    results = results.sort_values(["avg_reward", "config_id"], ascending=[False, True])
    results.to_csv(OUT / "search_summary.csv", index=False)
    winner = results.iloc[0]
    hp = dm.sample_configs(N_CONFIGS)[int(winner["config_id"]) - 1]
    best = {**hp, **FLAGS}
    _write_json(OUT / "best_config.json", best)
    print(f"Selected config {int(winner['config_id'])} by validation reward "
          f"{winner['avg_reward']:.3f}: {best}", flush=True)


def final_seed(seed):
    if not 0 <= seed < N_SEEDS:
        raise ValueError(f"seed must be 0..{N_SEEDS - 1}")
    best_path = OUT / "best_config.json"
    if not best_path.exists():
        raise FileNotFoundError("Run --select after all eight search configurations finish")
    best = json.loads(best_path.read_text(encoding="utf-8"))
    if best["dueling"] is not True or best["double"] is not False:
        raise ValueError("The selected model must be standalone Dueling DQN")
    cfg = {**dm.BASE_CFG, **best, "seed": seed}
    model_path = OUT / f"dueling_tuned_seed{seed}.pt"
    result_path = OUT / f"test_seed{seed}.csv"
    detail_path = OUT / f"test_seed{seed}_episodes.csv"
    if result_path.exists() and detail_path.exists() and model_path.exists():
        print(f"Already complete: seed {seed}", flush=True)
        return
    ctx = dm.make_context(False)
    if model_path.exists():
        net, saved_cfg = dm.load_model(model_path)
        if saved_cfg != cfg:
            raise ValueError(f"Saved settings differ: {model_path}")
    else:
        net, _, _ = dm.train_agent(ctx["factory"](), cfg, verbose=True)
        dm.save_model(net, cfg, model_path)
    rows, details = [], []
    for name, env_key in SCENARIOS:
        res, ep = evaluate_multi(dm.make_policy(net), ctx[env_key], dm.EVAL_EPISODES,
                                 f"Dueling DQN seed {seed}", 0, return_episodes=True)
        rows.append({"scenario": name, "train_seed": seed,
                     **{key: value for key, value in res.items() if key != "agent"}})
        details.append(ep.assign(scenario=name, train_seed=seed))
        print(f"Seed {seed}, {name}: reward {res['avg_reward']:.3f}, "
              f"success {res['success_rate']:.1%}", flush=True)
    pd.concat(details, ignore_index=True).to_csv(detail_path, index=False)
    pd.DataFrame(rows).to_csv(result_path, index=False)


def summarize():
    paths = [OUT / f"test_seed{s}.csv" for s in range(N_SEEDS)]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Finish all five final seeds first: {missing}")
    results = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    results.to_csv(OUT / "test_per_seed.csv", index=False)
    metrics = ["success_rate", "on_time_order_rate", "avg_reward", "avg_trip_time_min",
               "avg_late_min", "avg_hotspot_steps"]
    summary = results.groupby("scenario")[metrics].agg(["mean", "std"]).round(3)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(OUT / "test_summary.csv")
    print(summary.to_string(), flush=True)

    # Compare individual tuned models on the same test scenarios and trip seeds.
    # The D3QN voting ensemble is a separate experiment and is not mixed in here.
    d3qn_path = OUT.parent / "stageC_per_seed_test.csv"
    if d3qn_path.exists():
        d3qn = pd.read_csv(d3qn_path)
        if (len(d3qn) == len(results)
                and set(d3qn["scenario"]) == set(results["scenario"])
                and set(d3qn["train_seed"]) == set(results["train_seed"])):
            both = pd.concat([results.assign(model="Dueling DQN (tuned)"),
                              d3qn.assign(model="D3QN (tuned)")], ignore_index=True)
            comparison = both.groupby(["scenario", "model"])[metrics].mean().round(3)
            comparison.to_csv(OUT / "part_b_single_model_comparison.csv")
            print("\nTuned single-model comparison:\n" + comparison.to_string(), flush=True)
        else:
            print("D3QN saved test runs have different seed/scenario coverage; "
                  "skipping the combined comparison.", flush=True)


def evaluate_default_baseline():
    """Compare tuned Dueling DQN with its three saved Part A seeds on test trips."""
    tuned_path = OUT / "test_per_seed.csv"
    if not tuned_path.exists():
        raise FileNotFoundError("Run --summary after the five tuned seeds finish")
    ctx = dm.make_context(False)
    rows = []
    for seed in range(3):
        path = OUT.parent / f"ladder_default_dueling_dqn_seed{seed}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Part A checkpoint missing: {path}")
        net, cfg = dm.load_model(path)
        if cfg["dueling"] is not True or cfg["double"] is not False:
            raise ValueError(f"Not a standalone Dueling DQN checkpoint: {path}")
        for name, env_key in SCENARIOS:
            res = evaluate_multi(dm.make_policy(net), ctx[env_key], dm.EVAL_EPISODES,
                                 f"Dueling DQN default seed {seed}", 0)
            rows.append({"scenario": name, "train_seed": seed,
                         **{key: value for key, value in res.items() if key != "agent"}})
            print(f"Default seed {seed}, {name}: reward {res['avg_reward']:.3f}, "
                  f"success {res['success_rate']:.1%}", flush=True)
    default = pd.DataFrame(rows)
    default.to_csv(OUT / "default_test_per_seed.csv", index=False)
    tuned = pd.read_csv(tuned_path)
    tuned = tuned[tuned["train_seed"].isin(range(3))]
    metrics = ["success_rate", "on_time_order_rate", "avg_reward", "avg_trip_time_min",
               "avg_late_min", "avg_hotspot_steps"]
    comparison = pd.concat([default.assign(model="Dueling DQN default"),
                            tuned.assign(model="Dueling DQN tuned")], ignore_index=True)
    comparison = comparison.groupby(["scenario", "model"])[metrics].mean().round(3)
    comparison.to_csv(OUT / "default_vs_tuned_first_three.csv")
    print("\nMatched three-seed default vs tuned comparison:\n" + comparison.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=int)
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--seed", type=int)
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.config is not None:
        search_one(args.config)
    elif args.select:
        select_best()
    elif args.seed is not None:
        final_seed(args.seed)
    elif args.summary:
        summarize()
    else:
        evaluate_default_baseline()


if __name__ == "__main__":
    main()
