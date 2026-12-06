"""Fair single-order Part B tuning for the shortlisted architectures (Dueling DQN & D3QN).

Matches the multi-order Part B protocol:
  - Same 8 sampled configurations from d3qn_multi.sample_configs(8, seed=0) (SEARCH_SPACE)
  - Same 64/16/20 train/val/test split (split_orders_single_3way) and map_seed=0 training
  - Same episode budget as d3qn_pipeline.py (3,500 episodes)
  - Validation-only selection on seeds 1000..1499 by mean reward (never uses test trips)
  - 5-seed final retrain (seeds 0..4), evaluated once on test seeds 0..499 on map 0 and unseen map 202
  - Paired bootstrap (D3QN minus Dueling DQN, 5,000 resamples) over matched test trips

Run from the project root:
    python d3qn/tune_single_shortlist.py --arch dueling
    python d3qn/tune_single_shortlist.py --arch d3qn
    python d3qn/tune_single_shortlist.py --arch both
    python d3qn/tune_single_shortlist.py --summary
    python d3qn/tune_single_shortlist.py --arch both --quick
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import numpy as np
import pandas as pd
import torch

from d3qn_multi import sample_configs
from d3qn_pipeline import DuelingQNetwork, make_d3qn_policy, train_d3qn
from dqn.dqn_v3 import OBS_DIM_V3
from dqn.experiments import dataset_hash
from env import DeliveryEnv, load_orders
from shared import VAL_SEED_OFFSET, evaluate_policy, split_orders_single_3way

ARCH_FLAGS = {
    "dueling": {"label": "Dueling DQN", "dueling": True, "double": False},
    "d3qn": {"label": "D3QN", "dueling": True, "double": True},
}

BASE_CFG = dict(
    episodes=3500,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_episodes=1800,
    batch_size=64,
    buffer_size=50_000,
    warmup=1000,
    reward_scale=10.0,
    target_update_steps=300,
    grad_clip=5.0,
)

N_CONFIGS = 8
N_SEEDS = 5
EVAL_EPISODES = 500
TEST_MAPS = (("seen_map_0", 0), ("unseen_map_202", 202))
PAIRED_METRICS = ("reward", "delivered", "on_time", "steps", "hotspot_steps")


def _build_base_cfg(quick: bool) -> dict:
    cfg = dict(BASE_CFG)
    if quick:
        cfg.update(episodes=150, eps_decay_episodes=80, warmup=100)
    return cfg


def _load_single_context():
    data_path = BASE_DIR / "data" / "dataset_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {data_path}. Run `python clean_data.py` first."
        )
    orders = load_orders(data_path)
    train_orders, val_orders, test_orders, train_max_km = split_orders_single_3way(orders)
    return train_orders, val_orders, test_orders, train_max_km


def _save_ckpt(net: DuelingQNetwork, cfg: dict, path: Path) -> None:
    torch.save({"state_dict": net.state_dict(), "config": cfg}, path)


def _load_ckpt(path: Path) -> tuple[DuelingQNetwork, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    net = DuelingQNetwork(obs_dim=OBS_DIM_V3, hidden=cfg["hidden"], dropout=0.0)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, cfg


def _validate_checkpoint_config(path: Path, requested: dict) -> None:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("config") != requested:
        raise ValueError(f"Saved config mismatch in {path}. Use a new --result-dir.")


def validate_run_cache(out_dir: Path, protocol: dict) -> None:
    """Never silently mix data, code, settings or evaluation budgets across runs."""
    path = out_dir / "run_protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Saved run protocol differs. Use a new --result-dir; existing evidence is preserved.")
    elif any(out_dir.iterdir()):
        raise ValueError("Legacy results have no run protocol. Use --summary to inspect them or a new --result-dir to train.")
    else:
        path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def _search_worker(job):
    arch, config_id, hp, cfg, out_dir_str, eval_episodes = job
    torch.set_num_threads(1)
    out_dir = Path(out_dir_str)
    ckpt_path = out_dir / f"{arch}_search_cfg{config_id}.pt"
    json_path = out_dir / f"{arch}_search_cfg{config_id}.json"

    if json_path.exists() and ckpt_path.exists():
        _validate_checkpoint_config(ckpt_path, cfg)
        return json.loads(json_path.read_text(encoding="utf-8"))

    train_orders, val_orders, _, train_max_km = _load_single_context()
    t0 = time.time()
    if ckpt_path.exists():
        net, saved_cfg = _load_ckpt(ckpt_path)
        if saved_cfg != cfg:
            raise ValueError(f"Saved config mismatch in {ckpt_path}")
    else:
        train_env = DeliveryEnv(train_orders, map_seed=0, max_km=train_max_km)
        net, _ = train_d3qn(train_env, cfg, verbose=False)
        _save_ckpt(net, cfg, ckpt_path)

    val_env = DeliveryEnv(val_orders, map_seed=0, max_km=train_max_km)
    res = evaluate_policy(
        make_d3qn_policy(net),
        val_env,
        episodes=eval_episodes,
        name=f"{ARCH_FLAGS[arch]['label']} cfg{config_id}",
        seed_offset=VAL_SEED_OFFSET,
    )
    record = {
        "arch": arch,
        "model": ARCH_FLAGS[arch]["label"],
        "config_id": config_id,
        **hp,
        "dueling": cfg["dueling"],
        "double": cfg["double"],
        "train_and_eval_s": round(time.time() - t0, 1),
        **{k: v for k, v in res.items() if k != "agent"},
    }
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"  [{ARCH_FLAGS[arch]['label']} search {config_id}/{N_CONFIGS}] "
        f"val reward={res['avg_reward']:.3f} | success={res['success_rate']:.1%} | "
        f"hotspots={res['avg_hotspot_steps']:.2f}",
        flush=True,
    )
    return record


def _final_seed_worker(job):
    arch, seed, cfg, out_dir_str, eval_episodes = job
    torch.set_num_threads(1)
    out_dir = Path(out_dir_str)
    ckpt_path = out_dir / f"{arch}_tuned_seed{seed}.pt"
    seed_csv = out_dir / f"{arch}_test_seed{seed}.csv"
    ep_csv = out_dir / f"{arch}_test_seed{seed}_episodes.csv"

    if ckpt_path.exists() and seed_csv.exists() and ep_csv.exists():
        _validate_checkpoint_config(ckpt_path, cfg)
        return pd.read_csv(seed_csv).to_dict("records")

    train_orders, _, test_orders, train_max_km = _load_single_context()
    t0 = time.time()
    if ckpt_path.exists():
        net, saved_cfg = _load_ckpt(ckpt_path)
        if saved_cfg != cfg:
            raise ValueError(f"Saved config mismatch in {ckpt_path}")
    else:
        train_env = DeliveryEnv(train_orders, map_seed=0, max_km=train_max_km)
        net, _ = train_d3qn(train_env, cfg, verbose=False)
        _save_ckpt(net, cfg, ckpt_path)
    train_s = round(time.time() - t0, 1)

    rows, ep_frames = [], []
    policy = make_d3qn_policy(net)
    for map_label, map_seed in TEST_MAPS:
        test_env = DeliveryEnv(test_orders, map_seed=map_seed, max_km=train_max_km)
        res, ep_df = evaluate_policy(
            policy,
            test_env,
            episodes=eval_episodes,
            name=f"{ARCH_FLAGS[arch]['label']} seed {seed}",
            seed_offset=0,
            return_episodes=True,
        )
        rows.append({
            "arch": arch,
            "model": ARCH_FLAGS[arch]["label"],
            "train_seed": seed,
            "map": map_label,
            "map_seed": map_seed,
            "train_time_s": train_s,
            **{k: v for k, v in res.items() if k != "agent"},
        })
        ep_frames.append(
            ep_df.assign(arch=arch, model=ARCH_FLAGS[arch]["label"], train_seed=seed, map=map_label, map_seed=map_seed)
        )
        print(
            f"  [{ARCH_FLAGS[arch]['label']} seed {seed}] {map_label}: "
            f"reward={res['avg_reward']:.3f} | success={res['success_rate']:.1%} | "
            f"hotspots={res['avg_hotspot_steps']:.2f}",
            flush=True,
        )

    pd.concat(ep_frames, ignore_index=True).to_csv(ep_csv, index=False)
    pd.DataFrame(rows).to_csv(seed_csv, index=False)
    return rows


def paired_bootstrap(a, b, n_resamples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) over matched test trips with a 95% percentile bootstrap CI."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def run_arch(arch: str, out_dir: Path, base_cfg: dict, eval_episodes: int, workers: int) -> None:
    flags = ARCH_FLAGS[arch]
    candidates = sample_configs(N_CONFIGS, seed=0)
    print("=" * 72, flush=True)
    print(f"SINGLE-ORDER PART B: {flags['label']} (dueling={flags['dueling']}, double={flags['double']})", flush=True)
    print("=" * 72, flush=True)

    search_jobs = [
        (
            arch,
            idx,
            hp,
            {**base_cfg, **hp, "dueling": flags["dueling"], "double": flags["double"], "seed": 42},
            str(out_dir),
            eval_episodes,
        )
        for idx, hp in enumerate(candidates, 1)
    ]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(search_jobs))) as pool:
            search_records = list(pool.map(_search_worker, search_jobs))
    else:
        search_records = [_search_worker(job) for job in search_jobs]

    search_df = pd.DataFrame(search_records).sort_values(["avg_reward", "config_id"], ascending=[False, True])
    search_df.to_csv(out_dir / f"{arch}_search_val.csv", index=False)

    winner = search_df.iloc[0]
    best_hp = candidates[int(winner["config_id"]) - 1]
    best_cfg = {**best_hp, "dueling": flags["dueling"], "double": flags["double"], "best_config_id": int(winner["config_id"])}
    (out_dir / f"{arch}_best_config.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
    print(f"Selected {flags['label']} config {best_cfg['best_config_id']} (val reward={winner['avg_reward']:.3f}): {best_hp}", flush=True)

    seed_jobs = [
        (
            arch,
            seed,
            {**base_cfg, **best_hp, "dueling": flags["dueling"], "double": flags["double"], "seed": seed},
            str(out_dir),
            eval_episodes,
        )
        for seed in range(N_SEEDS)
    ]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(seed_jobs))) as pool:
            list(pool.map(_final_seed_worker, seed_jobs))
    else:
        for job in seed_jobs:
            _final_seed_worker(job)


def build_summaries(out_dir: Path) -> None:
    search_frames = [
        pd.read_csv(out_dir / f"{arch}_search_val.csv")
        for arch in ARCH_FLAGS
        if (out_dir / f"{arch}_search_val.csv").exists()
    ]
    if search_frames:
        pd.concat(search_frames, ignore_index=True).to_csv(out_dir / "search_val.csv", index=False)

    final_frames = []
    for arch in ARCH_FLAGS:
        seed_paths = [out_dir / f"{arch}_test_seed{s}.csv" for s in range(N_SEEDS)]
        if all(p.exists() for p in seed_paths):
            final_frames.append(pd.concat((pd.read_csv(p) for p in seed_paths), ignore_index=True))

    if final_frames:
        final_df = pd.concat(final_frames, ignore_index=True)
        final_df.to_csv(out_dir / "final_test.csv", index=False)

        metrics = ["success_rate", "on_time_rate", "avg_reward", "avg_steps", "route_efficiency", "avg_delivery_time_min", "avg_hotspot_steps"]
        summary = final_df.groupby(["map", "map_seed", "model"])[metrics].agg(["mean", "std"]).round(3)
        summary.columns = [f"{m}_{s}" for m, s in summary.columns]
        summary.to_csv(out_dir / "final_test_summary.csv")
        print("\n=== Single-Order Part B Final Test Summary (5 seeds) ===", flush=True)
        print(summary.to_string(), flush=True)

    dueling_eps = [out_dir / f"dueling_test_seed{s}_episodes.csv" for s in range(N_SEEDS)]
    d3qn_eps = [out_dir / f"d3qn_test_seed{s}_episodes.csv" for s in range(N_SEEDS)]
    if all(p.exists() for p in dueling_eps) and all(p.exists() for p in d3qn_eps):
        df_duel = pd.concat((pd.read_csv(p) for p in dueling_eps), ignore_index=True)
        df_d3qn = pd.concat((pd.read_csv(p) for p in d3qn_eps), ignore_index=True)

        paired_rows = []
        for map_label, map_seed in TEST_MAPS:
            duel_map = df_duel[df_duel["map_seed"] == map_seed].groupby("seed")[list(PAIRED_METRICS)].mean()
            d3qn_map = df_d3qn[df_d3qn["map_seed"] == map_seed].groupby("seed")[list(PAIRED_METRICS)].mean()
            if not duel_map.index.equals(d3qn_map.index):
                raise ValueError(f"Mismatched test trip seeds on {map_label}")
            for metric in PAIRED_METRICS:
                mean_diff, ci_low, ci_high = paired_bootstrap(d3qn_map[metric].values, duel_map[metric].values, n_resamples=5000, seed=0)
                paired_rows.append({
                    "map": map_label,
                    "map_seed": map_seed,
                    "comparison": "D3QN minus Dueling DQN",
                    "metric": metric,
                    "n_trips": len(duel_map),
                    "resamples": 5000,
                    "mean_diff": round(mean_diff, 4),
                    "ci95_low": round(ci_low, 4),
                    "ci95_high": round(ci_high, 4),
                    "excludes_zero": bool(ci_low > 0 or ci_high < 0),
                })
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv(out_dir / "paired.csv", index=False)
        print("\n=== Paired Bootstrap (D3QN minus Dueling DQN, 5,000 resamples) ===", flush=True)
        print(paired_df.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=["dueling", "d3qn", "both"], default=None)
    parser.add_argument("--summary", action="store_true", help="Rebuild search_val.csv, final_test.csv, and paired.csv from saved runs")
    parser.add_argument("--quick", action="store_true", help="Small smoke-test budget into d3qn/result_single_quick/")
    parser.add_argument("--result-dir", type=Path, help="Use a fresh directory for a changed or legacy protocol")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Parallel worker processes")
    args = parser.parse_args()

    if not args.summary and args.arch is None:
        parser.error("Specify --arch {dueling, d3qn, both} or --summary")

    out_dir = args.result_dir or BASE_DIR / "d3qn" / ("result_single_quick" if args.quick else "result_single")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.summary:
        base_cfg = _build_base_cfg(args.quick)
        eval_episodes = 40 if args.quick else EVAL_EPISODES
        protocol = dict(
            version=1, base_cfg=base_cfg, eval_episodes=eval_episodes,
            candidates=sample_configs(N_CONFIGS, seed=0), n_seeds=N_SEEDS,
            data_sha256=dataset_hash(BASE_DIR / "data" / "dataset_clean.csv"),
            source_sha256={name: dataset_hash(BASE_DIR / name) for name in (
                "d3qn/tune_single_shortlist.py", "d3qn/d3qn_pipeline.py",
                "d3qn/d3qn_multi.py", "dqn/targets.py", "dqn/dqn_v3.py", "env.py", "shared.py")},
        )
        validate_run_cache(out_dir, protocol)
        arches = ["dueling", "d3qn"] if args.arch == "both" else [args.arch]
        for arch in arches:
            run_arch(arch, out_dir, base_cfg, eval_episodes, max(1, args.workers))

    build_summaries(out_dir)


if __name__ == "__main__":
    main()
