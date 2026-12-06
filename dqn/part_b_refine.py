"""
Part B – Refining and Optimising the Single-Order DQN System.

Covers the Part B items of the assignment for the DQN family:
  - B.1 Tuning: random search over 8 settings, including L2 regularisation (AdamW weight decay)
        and the Double-DQN update, scored on the 16% validation split only.
  - B.1 Smarter search for a slow model: successive halving. Every random trial gets a short
        training budget; only the best half is trained longer. Weak settings stop early.
  - B.1 Reliability: the finalists (plus the original v3 settings as a baseline) are retrained
        with several seeds, and the winner is the best MEAN validation result, not one lucky seed.
  - B.2 Ensemble: DQN v2 + DQN v3 + tuned model, with blend weights chosen on validation trips.
  - B.3 Robustness: the final models on the test split and four stress scenarios.
  - B.4 Automation: one command runs everything; `run_part_b.py` calls it.

Run from the project root:
    python dqn/part_b_refine.py                 # full run (about 30-60 min with --workers 4)
    python dqn/part_b_refine.py --quick         # tiny smoke run, writes to dqn/result/part_b_quick/
    python dqn/part_b_refine.py --report-only   # print the saved Part B tables

The test split is touched only at the end, after every choice has been made on validation.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import matplotlib
matplotlib.use("Agg")  # save figures only; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from dqn.dqn_v2 import OBS_DIM, QNetwork, ReplayBuffer, dqn_policy as dqn_policy_v2, features as features_v2
from dqn.dqn_v3 import OBS_DIM_V3, dqn_policy_v3, features_v3
from env import DeliveryEnv, load_orders
from evaluate import greedy_policy, planner_policy
from shared import VAL_SEED_OFFSET, evaluate_policy, safe_argmax, split_orders_single_3way

torch.set_num_threads(1)  # tiny networks train much faster on one CPU thread

RESULT_DIR = BASE_DIR / "dqn" / "result"
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"

# Fixed settings shared by every trial (not searched).
BASE_CFG = dict(
    episodes=4000,        # full training budget for finalists
    buffer_size=50_000,
    eps_start=1.0,
    eps_end=0.05,
    warmup=1000,
    reward_scale=10.0,
)

# The original hand-tuned v3 settings: always retrained as the reference point.
BASELINE_TRIAL = dict(double_dqn=False, lr=1e-3, gamma=0.95, hidden=128, batch_size=64,
                      target_update_steps=500, weight_decay=0.0, eps_decay_frac=0.5)

# Search space: (kind, ...). "log_uniform" suits the learning rate, whose useful values span
# orders of magnitude. weight_decay is the L2 regularisation strength (0 = no regularisation).
SEARCH_SPACE = {
    "double_dqn": ("choice", (False, True)),
    "lr": ("log_uniform", 2e-4, 3e-3),
    "gamma": ("choice", (0.90, 0.95, 0.97, 0.99)),
    "hidden": ("choice", (64, 128, 256)),
    "batch_size": ("choice", (32, 64, 128)),
    "target_update_steps": ("choice", (250, 500, 1000)),
    "weight_decay": ("choice", (0.0, 1e-5, 1e-4, 1e-3)),
    "eps_decay_frac": ("uniform", 0.3, 0.7),
}
GRID_POINTS_PER_CONTINUOUS = 4  # only used to report how big an equivalent full grid would be


@dataclass(frozen=True)
class RunSettings:
    trials: int = 12              # random trials in the first round
    rung_episodes: tuple = (1000, 2000)  # successive-halving budgets before the final round
    finalists: int = 3            # random-search survivors that reach the multi-seed round
    final_episodes: int = 4000    # full budget for the multi-seed final round
    seeds: tuple = (42, 43, 44)   # training seeds for the final round
    search_val_episodes: int = 200
    final_val_episodes: int = 500
    test_episodes: int = 500
    stress_episodes: int = 300
    weight_step: float = 0.1      # ensemble weight grid resolution
    search_seed: int = 7          # seed that draws the random trials
    workers: int = 4

    def __post_init__(self):
        if self.trials < 1 or self.finalists < 1 or self.finalists > self.trials:
            raise ValueError("Need trials >= 1 and 1 <= finalists <= trials")
        if not self.rung_episodes or min(self.rung_episodes) < 1 or list(self.rung_episodes) != sorted(self.rung_episodes):
            raise ValueError("rung_episodes must be positive and increasing")
        if self.final_episodes < self.rung_episodes[-1]:
            raise ValueError("final_episodes must be at least the last search round's budget")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Need distinct training seeds")
        if min(self.search_val_episodes, self.final_val_episodes, self.test_episodes, self.stress_episodes) < 1:
            raise ValueError("Episode counts must be positive")
        if not 0 < self.weight_step <= 1 or abs(round(1 / self.weight_step) * self.weight_step - 1) > 1e-9:
            raise ValueError("weight_step must divide 1 exactly (e.g. 0.1, 0.25, 0.5)")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")


QUICK = RunSettings(trials=3, rung_episodes=(30, 60), finalists=1, final_episodes=120, seeds=(42, 43),
                    search_val_episodes=10, final_val_episodes=10, test_episodes=10,
                    stress_episodes=5, weight_step=0.5, workers=2)


# ----------------------------------------------------------------------------------------------
# Search space helpers
# ----------------------------------------------------------------------------------------------
def sample_trial(rng: random.Random) -> dict:
    """Draw one random setting for every searched option (plain Python types only)."""
    trial = {}
    for name, (kind, *spec) in SEARCH_SPACE.items():
        if kind == "choice":
            trial[name] = rng.choice(spec[0])
        elif kind == "uniform":
            trial[name] = round(rng.uniform(spec[0], spec[1]), 3)
        elif kind == "log_uniform":
            trial[name] = float(f"{math.exp(rng.uniform(math.log(spec[0]), math.log(spec[1]))):.2e}")
        else:
            raise ValueError(f"Unknown search kind {kind!r} for {name}")
    return trial


def sample_trials(n: int, seed: int) -> dict:
    """Reproducible set of named random trials."""
    if n < 1:
        raise ValueError("Need at least one trial")
    rng = random.Random(seed)
    return {f"random_{i:02d}": sample_trial(rng) for i in range(n)}


def grid_run_count() -> int:
    """How many full runs a grid over the same space would need (for the report)."""
    count = 1
    for kind, *spec in SEARCH_SPACE.values():
        count *= len(spec[0]) if kind == "choice" else GRID_POINTS_PER_CONTINUOUS
    return count


def make_config(trial: dict, episodes: int) -> dict:
    """Full training config for one trial at a given episode budget."""
    cfg = {**BASE_CFG, **trial, "episodes": int(episodes)}
    cfg["eps_decay_episodes"] = max(1, int(cfg["eps_decay_frac"] * episodes))
    return cfg


def rank_key(metrics: dict) -> tuple:
    """Validation ranking: delivery success first, then average reward (higher is better)."""
    return (-metrics["success_rate"], -metrics["avg_reward"])


# ----------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------
def train_dqn(env, cfg: dict, seed: int, verbose: bool = False):
    """Train a DQN or Double-DQN agent on the 15D hotspot-aware v3 state.

    AdamW applies the L2 penalty (weight_decay) separately from the gradient step, so the
    regularisation strength is not distorted by Adam's per-parameter scaling.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.rng = np.random.default_rng(seed)

    online = QNetwork(obs_dim=OBS_DIM_V3, hidden=cfg["hidden"])
    target = QNetwork(obs_dim=OBS_DIM_V3, hidden=cfg["hidden"])
    target.load_state_dict(online.state_dict())
    optimiser = optim.AdamW(online.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    buffer = ReplayBuffer(cfg["buffer_size"])
    total_steps, episode_rewards = 0, []

    for ep in range(cfg["episodes"]):
        frac = min(1.0, ep / cfg["eps_decay_episodes"])
        eps = cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])
        obs, _ = env.reset()
        state = features_v3(obs, env)
        done, ep_reward = False, 0.0

        while not done:
            if random.random() < eps:
                action = random.randrange(4)
            else:
                with torch.no_grad():
                    action = int(online(torch.tensor(state).unsqueeze(0)).argmax(1))
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = features_v3(next_obs, env)
            done = terminated or truncated
            # Only a real terminal state stops bootstrapping; a timeout still has a future.
            buffer.add(state, action, reward / cfg["reward_scale"], next_state, float(terminated))
            state, ep_reward = next_state, ep_reward + reward
            total_steps += 1

            if len(buffer) >= max(cfg["warmup"], cfg["batch_size"]):
                s, a, r, s2, d = buffer.sample(cfg["batch_size"])
                q = online(s).gather(1, a)
                with torch.no_grad():
                    if cfg["double_dqn"]:
                        # Double DQN: the online net picks the action, the target net scores it.
                        best_actions = online(s2).argmax(1, keepdim=True)
                        best_next = target(s2).gather(1, best_actions)
                    else:
                        best_next = target(s2).max(1, keepdim=True)[0]
                    y = r + cfg["gamma"] * best_next * (1 - d)
                loss = nn.functional.smooth_l1_loss(q, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at episode {ep} (lr={cfg['lr']})")
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                optimiser.step()

            if total_steps % cfg["target_update_steps"] == 0:
                target.load_state_dict(online.state_dict())

        episode_rewards.append(ep_reward)
        if verbose and (ep + 1) % 1000 == 0:
            print(f"    ep {ep + 1:5d} | eps={eps:.2f} | avg_reward(last 500)={np.mean(episode_rewards[-500:]):6.1f}",
                  flush=True)

    online.eval()
    return online, episode_rewards


def _train_and_validate(job: dict) -> dict:
    """Worker: train one (trial, seed, budget) and score it on validation trips.

    Runs in a separate process, so it rebuilds its own environments from the order tables.
    A failing trial is reported instead of crashing the whole search.
    """
    torch.set_num_threads(1)
    started = time.time()
    cfg = make_config(job["trial"], job["episodes"])
    row = dict(trial=job["name"], seed=job["seed"], episodes=job["episodes"], **job["trial"])
    try:
        train_env = DeliveryEnv(job["train_orders"], max_km=job["max_km"])
        net, _ = train_dqn(train_env, cfg, job["seed"])
        val_env = DeliveryEnv(job["val_orders"], max_km=job["max_km"])
        metrics = evaluate_policy(dqn_policy_v3(net), val_env, episodes=job["val_episodes"],
                                  name=job["name"], seed_offset=VAL_SEED_OFFSET)
        row.update(success_rate=metrics["success_rate"], on_time_rate=metrics["on_time_rate"],
                   avg_reward=metrics["avg_reward"], avg_steps=metrics["avg_steps"],
                   avg_delivery_time_min=metrics["avg_delivery_time_min"], error="")
        if job.get("return_model"):
            row["state_dict"] = {k: v.clone() for k, v in net.state_dict().items()}
    except (FloatingPointError, RuntimeError, ValueError) as exc:
        row.update(success_rate=0.0, on_time_rate=0.0, avg_reward=float("-inf"), avg_steps=float("nan"),
                   avg_delivery_time_min=float("nan"), error=f"{type(exc).__name__}: {exc}")
    row["train_time_s"] = round(time.time() - started, 1)
    return row


def _run_jobs(jobs: list, workers: int) -> list:
    """Run training jobs in parallel processes (or inline when workers == 1)."""
    if workers == 1 or len(jobs) == 1:
        return [_train_and_validate(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(_train_and_validate, jobs))


# ----------------------------------------------------------------------------------------------
# B.1: random search + successive halving + multi-seed final round
# ----------------------------------------------------------------------------------------------
def successive_halving(trials: dict, score_round, rung_episodes, keep: int):
    """Keep the best half of the trials after each short round.

    score_round(names, episodes) -> {name: metrics}. Returns (survivor names best-first, rows).
    """
    alive, rows = list(trials), []
    for rung, episodes in enumerate(rung_episodes):
        scores = score_round(alive, episodes)
        ranked = sorted(alive, key=lambda name: (*rank_key(scores[name]), name))
        last = rung == len(rung_episodes) - 1
        survivors = keep if last else max(keep, math.ceil(len(ranked) / 2))
        for name in alive:
            rows.append(dict(rung=rung, promoted=name in ranked[:survivors], **scores[name]))
        alive = ranked[:survivors]
    return alive, rows


def run_hyperparameter_search(train_orders, val_orders, max_km, settings: RunSettings, out_dir: Path):
    """Random search with successive halving, then a multi-seed final round on validation."""
    print("\n" + "=" * 76)
    print("PART B.1: RANDOM SEARCH + SUCCESSIVE HALVING (validation split only)")
    print("=" * 76)
    trials = sample_trials(settings.trials, settings.search_seed)
    print(f"{settings.trials} random trials over {len(SEARCH_SPACE)} settings "
          f"(a full grid over the same space would need {grid_run_count():,} runs).")

    def score_round(names, episodes):
        jobs = [dict(name=n, trial=trials[n], seed=settings.seeds[0], episodes=episodes,
                     train_orders=train_orders, val_orders=val_orders, max_km=max_km,
                     val_episodes=settings.search_val_episodes) for n in names]
        print(f"\n  Round: {len(jobs)} trials x {episodes} episodes ...", flush=True)
        results = {r["trial"]: r for r in _run_jobs(jobs, settings.workers)}
        for n in names:
            r = results[n]
            note = f" [{r['error']}]" if r["error"] else ""
            print(f"    {n}: success {r['success_rate']:.1%} | reward {r['avg_reward']:7.2f}{note}")
        return results

    finalists, search_rows = successive_halving(trials, score_round, settings.rung_episodes, settings.finalists)
    pd.DataFrame(search_rows).to_csv(out_dir / "part_b_search_trials.csv", index=False)

    # Final round: finalists + the original settings, every seed, full budget.
    final_trials = {"baseline_v3": BASELINE_TRIAL, **{n: trials[n] for n in finalists}}
    episodes = settings.final_episodes
    jobs =[dict(name=n, trial=t, seed=s, episodes=episodes, train_orders=train_orders,
                 val_orders=val_orders, max_km=max_km, val_episodes=settings.final_val_episodes,
                 return_model=True)
            for n, t in final_trials.items() for s in settings.seeds]
    print(f"\n  Final round: {len(final_trials)} settings x {len(settings.seeds)} seeds x {episodes} episodes ...",
          flush=True)
    per_seed = _run_jobs(jobs, settings.workers)
    models = {(r["trial"], r["seed"]): r.pop("state_dict", None) for r in per_seed}
    per_seed_df = pd.DataFrame(per_seed)
    per_seed_df.to_csv(out_dir / "part_b_final_round_per_seed.csv", index=False)

    summary = (per_seed_df.groupby("trial")
               .agg(success_rate=("success_rate", "mean"), avg_reward=("avg_reward", "mean"),
                    reward_std=("avg_reward", "std"), on_time_rate=("on_time_rate", "mean"),
                    avg_steps=("avg_steps", "mean"), avg_delivery_time_min=("avg_delivery_time_min", "mean"),
                    train_time_s=("train_time_s", "sum"), seeds=("seed", "nunique"))
               .reset_index())
    summary = summary.sort_values(["success_rate", "avg_reward"], ascending=False, kind="stable")
    winner = str(summary.iloc[0]["trial"])
    # Same column names as the previous version, so the app and page 3 keep working.
    table = summary.assign(
        config=summary["trial"],
        double_dqn=summary["trial"].map(lambda n: final_trials[n]["double_dqn"]),
        lr=summary["trial"].map(lambda n: final_trials[n]["lr"]),
        gamma=summary["trial"].map(lambda n: final_trials[n]["gamma"]),
        hidden=summary["trial"].map(lambda n: final_trials[n]["hidden"]),
        target_update=summary["trial"].map(lambda n: final_trials[n]["target_update_steps"]),
        batch_size=summary["trial"].map(lambda n: final_trials[n]["batch_size"]),
        weight_decay=summary["trial"].map(lambda n: final_trials[n]["weight_decay"]),
        selected=summary["trial"] == winner,
    )[["config", "selected", "double_dqn", "lr", "gamma", "hidden", "target_update", "batch_size",
       "weight_decay", "seeds", "success_rate", "avg_reward", "reward_std", "on_time_rate",
       "avg_steps", "avg_delivery_time_min", "train_time_s"]]
    table.to_csv(out_dir / "part_b_tuning_results.csv", index=False)
    print("\n=== Final round (mean over seeds, validation) ===")
    print(table.drop(columns=["train_time_s"]).round(4).to_string(index=False))

    # Deploy the winner's best validation seed (a validation choice, never a test one).
    winner_rows = per_seed_df[per_seed_df["trial"] == winner]
    best_seed = int(winner_rows.sort_values(["success_rate", "avg_reward"], ascending=False).iloc[0]["seed"])
    best_trial = final_trials[winner]
    net = QNetwork(obs_dim=OBS_DIM_V3, hidden=best_trial["hidden"])
    net.load_state_dict(models[(winner, best_seed)])
    net.eval()
    config = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in make_config(best_trial, episodes).items()}
    config["name"] = winner
    torch.save({"state_dict": net.state_dict(), "hidden": int(best_trial["hidden"]),
                "config": config, "seed": best_seed}, out_dir / "dqn_model_tuned.pt")
    label = "Double DQN" if best_trial["double_dqn"] else "standard DQN"
    print(f"\nSelected {winner} ({label}), seed {best_seed} -> {out_dir / 'dqn_model_tuned.pt'}")
    return net, best_trial, table


# ----------------------------------------------------------------------------------------------
# B.2: ensemble with validation-chosen weights
# ----------------------------------------------------------------------------------------------
def make_ensemble_policy(net_v2, net_v3, net_tuned, w_v2=0.10, w_v3=0.05, w_tuned=0.85):
    """Blend the normalised Q-values of DQN v2, DQN v3 and the tuned model."""
    if min(w_v2, w_v3, w_tuned) < 0 or abs(w_v2 + w_v3 + w_tuned - 1) > 1e-6:
        raise ValueError("Ensemble weights must be non-negative and sum to 1")
    state_tracker = {"prev_pos": None}

    def norm(q):
        return (q - np.mean(q)) / (np.std(q) + 1e-6)

    def act(env):
        if env.steps == 0:
            state_tracker["prev_pos"] = None
        obs = env._obs()
        s_v2 = torch.tensor(features_v2(obs)).unsqueeze(0)
        s_v3 = torch.tensor(features_v3(obs, env)).unsqueeze(0)
        with torch.no_grad():
            q2 = net_v2(s_v2).squeeze(0).numpy()
            q3 = net_v3(s_v3).squeeze(0).numpy()
            qt = net_tuned(s_v3).squeeze(0).numpy()
        blended_q = w_v2 * norm(q2) + w_v3 * norm(q3) + w_tuned * norm(qt)
        best_action = safe_argmax(blended_q, env, state_tracker["prev_pos"])
        state_tracker["prev_pos"] = env.pos
        return best_action

    return act


def weight_grid(step: float) -> list:
    """All (w_v2, w_v3, w_tuned) on a simplex grid with the given step, tuned weight > 0."""
    n = round(1 / step)
    grid = [(a / n, b / n, (n - a - b) / n) for a, b in product(range(n + 1), repeat=2) if a + b <= n]
    return [w for w in grid if w[2] > 0]


def tune_ensemble_weights(v2, v3, tuned, val_orders, max_km, settings: RunSettings, out_dir: Path):
    """Pick ensemble weights on validation trips (success first, then reward)."""
    print("\n" + "=" * 76)
    print("PART B.2: ENSEMBLE WEIGHTS CHOSEN ON VALIDATION")
    print("=" * 76)
    val_env = DeliveryEnv(val_orders, max_km=max_km)
    rows = []
    for w in weight_grid(settings.weight_step):
        m = evaluate_policy(make_ensemble_policy(v2, v3, tuned, *w), val_env,
                            episodes=settings.final_val_episodes, seed_offset=VAL_SEED_OFFSET)
        rows.append(dict(w_v2=w[0], w_v3=w[1], w_tuned=w[2], success_rate=m["success_rate"],
                         on_time_rate=m["on_time_rate"], avg_reward=m["avg_reward"]))
    df = pd.DataFrame(rows).sort_values(["success_rate", "avg_reward"], ascending=False, kind="stable")
    df["selected"] = False
    df.iloc[0, df.columns.get_loc("selected")] = True
    df.to_csv(out_dir / "part_b_ensemble_weights.csv", index=False)
    best = df.iloc[0]
    print(f"Tried {len(df)} weightings. Best: v2={best.w_v2:.2f}, v3={best.w_v3:.2f}, tuned={best.w_tuned:.2f} "
          f"(validation reward {best.avg_reward:.2f}).")
    return float(best.w_v2), float(best.w_v3), float(best.w_tuned)


# ----------------------------------------------------------------------------------------------
# B.3: robustness
# ----------------------------------------------------------------------------------------------
def run_stress_tests(test_orders, policies, max_km, episodes: int, out_dir: Path):
    """Test the models across normal trips and three harder conditions."""
    print("\n" + "=" * 76)
    print("PART B.3: ROBUSTNESS & STRESS TESTING")
    print("=" * 76)
    jam_orders, storm_orders = test_orders.copy(), test_orders.copy()
    jam_orders["traffic"] = 3
    storm_orders["weather"] = 3
    scenarios = {
        "1. Normal Test Orders": DeliveryEnv(test_orders, hotspot_frac=0.15, max_km=max_km),
        "2. Rush Hour (100% Jam)": DeliveryEnv(jam_orders, hotspot_frac=0.15, max_km=max_km),
        "3. Severe Weather (Stormy)": DeliveryEnv(storm_orders, hotspot_frac=0.15, max_km=max_km),
        "4. Congested Map (30% Hotspots)": DeliveryEnv(test_orders, hotspot_frac=0.30, max_km=max_km),
    }
    rows = []
    for scen_name, env in scenarios.items():
        print(f"\n--- Scenario: {scen_name} ---")
        for agent_name, policy_fn in policies.items():
            res = evaluate_policy(policy_fn, env, episodes=episodes, name=agent_name)
            res["scenario"] = scen_name
            rows.append(res)
            print(f"  {agent_name:<18} | Success: {res['success_rate']:6.1%} | Reward: {res['avg_reward']:6.2f} | "
                  f"Time: {res['avg_delivery_time_min']:5.1f}m | Hotspots: {res['avg_hotspot_steps']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "part_b_robustness_results.csv", index=False)
    return df


def plot_part_b_results(df_tune, df_ensemble, df_stress, out_dir: Path):
    """Three-panel figure for the report: tuning, ensemble, robustness."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    labels = df_tune["config"].str.replace("random_", "R", regex=False).str.replace("baseline_v3", "Base", regex=False)
    colors = ["#ea580c" if s else "#94a3b8" for s in df_tune["selected"]]
    axes[0].bar(labels, df_tune["avg_reward"], yerr=df_tune["reward_std"].fillna(0), color=colors, capsize=4)
    axes[0].set_title("Part B.1: Final round (mean ± std over seeds)\nValidation reward; orange = selected")
    axes[0].set_ylabel("Average reward")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    bars = axes[1].bar(df_ensemble["agent"], df_ensemble["avg_reward"], color="#2563eb")
    axes[1].set_title("Part B.2: Individual models vs ensemble\n(test split)")
    axes[1].set_ylabel("Average reward")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df_ensemble["avg_reward"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}", ha="center", fontsize=9)

    pivot = df_stress.pivot(index="scenario", columns="agent", values="avg_reward")
    order = [c for c in ["Greedy", "DQN v2", "DQN v3", "Tuned DQN", "Tuned DDQN", "Ensemble DQN", "Planner"]
             if c in pivot.columns]
    pivot[order].plot(kind="bar", ax=axes[2])
    axes[2].set_title("Part B.3: Robustness across stress scenarios")
    axes[2].set_ylabel("Average reward")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    axes[2].legend(fontsize=8, loc="best")
    plt.tight_layout()
    out_path = out_dir / "part_b_analysis.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\nSaved Part B chart: {out_path}")


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------
def load_frozen_model(path: Path, obs_dim: int) -> QNetwork:
    """Load a saved DQN v2/v3 model, with a clear message if it has not been trained yet."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Train it first with `python -m dqn.{path.stem.replace('dqn_model_', 'dqn_')}`.")
    net = QNetwork(obs_dim=obs_dim)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def print_report(out_dir: Path) -> None:
    """Print the saved Part B tables without retraining."""
    files = [("Search rounds (successive halving)", "part_b_search_trials.csv"),
             ("Final round, mean over seeds (validation)", "part_b_tuning_results.csv"),
             ("Ensemble weights tried (validation)", "part_b_ensemble_weights.csv"),
             ("Models and ensemble (test)", "part_b_ensemble_results.csv"),
             ("Stress scenarios (test)", "part_b_robustness_results.csv")]
    for title, name in files:
        path = out_dir / name
        print(f"\n[{title}]")
        if path.exists():
            df = pd.read_csv(path)
            print(df.head(12).round(3).to_string(index=False) + (f"\n  ... {len(df) - 12} more rows" if len(df) > 12 else ""))
        else:
            print(f"  [PENDING] {path.relative_to(BASE_DIR)} -> run `python dqn/part_b_refine.py`")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="tiny smoke run; writes to dqn/result/part_b_quick/")
    mode.add_argument("--report-only", action="store_true", help="print saved results without training")
    parser.add_argument("--trials", type=int, default=RunSettings.trials, help="random trials in the first round")
    parser.add_argument("--finalists", type=int, default=RunSettings.finalists, help="trials that reach the multi-seed round")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(RunSettings.seeds), help="training seeds for the final round")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="parallel training processes")
    parser.add_argument("--search-seed", type=int, default=RunSettings.search_seed, help="seed that draws the random trials")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = RESULT_DIR / "part_b_quick" if args.quick else RESULT_DIR
    if args.report_only:
        print_report(RESULT_DIR)
        return 0
    try:
        settings = QUICK if args.quick else RunSettings(trials=args.trials, finalists=args.finalists,
                                                        seeds=tuple(args.seeds), workers=args.workers,
                                                        search_seed=args.search_seed)
    except ValueError as exc:
        print(f"[ERROR] Invalid settings: {exc}", file=sys.stderr)
        return 2
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"{DATA_PATH.relative_to(BASE_DIR)} not found. Run `python clean_data.py` first.")
        v2 = load_frozen_model(RESULT_DIR / "dqn_model_v2.pt", obs_dim=OBS_DIM)
        v3 = load_frozen_model(RESULT_DIR / "dqn_model_v3.pt", obs_dim=OBS_DIM_V3)
        orders = load_orders(DATA_PATH)
        train_orders, val_orders, test_orders, max_km = split_orders_single_3way(orders)

        started = time.time()
        tuned, tuned_trial, df_tune = run_hyperparameter_search(train_orders, val_orders, max_km, settings, out_dir)
        weights = tune_ensemble_weights(v2, v3, tuned, val_orders, max_km, settings, out_dir)

        # Test split: used once, after every choice above was made on validation.
        tuned_name = "Tuned DDQN" if tuned_trial["double_dqn"] else "Tuned DQN"
        policies = {
            "Greedy": greedy_policy,
            "DQN v2": dqn_policy_v2(v2),
            "DQN v3": dqn_policy_v3(v3),
            tuned_name: dqn_policy_v3(tuned),
            "Ensemble DQN": make_ensemble_policy(v2, v3, tuned, *weights),
            "Planner": planner_policy,
        }
        test_env = DeliveryEnv(test_orders, max_km=max_km)
        df_ens = pd.DataFrame([evaluate_policy(p, test_env, settings.test_episodes, n) for n, p in policies.items()])
        df_ens.to_csv(out_dir / "part_b_ensemble_results.csv", index=False)
        print("\n=== Test split ===")
        print(df_ens[["agent", "success_rate", "on_time_rate", "avg_reward", "avg_hotspot_steps"]].round(3).to_string(index=False))
        df_stress = run_stress_tests(test_orders, policies, max_km, settings.stress_episodes, out_dir)
        plot_part_b_results(df_tune, df_ens, df_stress, out_dir)
        print(f"\nPart B finished in {(time.time() - started) / 60:.1f} min. Results in {out_dir.relative_to(BASE_DIR)}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] DQN Part B failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
