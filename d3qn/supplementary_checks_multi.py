"""Supplementary evaluation checks (zero retraining).

Runs four fast, self-contained analyses using already-saved checkpoints and JSONs:
  1. Hotspot-Avoiding Greedy baseline (uses the same 4-neighbour hotspot sensors
     as the neural networks, with no planning/search) vs blind Greedy, D3QN Ensemble & Planner.
  2. Mixed-architecture multi-order ensemble (DQN + Dueling DQN + D3QN from
     saved ladder_default_*_seed0..2.pt checkpoints) vs a same-size 3-model
     D3QN-only team (ladder_default_d3qn_seed0..2.pt) and single D3QN.
  3. Failed-trip diagnosis: replays every trip in error_failed_trips.csv and
     checks 2-cell oscillation and local-cycle confinement vs wandering timeout.
  4. Part A 5-model significance test: computes per-seed mean/std and exact
     Welch's t-test (scipy.stats.ttest_ind, equal_var=False) from compare/part_a_summary.json.

Run from the project root:
    python d3qn/supplementary_checks_multi.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
import torch

import d3qn_multi as dm
from ensemble_multi import make_ensemble_policy
from env_multi import MOVES, evaluate_multi, greedy_policy_multi, planner_policy_multi

RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
SCENARIOS = (
    ("normal test", "test_env"),
    ("new order mid-trip", "dynamic_env"),
    ("unseen hotspot map", "unseen_map_env"),
)


def make_hotspot_greedy_policy():
    """Among moves toward the current destination, prefer one that avoids congested neighbours."""
    def act(env):
        r, c = env.pos
        dr, dc = env.dest
        cur_dist = abs(r - dr) + abs(c - dc)
        advancing = []
        for a, (mr, mc) in enumerate(MOVES):
            nr, nc = r + mr, c + mc
            if 0 <= nr < env.n and 0 <= nc < env.n:
                if abs(nr - dr) + abs(nc - dc) < cur_dist:
                    advancing.append((a, bool(env.hotspots[nr, nc])))
        clear = [a for a, is_hot in advancing if not is_hot]
        if clear:
            return clear[0]
        if advancing:
            return advancing[0][0]
        return greedy_policy_multi(env)

    return act


def run_hotspot_greedy_check(ctx: dict, episodes: int = 500) -> pd.DataFrame:
    d3qn_paths = [RESULT_DIR / f"d3qn_multi_seed{i}.pt" for i in range(5)]
    missing = [p.name for p in d3qn_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing D3QN ensemble checkpoints: {missing}")
    d3qn_nets = [dm.load_model(p)[0] for p in d3qn_paths]

    rows = []
    policies = [
        ("Greedy (blind)", greedy_policy_multi),
        ("Greedy (hotspot-avoiding)", make_hotspot_greedy_policy()),
        ("D3QN Ensemble (5 seeds)", make_ensemble_policy(d3qn_nets)),
        ("Planner (oracle)", planner_policy_multi),
    ]
    for scenario, env_key in SCENARIOS:
        for name, pol in policies:
            res = evaluate_multi(pol, ctx[env_key], episodes, name, 0)
            rows.append({"scenario": scenario, **res})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "hotspot_greedy_comparison.csv", index=False)
    print("\n=== [1] Blind Greedy vs Hotspot-Avoiding Greedy vs D3QN Ensemble (500 test trips) ===")
    print(df[["scenario", "agent", "success_rate", "on_time_order_rate", "avg_reward", "avg_hotspot_steps"]].round(3).to_string(index=False))
    return df


def run_mixed_ensemble_check(ctx: dict, episodes: int = 500) -> pd.DataFrame:
    rows = []
    d3qn_three_paths = [RESULT_DIR / f"ladder_default_d3qn_seed{s}.pt" for s in range(3)]
    missing_d3 = [p.name for p in d3qn_three_paths if not p.exists()]
    if missing_d3:
        raise FileNotFoundError(f"Missing D3QN ladder checkpoints: {missing_d3}")
    d3qn_three_nets = [dm.load_model(p)[0] for p in d3qn_three_paths]

    for scenario, env_key in SCENARIOS:
        res_same = evaluate_multi(
            make_ensemble_policy(d3qn_three_nets),
            ctx[env_key],
            episodes,
            "D3QN-Only Team (3 seeds, same-size control)",
            0,
        )
        rows.append({"seed": -1, "scenario": scenario, **res_same})

    for seed in range(3):
        paths = [
            RESULT_DIR / f"ladder_default_dqn_seed{seed}.pt",
            RESULT_DIR / f"ladder_default_dueling_dqn_seed{seed}.pt",
            RESULT_DIR / f"ladder_default_d3qn_seed{seed}.pt",
        ]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing ladder checkpoints for mixed ensemble: {missing}")
        nets = [dm.load_model(p)[0] for p in paths]
        d3qn_only = nets[2]
        for scenario, env_key in SCENARIOS:
            res_mix = evaluate_multi(make_ensemble_policy(nets), ctx[env_key], episodes, "Mixed Team (DQN+Dueling+D3QN)", 0)
            res_d3 = evaluate_multi(dm.make_policy(d3qn_only), ctx[env_key], episodes, "D3QN Single (ladder default)", 0)
            rows.append({"seed": seed, "scenario": scenario, **res_mix})
            rows.append({"seed": seed, "scenario": scenario, **res_d3})

    df = pd.DataFrame(rows)
    summary = df.groupby(["scenario", "agent"])[["success_rate", "on_time_order_rate", "avg_reward", "avg_hotspot_steps"]].agg(["mean", "std"]).round(3)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.to_csv(RESULT_DIR / "mixed_ensemble_summary.csv")
    print("\n=== [2] Mixed-Architecture Team vs Same-Size 3-Model D3QN Control ===")
    print(summary.to_string())
    return df


def run_failed_trip_diagnosis(ctx: dict) -> pd.DataFrame:
    failed_path = RESULT_DIR / "error_failed_trips.csv"
    if not failed_path.exists():
        raise FileNotFoundError(f"Missing {failed_path}. Run `python d3qn/error_analysis_multi.py` first.")
    failed = pd.read_csv(failed_path)
    nets = {}
    for seed in sorted(failed["model_seed"].unique()):
        ckpt = RESULT_DIR / f"d3qn_multi_seed{int(seed)}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing {ckpt} for failed-trip replay.")
        nets[int(seed)] = dm.load_model(ckpt)[0]

    env = ctx["dynamic_env"]
    rows = []
    for _, row in failed.iterrows():
        m_seed = int(row["model_seed"])
        t_seed = int(row["trip_seed"])
        pol = dm.make_policy(nets[m_seed])
        env.reset(seed=t_seed)
        positions = [env.pos]
        two_cell_osc = 0
        done = False
        info = {}
        while not done:
            _, _, term, trunc, info = env.step(pol(env))
            positions.append(env.pos)
            if len(positions) >= 3 and positions[-1] == positions[-3] and positions[-1] != positions[-2]:
                two_cell_osc += 1
            done = term or trunc

        unique_last_20 = len(set(positions[-20:]))
        if info.get("delivered_all", False):
            cause = "delivered"
        elif two_cell_osc >= 5:
            cause = "two_cell_oscillation"
        elif unique_last_20 <= 6:
            cause = "local_cycle"
        else:
            cause = "wandering_step_limit"

        rows.append({
            "scenario": row["scenario"],
            "model_seed": m_seed,
            "trip_seed": t_seed,
            "traffic": row["traffic"],
            "weather": row["weather"],
            "k": int(row["k"]),
            "arrival_step": int(row["arrival_step"]),
            "steps_taken": int(info.get("steps", 0)),
            "delivered_all": bool(info.get("delivered_all", False)),
            "remaining_at_end": len(env.active),
            "two_cell_oscillations": two_cell_osc,
            "unique_cells_last_20": unique_last_20,
            "cause": cause,
        })
    diag = pd.DataFrame(rows)
    diag.to_csv(RESULT_DIR / "failed_trips_diagnosis.csv", index=False)
    print("\n=== [3] Failed-Trip Replay Diagnosis ===")
    print(diag["cause"].value_counts().to_string())
    return diag


def run_part_a_significance() -> pd.DataFrame:
    summary_path = BASE_DIR / "compare" / "part_a_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    per_seed = pd.DataFrame(data["per_seed"])
    d3qn = per_seed[per_seed["model"] == "D3QN"].sort_values("training_seed")
    rows = []
    for model in ("Q-Learning", "DQN", "Double DQN", "Dueling DQN"):
        other = per_seed[per_seed["model"] == model].sort_values("training_seed")
        for metric in ("reward", "delivered", "on_time", "hotspot_steps"):
            a = d3qn[metric].to_numpy(dtype=np.float64)
            b = other[metric].to_numpy(dtype=np.float64)
            if np.allclose(a, b):
                t_stat, p_val = 0.0, 1.0
            else:
                res = ttest_ind(a, b, equal_var=False)
                t_stat, p_val = float(res.statistic), float(res.pvalue)
            rows.append({
                "comparison": f"D3QN minus {model}",
                "metric": metric,
                "d3qn_mean": round(float(a.mean()), 4),
                "d3qn_std": round(float(a.std(ddof=1)), 4),
                "other_mean": round(float(b.mean()), 4),
                "other_std": round(float(b.std(ddof=1)), 4),
                "mean_diff": round(float(a.mean() - b.mean()), 4),
                "welch_t": round(t_stat, 3),
                "welch_p": round(p_val, 4),
                "n_seeds": len(a),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "part_a_welch_test.csv", index=False)
    print("\n=== [4] Part A 5-Seed Welch's t-Test (scipy.stats.ttest_ind, equal_var=False) ===")
    print(df[df["metric"] == "reward"].to_string(index=False))
    return df


def main() -> None:
    torch.set_num_threads(1)
    ctx = dm.make_context(False)
    run_hotspot_greedy_check(ctx, episodes=500)
    run_mixed_ensemble_check(ctx, episodes=500)
    run_failed_trip_diagnosis(ctx)
    run_part_a_significance()


if __name__ == "__main__":
    main()
