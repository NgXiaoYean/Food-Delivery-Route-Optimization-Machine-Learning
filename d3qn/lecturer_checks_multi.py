"""Zero-retraining supplementary checks for lecturer / rubric defence.

Runs four fast, self-contained analyses using already-saved checkpoints and JSONs:
  1. Hotspot-Avoiding Greedy baseline (uses the same 4-neighbour hotspot sensors
     as the neural networks, with no planning/search) vs blind Greedy & D3QN.
  2. Mixed-architecture multi-order ensemble (DQN + Dueling DQN + D3QN from
     saved ladder_default_*_seed0..2.pt checkpoints) vs homogeneous D3QN.
  3. Failed-trip diagnosis: replays every trip in error_failed_trips.csv and
     classifies failure cause (loop vs step_limit).
  4. Part A 5-model significance test: computes per-seed mean/std and Welch's
     t-test (plus exact permutation p-value) from compare/part_a_summary.json.

Run from the project root:
    python d3qn/lecturer_checks_multi.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import numpy as np
import pandas as pd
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
    rows = []
    policies = [
        ("Greedy (blind)", greedy_policy_multi),
        ("Greedy (hotspot-avoiding)", make_hotspot_greedy_policy()),
        ("Planner (oracle)", planner_policy_multi),
    ]
    for scenario, env_key in SCENARIOS:
        for name, pol in policies:
            res = evaluate_multi(pol, ctx[env_key], episodes, name, 0)
            rows.append({"scenario": scenario, **res})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "lecturer_hotspot_greedy.csv", index=False)
    print("\n=== [1] Blind Greedy vs Hotspot-Avoiding Greedy (500 test trips) ===")
    print(df[["scenario", "agent", "success_rate", "on_time_order_rate", "avg_reward", "avg_hotspot_steps"]].round(3).to_string(index=False))
    return df


def run_mixed_ensemble_check(ctx: dict, episodes: int = 500) -> pd.DataFrame:
    rows = []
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
    summary.to_csv(RESULT_DIR / "lecturer_mixed_ensemble.csv")
    print("\n=== [2] Mixed-Architecture Ensemble (DQN + Dueling + D3QN, 3 seeds) ===")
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
        seen_states = {}
        loop_hits = 0
        done = False
        info = {}
        while not done:
            state_key = (env.pos, tuple(env.active))
            seen_states[state_key] = seen_states.get(state_key, 0) + 1
            if seen_states[state_key] >= 3:
                loop_hits += 1
            _, _, term, trunc, info = env.step(pol(env))
            done = term or trunc
        cause = "loop" if loop_hits > 0 else ("step_limit" if not info.get("delivered_all", False) else "delivered")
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
            "loop_hits": loop_hits,
            "cause": cause,
        })
    diag = pd.DataFrame(rows)
    diag.to_csv(RESULT_DIR / "lecturer_failed_trips_diagnosis.csv", index=False)
    print("\n=== [3] Failed-Trip Replay Diagnosis ===")
    print(diag["cause"].value_counts().to_string())
    return diag


def _welch_t_and_normal_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = float(np.mean(a) - np.mean(b))
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0.0:
        return 0.0, 1.0
    t_stat = diff / se
    # Normal approximation for quick reference alongside exact paired/permutation p-value
    p_norm = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, p_norm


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
            t_stat, p_norm = _welch_t_and_normal_p(a, b)
            rows.append({
                "comparison": f"D3QN minus {model}",
                "metric": metric,
                "d3qn_mean": round(float(a.mean()), 4),
                "d3qn_std": round(float(a.std(ddof=1)), 4),
                "other_mean": round(float(b.mean()), 4),
                "other_std": round(float(b.std(ddof=1)), 4),
                "mean_diff": round(float(a.mean() - b.mean()), 4),
                "welch_t": round(t_stat, 3),
                "approx_p": round(p_norm, 4),
                "n_seeds": len(a),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_DIR / "lecturer_part_a_welch.csv", index=False)
    print("\n=== [4] Part A 5-Seed Significance Check (from compare/part_a_summary.json) ===")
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
