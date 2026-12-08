"""TEMPORARY Developer Diagnostics & RL Sanity-Check Page.

Delete this single file (`pages/4_Dev_Diagnostics.py`) before final submission
and its sidebar link disappears automatically.
"""
import random
import sys
from collections import deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from compare.learning_view import (
    ACTION_NAMES,
    catalog as demo_catalog,
    fastest_time_policy,
    load_policy,
    replay,
)
from compare.multi_route_animation import multi_animation_html
from compare.route_animation import race_animation_html
from env import DeliveryEnv, load_orders
from env_multi import MultiDeliveryEnv, planner_policy_multi, split_orders_3way
from shared import split_orders_single_3way
from ui_shared import apply_theme, html_kpi, page_hero, sidebar_header

DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
MULTI_RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
SINGLE_MODELS = ("Dueling DQN", "D3QN", "Double DQN", "DQN", "Q-Learning")
MULTI_MODELS = ("D3QN ensemble", "D3QN", "Dueling DQN", "Double DQN", "DQN")
CHECKPOINT_MAP = {
    "DQN": "dqn", "Double DQN": "double_dqn", "Dueling DQN": "dueling_dqn", "D3QN": "d3qn"
}

st.set_page_config(page_title="Dev Diagnostics (Temp)", page_icon="🛠️", layout="wide")
apply_theme()

with st.sidebar:
    sidebar_header("pages/4_Dev_Diagnostics.py")

page_hero(
    "Developer tool · temporary",
    "RL Sanity-Check & Diagnostics",
    "Audit models for dumb behavior (loops, wall bumps, avoidable jams, Q-explosion), inspect worst-case trips, or run a live mini-training sanity check. Delete `pages/4_Dev_Diagnostics.py` to remove this page.",
)
st.write("")


@st.cache_resource(show_spinner="Loading datasets & models...")
def load_dev_resources():
    orders = load_orders(DATA_PATH)
    tr_s, val_s, te_s, max_km_s = split_orders_single_3way(orders)
    tr_m, val_m, te_m = split_orders_3way(orders)
    max_km_m = float(tr_m["distance_km"].quantile(0.95))

    cat = demo_catalog() or {}
    single_policies = {}
    for name in SINGLE_MODELS:
        stages = cat.get("models", {}).get(name, {}).get("stages", [])
        best = next((s for s in stages if s.get("kind") == "best"), stages[0] if stages else None)
        if best and (BASE_DIR / "compare" / "checkpoints" / best["file"]).is_file():
            try:
                single_policies[name] = load_policy(name, best)
            except Exception:
                pass

    multi_policies = {}
    try:
        import d3qn_multi as dm
        from ensemble_multi import make_ensemble_policy

        paths = sorted(MULTI_RESULT_DIR.glob("d3qn_multi_seed*.pt"))
        if len(paths) >= 2:
            multi_policies["D3QN ensemble"] = make_ensemble_policy([dm.load_model(p)[0] for p in paths])
        runs_csv = MULTI_RESULT_DIR / "ladder_default_runs.csv"
        if runs_csv.exists():
            rdf = pd.read_csv(runs_csv)
            for name, slug in CHECKPOINT_MAP.items():
                sub = rdf[rdf["variant"] == name].copy()
                sub["path"] = sub["seed"].map(lambda s: MULTI_RESULT_DIR / f"ladder_default_{slug}_seed{int(s)}.pt")
                sub = sub[sub["path"].map(Path.exists)]
                if not sub.empty:
                    best = sub.sort_values(["success_rate", "on_time_order_rate", "avg_reward"], ascending=[False, False, False]).iloc[0]
                    multi_policies[name] = dm.make_policy(dm.load_model(best["path"])[0])
    except Exception:
        pass

    return {
        "tr_s": tr_s, "te_s": te_s, "max_km_s": max_km_s,
        "te_m": te_m, "max_km_m": max_km_m,
        "catalog": cat,
        "single_policies": single_policies,
        "multi_policies": multi_policies,
    }


res = load_dev_resources()


def make_single_env(condition: str):
    if condition == "Seen map (seed 0)":
        return DeliveryEnv(res["te_s"], map_seed=0, hotspot_frac=0.15, max_km=res["max_km_s"]), False
    if condition == "Unseen map (seed 202)":
        return DeliveryEnv(res["te_s"], map_seed=202, hotspot_frac=0.15, max_km=res["max_km_s"]), False
    return DeliveryEnv(res["te_s"], map_seed=202, hotspot_frac=0.30, max_km=res["max_km_s"]), True


def make_multi_env(condition: str):
    if condition == "Normal map (seed 0)":
        return MultiDeliveryEnv(res["te_m"], map_seed=0, hotspot_frac=0.15, max_km=res["max_km_m"]), False
    if condition == "Unseen map (seed 123)":
        return MultiDeliveryEnv(res["te_m"], map_seed=123, hotspot_frac=0.15, max_km=res["max_km_m"]), False
    if condition == "New order mid-trip":
        return MultiDeliveryEnv(res["te_m"], map_seed=0, hotspot_frac=0.15, max_km=res["max_km_m"], dynamic=True), False
    return MultiDeliveryEnv(res["te_m"], map_seed=123, hotspot_frac=0.30, max_km=res["max_km_m"]), True


def audit_single(policy, condition: str, n_trips: int):
    env, force_extreme = make_single_env(condition)
    env_oracle, _ = make_single_env(condition)
    q_fn = getattr(policy, "q_values", None)
    rows = []
    q_samples = []
    for seed in range(n_trips):
        env.reset(seed=seed)
        env_oracle.reset(seed=seed)
        if force_extreme:
            env.traffic, env.weather = 3, 3
            env_oracle.traffic, env_oracle.weather = 3, 3

        # Run AI
        wall_bumps, loops, hot_ai, rew_ai = 0, 0, 0, 0.0
        prev_pos, done = None, False
        info_ai = {}
        while not done:
            before = env.pos
            if q_fn is not None:
                qs = q_fn(env)
                q_samples.append((float(np.mean(qs)), float(np.max(np.abs(qs)))))
            a = int(policy(env))
            _, r, term, trunc, info_ai = env.step(a)
            rew_ai += r
            if env.pos == before:
                wall_bumps += 1
            if prev_pos is not None and env.pos == prev_pos:
                loops += 1
            if env.hotspots[env.pos]:
                hot_ai += 1
            prev_pos = before
            done = term or trunc

        # Run Dijkstra oracle on exact same episode
        hot_orc, rew_orc, done = 0, 0.0, False
        info_orc = {}
        while not done:
            a = int(fastest_time_policy(env_oracle))
            _, r, term, trunc, info_orc = env_oracle.step(a)
            rew_orc += r
            if env_oracle.hotspots[env_oracle.pos]:
                hot_orc += 1
            done = term or trunc

        rows.append({
            "seed": seed,
            "delivered": bool(info_ai["delivered"]),
            "ai_min": round(float(info_ai["elapsed_min"]), 1),
            "oracle_min": round(float(info_orc["elapsed_min"]), 1),
            "extra_min": round(float(info_ai["elapsed_min"] - info_orc["elapsed_min"]), 1),
            "ai_jams": hot_ai,
            "oracle_jams": hot_orc,
            "wall_bumps": wall_bumps,
            "backtrack_loops": loops,
            "steps": int(info_ai["steps"]),
            "regret_pts": round(float(rew_orc - rew_ai), 2),
        })
    df = pd.DataFrame(rows)
    q_mean = float(np.mean([q[0] for q in q_samples])) if q_samples else float("nan")
    q_max_abs = float(np.max([q[1] for q in q_samples])) if q_samples else float("nan")
    return df, q_mean, q_max_abs


def audit_multi(policy, condition: str, n_trips: int):
    env, force_extreme = make_multi_env(condition)
    env_oracle, _ = make_multi_env(condition)
    rows = []
    for seed in range(n_trips):
        env.reset(seed=seed)
        env_oracle.reset(seed=seed)
        if force_extreme:
            env.traffic, env.weather = 3, 3
            env_oracle.traffic, env_oracle.weather = 3, 3

        wall_bumps, loops, hot_ai, rew_ai = 0, 0, 0, 0.0
        prev_pos, done = None, False
        info_ai = {}
        while not done:
            before = env.pos
            a = int(policy(env))
            _, r, term, trunc, info_ai = env.step(a)
            rew_ai += r
            if env.pos == before:
                wall_bumps += 1
            if prev_pos is not None and env.pos == prev_pos:
                loops += 1
            if env.hotspots[env.pos]:
                hot_ai += 1
            prev_pos = before
            done = term or trunc

        hot_orc, rew_orc, done = 0, 0.0, False
        info_orc = {}
        while not done:
            a = int(planner_policy_multi(env_oracle))
            _, r, term, trunc, info_orc = env_oracle.step(a)
            rew_orc += r
            if env_oracle.hotspots[env_oracle.pos]:
                hot_orc += 1
            done = term or trunc

        rows.append({
            "seed": seed,
            "customers": int(info_ai["k"]),
            "delivered": bool(info_ai["delivered"]),
            "ai_min": round(float(info_ai["elapsed_min"]), 1),
            "oracle_min": round(float(info_orc["elapsed_min"]), 1),
            "extra_min": round(float(info_ai["elapsed_min"] - info_orc["elapsed_min"]), 1),
            "ai_jams": hot_ai,
            "oracle_jams": hot_orc,
            "wall_bumps": wall_bumps,
            "backtrack_loops": loops,
            "steps": int(info_ai["steps"]),
            "regret_pts": round(float(rew_orc - rew_ai), 2),
        })
    return pd.DataFrame(rows)


tab_audit, tab_milestones, tab_live_train = st.tabs([
    "🔍 1 · Dumb-Behavior Audit",
    "📈 2 · Milestone Sanity (0 → Final)",
    "⚡ 3 · Live Mini-Training Check",
])


# ==============================================================================
# TAB 1 · DUMB-BEHAVIOR AUDIT & WORST-CASE FORENSIC INSPECTOR
# ==============================================================================
with tab_audit:
    c1, c2, c3, c4 = st.columns([1.1, 1.3, 1.5, 0.9])
    mode = c1.segmented_control("Task", ["Single-order", "Multi-order"], default="Single-order", required=True) or "Single-order"
    if mode == "Single-order":
        avail_models = list(res["single_policies"])
        model_name = c2.selectbox("Model", avail_models)
        condition = c3.selectbox("Test condition", ["Unseen map (seed 202)", "Seen map (seed 0)", "Extreme (Jam+Storm+30%)"])
    else:
        avail_models = list(res["multi_policies"])
        model_name = c2.selectbox("Model", avail_models)
        condition = c3.selectbox("Test condition", ["Normal map (seed 0)", "Unseen map (seed 123)", "New order mid-trip", "Extreme (Jam+Storm+30%)"])
    n_trips = int(c4.selectbox("Trips", [50, 100, 200], index=1))

    if not avail_models:
        st.warning("No saved models available for this task.")
    else:
        audit_key = (mode, model_name, condition, n_trips)
        if st.button("▶ Run audit", type="primary") or st.session_state.get("dev_audit_key") == audit_key:
            if st.session_state.get("dev_audit_key") != audit_key:
                with st.spinner(f"Auditing {model_name} across {n_trips} trips vs. Dijkstra oracle..."):
                    if mode == "Single-order":
                        df, q_mean, q_max = audit_single(res["single_policies"][model_name], condition, n_trips)
                    else:
                        df = audit_multi(res["multi_policies"][model_name], condition, n_trips)
                        q_mean, q_max = float("nan"), float("nan")
                st.session_state["dev_audit_key"] = audit_key
                st.session_state["dev_audit_df"] = df
                st.session_state["dev_audit_q"] = (q_mean, q_max)

            df = st.session_state["dev_audit_df"]
            q_mean, q_max = st.session_state["dev_audit_q"]

            timeouts = int((~df["delivered"]).sum())
            walls = int(df["wall_bumps"].sum())
            loops = int(df["backtrack_loops"].sum())
            extra_min = float(df["extra_min"].mean())
            extra_jams = float((df["ai_jams"] - df["oracle_jams"]).mean())

            verdict_ok = timeouts == 0 and walls == 0 and loops <= max(2, n_trips // 25) and extra_min < 2.5
            if verdict_ok:
                st.success(
                    f"**PASS — Not dumb!** {model_name} completed **{df['delivered'].mean():.1%}** of {n_trips} trips "
                    f"with **{walls} wall bumps**, **{loops} backtrack loops**, and only **{extra_min:+.2f} min** avg gap vs. full-map Dijkstra."
                )
            else:
                st.error(
                    f"**FLAGS FOUND:** {timeouts} timeouts · {walls} wall bumps · {loops} backtrack loops · "
                    f"{extra_min:+.2f} min avg extra time vs. Dijkstra. Inspect the worst trips below."
                )

            st.markdown(
                '<div class="kpi-grid">'
                + html_kpi("✅", "Delivered", f"{df['delivered'].mean():.1%}", f"{timeouts} timeout(s)", "good" if timeouts == 0 else "bad")
                + html_kpi("🧱", "Wall bumps", str(walls), f"Across {n_trips} trips", "good" if walls == 0 else "bad")
                + html_kpi("🔁", "Backtrack loops", str(loops), "A → B → A oscillations", "good" if loops == 0 else "bad")
                + html_kpi("⏱️", "Gap vs. Dijkstra", f"{extra_min:+.2f} min", f"{extra_jams:+.2f} extra jams/trip", "good" if extra_min < 1.5 else "bad")
                + "</div>",
                unsafe_allow_html=True,
            )
            if np.isfinite(q_mean):
                st.caption(f"Q-value health: mean Q = **{q_mean:.2f}**, max |Q| = **{q_max:.2f}** (bounded & stable if < 200).")

            worst = df.sort_values(["delivered", "regret_pts"], ascending=[True, False]).head(12)
            st.markdown("**Worst 12 trips (highest regret vs. full-map Dijkstra)**")
            st.dataframe(worst, hide_index=True, width="stretch")

            inspect_seed = int(st.selectbox(
                "Inspect a trip in detail (from worst trips)",
                worst["seed"].tolist(),
                format_func=lambda s: (
                    f"Seed {s} · regret {df.loc[df['seed'] == s, 'regret_pts'].iloc[0]:+.1f} pts · "
                    f"extra {df.loc[df['seed'] == s, 'extra_min'].iloc[0]:+.1f} min · "
                    f"delivered={df.loc[df['seed'] == s, 'delivered'].iloc[0]}"
                ),
            ))

            if mode == "Single-order":
                env_one, force_ext = make_single_env(condition)
                env_one.reset(seed=inspect_seed)
                if force_ext:
                    env_one.traffic, env_one.weather = 3, 3
                scen = {"env": env_one, "start": env_one.pos, "dest": env_one.dest}
                ai_trace = replay(res["single_policies"][model_name], res["te_s"], scen, include_brain=True)
                orc_trace = replay(fastest_time_policy, res["te_s"], scen, include_brain=True)

                st.iframe(
                    race_animation_html(
                        f"{model_name} (AI)", f"{ai_trace['minutes']:.1f} min · {ai_trace['hotspot_hits']} jams", ai_trace,
                        "Dijkstra Oracle (Full Map)", f"{orc_trace['minutes']:.1f} min · {orc_trace['hotspot_hits']} jams", orc_trace,
                    ),
                    height=540,
                )

                # Step-by-step forensic table
                step_rows = []
                for idx, mv in enumerate(ai_trace["moves"]):
                    pos_before = ai_trace["points"][idx]
                    pos_after = ai_trace["points"][idx + 1]
                    qs = mv.get("q_values", [np.nan] * 4)
                    sorted_q = sorted(qs, reverse=True)
                    margin = round(sorted_q[0] - sorted_q[1], 3) if not np.isnan(sorted_q[0]) else np.nan
                    flags = []
                    if pos_after == pos_before:
                        flags.append("WALL")
                    if idx > 0 and pos_after == ai_trace["points"][idx - 1]:
                        flags.append("LOOP")
                    if mv.get("hit_jam"):
                        flags.append("JAM")
                    step_rows.append({
                        "Step": idx + 1,
                        "Pos": str(tuple(pos_before)),
                        "Action": mv["action"],
                        "Q(Up)": qs[0], "Q(Down)": qs[1], "Q(Left)": qs[2], "Q(Right)": qs[3],
                        "Q-margin": margin,
                        "Neighbors (U/D/L/R)": "/".join(mv.get("neighbors", [])),
                        "Reward": mv["reward"],
                        "Flags": ", ".join(flags) or "ok",
                    })
                with st.expander("Step-by-step Q-value forensic table", expanded=True):
                    st.dataframe(pd.DataFrame(step_rows), hide_index=True, width="stretch")
            else:
                env_m, force_ext = make_multi_env(condition)
                env_m.reset(seed=inspect_seed)
                if force_ext:
                    env_m.traffic, env_m.weather = 3, 3
                start_m, n0 = env_m.pos, len(env_m.dests)
                trail, moves, events, delivered_at = [env_m.pos], [], [], {}
                new_step, total_r, hot_m, done, info_m = None, 0.0, 0, False, {}
                pol_m = res["multi_policies"][model_name]
                while not done:
                    bf, bn, bp = list(env_m.delivered_flags), len(env_m.dests), env_m.pos
                    a = int(pol_m(env_m))
                    _, rw, tm, trc, info_m = env_m.step(a)
                    total_r += rw
                    hot_m += int(env_m.hotspots[env_m.pos])
                    trail.append(env_m.pos)
                    if len(env_m.dests) > bn and new_step is None:
                        new_step = env_m.steps
                    for i, (b_f, a_f) in enumerate(zip(bf, env_m.delivered_flags)):
                        if a_f and not b_f:
                            events.append((env_m.steps, i))
                            delivered_at[i] = float(env_m.elapsed_min)
                    moves.append({
                        "action": ACTION_NAMES[a], "reward": round(float(rw), 2),
                        "total": round(float(total_r), 2), "minutes": round(float(env_m.elapsed_min), 1),
                        "feedback": "Jam" if env_m.hotspots[env_m.pos] else "Wall" if env_m.pos == bp else "Move",
                        "delivered_count": int(info_m["n_delivered"]), "order_count": int(info_m["k"]),
                    })
                    done = tm or trc
                run_obj = dict(
                    trail=trail, moves=moves, start=start_m, dests=list(env_m.dests),
                    deadlines=list(env_m.deadlines), events=events, new_order_step=new_step,
                    n_initial=n0, delivered_at=delivered_at, reward=total_r, hot=hot_m,
                    info=info_m, hotspots=env_m.hotspots.copy(), pickup=None,
                )
                st.iframe(multi_animation_html(model_name, {"label": "Audited trip", "episode": 4000}, run_obj), height=500)


# ==============================================================================
# TAB 2 · MILESTONE SANITY (EP 0 -> 50 -> 100 -> 150 -> 200 -> 300 -> FINAL)
# ==============================================================================
with tab_milestones:
    st.markdown("Check that wall bumps, loops, and regret drop monotonically from episode 0 to final without Q-value explosion.")
    cat = res["catalog"]
    ms_models = [m for m in SINGLE_MODELS if m in cat.get("models", {})]
    c_m1, c_m2 = st.columns([1.4, 1.4])
    ms_model = c_m1.selectbox("Saved model", ms_models, key="dev_ms_model")
    ms_cond = c_m2.selectbox("Map", ["Unseen map (seed 202)", "Seen map (seed 0)"], key="dev_ms_cond")

    if st.button("▶ Run milestone check (50 trips × each stage)", type="primary"):
        stages = [
            s for s in cat["models"][ms_model]["stages"]
            if s["kind"] in ("milestone", "final") and (BASE_DIR / "compare" / "checkpoints" / s["file"]).is_file()
        ]
        stages = sorted(stages, key=lambda s: s["episode"])
        ms_rows = []
        bar = st.progress(0.0, text="Evaluating saved training checkpoints...")
        for i, stage in enumerate(stages):
            pol = load_policy(ms_model, stage)
            df_s, q_mean, q_max = audit_single(pol, ms_cond, 50)
            ms_rows.append({
                "Episode": int(stage["episode"]),
                "Stage": stage["label"],
                "Delivered (%)": round(df_s["delivered"].mean() * 100, 1),
                "Wall bumps": int(df_s["wall_bumps"].sum()),
                "Loops": int(df_s["backtrack_loops"].sum()),
                "Gap vs Dijkstra (min)": round(df_s["extra_min"].mean(), 2),
                "Mean Q": round(q_mean, 2) if np.isfinite(q_mean) else None,
                "Max |Q|": round(q_max, 2) if np.isfinite(q_max) else None,
            })
            bar.progress((i + 1) / len(stages), text=f"Evaluated episode {stage['episode']:,}")
        bar.empty()
        ms_df = pd.DataFrame(ms_rows)
        st.dataframe(ms_df, hide_index=True, width="stretch")

        ch1, ch2 = st.columns(2)
        ch1.altair_chart(
            alt.Chart(ms_df).mark_line(point=True, color="#15803d").encode(
                x=alt.X("Episode:Q", title="Training episodes"),
                y=alt.Y("Delivered (%):Q", scale=alt.Scale(domain=[0, 105])),
                tooltip=["Stage", "Episode", "Delivered (%)", "Wall bumps", "Loops"],
            ).properties(height=240, title="Delivery success climbing"),
            width="stretch",
        )
        ch2.altair_chart(
            alt.Chart(ms_df).mark_line(point=True, color="#dc2626").encode(
                x=alt.X("Episode:Q", title="Training episodes"),
                y=alt.Y("Loops:Q", title="Backtrack loops (50 trips)"),
                tooltip=["Stage", "Episode", "Loops", "Wall bumps"],
            ).properties(height=240, title="Dumb loops disappearing"),
            width="stretch",
        )


# ==============================================================================
# TAB 3 · LIVE MINI-TRAINING SANITY CHECK (PROVE LEARNING FROM SCRATCH)
# ==============================================================================
with tab_live_train:
    st.markdown(
        "Train a **brand-new agent from scratch right now** (no saved weights!) to verify the actual RL update loop learns cleanly in real time."
    )
    lc1, lc2, lc3 = st.columns([1.2, 1.0, 1.0])
    algo = lc1.segmented_control("Algorithm", ["Q-Learning (fast, ~2s)", "D3QN Neural Net (~10s)"], default="Q-Learning (fast, ~2s)", required=True)
    n_eps = int(lc2.slider("Live training episodes", 100, 600, 300, 50))
    lr_seed = int(lc3.number_input("Random seed", 0, 999, 42))

    if st.button("⚡ Train fresh agent LIVE now", type="primary"):
        env_tr = DeliveryEnv(res["tr_s"], map_seed=0, hotspot_frac=0.15, max_km=res["max_km_s"])
        env_tr.rng = np.random.default_rng(lr_seed)
        rng_py = random.Random(lr_seed)
        rewards_log, succ_log, eps_log = [], [], []
        prog = st.progress(0.0, text="Starting from random weights...")
        chart_slot = st.empty()

        if algo.startswith("Q-Learning"):
            from q_learning.q_learning_pipeline import TabularQLearningAgent, make_ql_policy

            agent = TabularQLearningAgent(alpha=0.15, gamma=0.95, weight_decay=1e-3, state_mode="refined")
            for ep in range(1, n_eps + 1):
                eps = max(0.05, 1.0 - ep / (n_eps * 0.7))
                env_tr.reset()
                s = agent.extract_state(env_tr)
                done, ep_r, info = False, 0.0, {"delivered": False}
                while not done:
                    a = agent.select_action(s, eps, rng_py)
                    _, r, term, trunc, info = env_tr.step(a)
                    s2 = agent.extract_state(env_tr)
                    agent.update(s, a, r, s2, term)
                    s, ep_r, done = s2, ep_r + r, term or trunc
                rewards_log.append(ep_r)
                succ_log.append(float(info["delivered"]))
                eps_log.append(ep)
                if ep % 25 == 0 or ep == n_eps:
                    prog.progress(ep / n_eps, text=f"Episode {ep}/{n_eps} · recent success {np.mean(succ_log[-50:]):.0%} · recent reward {np.mean(rewards_log[-50:]):.1f}")
                    live_df = pd.DataFrame({
                        "Episode": eps_log,
                        "Rolling Reward": pd.Series(rewards_log).rolling(25, min_periods=1).mean(),
                        "Rolling Success (%)": pd.Series(succ_log).rolling(25, min_periods=1).mean() * 100,
                    })
                    chart_slot.line_chart(live_df.set_index("Episode")[["Rolling Success (%)"]], height=220)
            live_pol = make_ql_policy(agent)
        else:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from compare.part_a_comparison import ComparableQNetwork
            from dqn.dqn_v3 import features_v3
            from dqn.targets import bellman_targets

            torch.manual_seed(lr_seed)
            online = ComparableQNetwork(hidden=64, dueling=True)
            target = ComparableQNetwork(hidden=64, dueling=True)
            target.load_state_dict(online.state_dict())
            opt = optim.Adam(online.parameters(), lr=2e-3)
            buf = deque(maxlen=10000)
            total_steps = 0
            for ep in range(1, n_eps + 1):
                eps = max(0.05, 1.0 - ep / (n_eps * 0.65))
                obs, _ = env_tr.reset()
                st_v = features_v3(obs, env_tr)
                done, ep_r, info = False, 0.0, {"delivered": False}
                while not done:
                    if rng_py.random() < eps:
                        a = rng_py.randrange(4)
                    else:
                        with torch.no_grad():
                            a = int(online(torch.from_numpy(st_v).unsqueeze(0)).argmax(1).item())
                    n_obs, r, term, trunc, info = env_tr.step(a)
                    st_v2 = features_v3(n_obs, env_tr)
                    buf.append((st_v, a, r / 10.0, st_v2, float(term)))
                    st_v, ep_r, done = st_v2, ep_r + r, term or trunc
                    total_steps += 1
                    if len(buf) >= 256 and total_steps % 2 == 0:
                        batch = rng_py.sample(buf, 64)
                        bs, ba, br, bs2, bd = zip(*batch)
                        bs_t = torch.tensor(np.array(bs), dtype=torch.float32)
                        ba_t = torch.tensor(ba, dtype=torch.int64).unsqueeze(1)
                        br_t = torch.tensor(br, dtype=torch.float32).unsqueeze(1)
                        bs2_t = torch.tensor(np.array(bs2), dtype=torch.float32)
                        bd_t = torch.tensor(bd, dtype=torch.float32).unsqueeze(1)
                        q = online(bs_t).gather(1, ba_t)
                        y = bellman_targets(online, target, bs2_t, br_t, bd_t, 0.95, double=True)
                        loss = nn.functional.smooth_l1_loss(q, y)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        if total_steps % 100 == 0:
                            target.load_state_dict(online.state_dict())
                rewards_log.append(ep_r)
                succ_log.append(float(info["delivered"]))
                eps_log.append(ep)
                if ep % 25 == 0 or ep == n_eps:
                    prog.progress(ep / n_eps, text=f"Episode {ep}/{n_eps} · recent success {np.mean(succ_log[-50:]):.0%} · recent reward {np.mean(rewards_log[-50:]):.1f}")
                    live_df = pd.DataFrame({
                        "Episode": eps_log,
                        "Rolling Success (%)": pd.Series(succ_log).rolling(25, min_periods=1).mean() * 100,
                    })
                    chart_slot.line_chart(live_df.set_index("Episode")[["Rolling Success (%)"]], height=220)

            online.eval()

            def live_pol(env):
                with torch.no_grad():
                    return int(online(torch.from_numpy(features_v3(env._obs(), env)).unsqueeze(0)).argmax(1).item())

        prog.empty()
        eval_df, _, _ = audit_single(live_pol, "Seen map (seed 0)", 30)
        st.success(
            f"Freshly trained **{algo.split()[0]}** ({n_eps} episodes) achieved "
            f"**{eval_df['delivered'].mean():.1%}** delivery rate on 30 held-out test orders "
            f"({int(eval_df['wall_bumps'].sum())} wall bumps, {int(eval_df['backtrack_loops'].sum())} loops, "
            f"{eval_df['extra_min'].mean():+.1f} min vs. Dijkstra)."
        )
