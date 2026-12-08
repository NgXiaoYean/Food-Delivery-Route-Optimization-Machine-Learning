"""Model Reliability, Multi-Model Stress Comparison & Live Training Audit."""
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
    random_baseline_policy,
    replay,
    shortest_distance_policy,
)
from compare.multi_route_animation import multi_animation_html
from compare.route_animation import race_animation_html
from env import DeliveryEnv
from env_multi import MultiDeliveryEnv, greedy_policy_multi, planner_policy_multi, split_orders_3way
from shared import split_orders_single_3way
from ui_cache import load_orders_cached, read_csv
from ui_shared import apply_theme, html_kpi, page_hero, section_title, sidebar_header

DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
MULTI_RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
SINGLE_RL_MODELS = ("Q-Learning", "DQN", "Double DQN", "D3QN", "Dueling DQN")  # same order as the demo pages
MULTI_RL_MODELS = ("DQN", "Double DQN", "D3QN", "Dueling DQN")


def sorted_like(names, options):
    """Return the chosen names in the order they appear in `options`."""
    chosen = set(names)
    return [n for n in options if n in chosen]


def ordered_multiselect(label, options, defaults, key):
    """Multiselect whose chips always follow the `options` order (Streamlit appends new picks at the end)."""
    if key not in st.session_state:
        st.session_state[key] = sorted_like(defaults, options)

    def _keep_order():
        st.session_state[key] = sorted_like(st.session_state[key], options)

    return st.multiselect(label, options=options, key=key, on_change=_keep_order)
CHECKPOINT_MAP = {
    "DQN": "dqn", "Double DQN": "double_dqn", "Dueling DQN": "dueling_dqn", "D3QN": "d3qn"
}

st.set_page_config(page_title="Delivery Route RL · Stress test & audit", page_icon="🧪", layout="wide")
apply_theme()

with st.sidebar:
    sidebar_header("pages/4_Dev_Diagnostics.py")

page_hero(
    "Technical · Stress test & audit",
    "Agent Reliability & Side-by-Side Stress Test",
    "Technical diagnostics for lecturers & reviewers: stress-test multiple agents on unseen maps and extreme traffic, inspect worst-case trips against Dijkstra, or train a fresh agent live.",
)


@st.cache_resource(show_spinner="Preparing datasets & checkpoint index...")
def load_audit_resources():
    orders = load_orders_cached(DATA_PATH)
    tr_s, val_s, te_s, max_km_s = split_orders_single_3way(orders)
    tr_m, val_m, te_m = split_orders_3way(orders)
    max_km_m = float(tr_m["distance_km"].quantile(0.95))

    cat = demo_catalog() or {}
    single_specs = {}
    for name in SINGLE_RL_MODELS:
        stages = cat.get("models", {}).get(name, {}).get("stages", [])
        best = next((s for s in stages if s.get("kind") == "best"), stages[0] if stages else None)
        if best and (BASE_DIR / "compare" / "checkpoints" / best["file"]).is_file():
            single_specs[name] = ("demo", best["file"])
    single_specs["Greedy (Straight)"] = ("builtin", "greedy")
    single_specs["Random"] = ("builtin", "random")

    # Insertion order = picker order: single agents, then the ensemble, then the baselines.
    multi_specs = {}
    runs_csv = MULTI_RESULT_DIR / "ladder_default_runs.csv"
    if runs_csv.exists():
        rdf = read_csv(runs_csv)
        for name in MULTI_RL_MODELS:
            slug = CHECKPOINT_MAP[name]
            sub = rdf[rdf["variant"] == name].copy()
            sub["path"] = sub["seed"].map(lambda s: MULTI_RESULT_DIR / f"ladder_default_{slug}_seed{int(s)}.pt")
            sub = sub[sub["path"].map(Path.exists)]
            if not sub.empty:
                best = sub.sort_values(
                    ["success_rate", "on_time_order_rate", "avg_reward"],
                    ascending=[False, False, False],
                ).iloc[0]
                multi_specs[name] = ("single_pt", str(best["path"]))
    paths = sorted(MULTI_RESULT_DIR.glob("d3qn_multi_seed*.pt"))
    if len(paths) >= 2:
        multi_specs["D3QN Ensemble"] = ("ensemble", tuple(str(p) for p in paths))
    multi_specs["Greedy (Nearest-first)"] = ("builtin", "greedy")
    multi_specs["Random"] = ("builtin", "random")

    return {
        "tr_s": tr_s, "te_s": te_s, "max_km_s": max_km_s,
        "te_m": te_m, "max_km_m": max_km_m,
        "catalog": cat,
        "single_specs": single_specs,
        "multi_specs": multi_specs,
    }


@st.cache_resource(show_spinner=False, max_entries=24)
def _load_audit_single_policy(name: str, kind: str, target: str):
    if kind == "builtin":
        return shortest_distance_policy if target == "greedy" else random_baseline_policy
    return load_policy(name, {"file": target})


@st.cache_resource(show_spinner=False, max_entries=24)
def _load_audit_multi_policy(name: str, kind: str, target):
    if kind == "builtin":
        return greedy_policy_multi if target == "greedy" else (lambda env: int(env.rng.integers(4)))
    import d3qn_multi as dm
    if kind == "single_pt":
        return dm.make_policy(dm.load_model(Path(target))[0])
    from ensemble_multi import make_ensemble_policy
    return make_ensemble_policy([dm.load_model(Path(p))[0] for p in target])


def get_single_policy(name: str):
    kind, target = res["single_specs"][name]
    return _load_audit_single_policy(name, kind, target)


def get_multi_policy(name: str):
    kind, target = res["multi_specs"][name]
    return _load_audit_multi_policy(name, kind, target)


res = load_audit_resources()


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


def _oracle_single_cache(condition: str, n_trips: int):
    env_oracle, force_extreme = make_single_env(condition)
    out = {}
    for seed in range(n_trips):
        env_oracle.reset(seed=seed)
        if force_extreme:
            env_oracle.traffic, env_oracle.weather = 3, 3
        hot_orc, rew_orc, done = 0, 0.0, False
        info_orc = {}
        while not done:
            a = int(fastest_time_policy(env_oracle))
            _, r, term, trunc, info_orc = env_oracle.step(a)
            rew_orc += r
            if env_oracle.hotspots[env_oracle.pos]:
                hot_orc += 1
            done = term or trunc
        out[seed] = (float(info_orc["elapsed_min"]), hot_orc, float(rew_orc))
    return out


def _oracle_multi_cache(condition: str, n_trips: int):
    env_oracle, force_extreme = make_multi_env(condition)
    out = {}
    for seed in range(n_trips):
        env_oracle.reset(seed=seed)
        if force_extreme:
            env_oracle.traffic, env_oracle.weather = 3, 3
        hot_orc, rew_orc, done = 0, 0.0, False
        info_orc = {}
        while not done:
            a = int(planner_policy_multi(env_oracle))
            _, r, term, trunc, info_orc = env_oracle.step(a)
            rew_orc += r
            if env_oracle.hotspots[env_oracle.pos]:
                hot_orc += 1
            done = term or trunc
        out[seed] = (float(info_orc["elapsed_min"]), hot_orc, float(rew_orc))
    return out


def audit_single(policy, condition: str, n_trips: int, oracle_cache=None):
    env, force_extreme = make_single_env(condition)
    oracle = oracle_cache if oracle_cache is not None else _oracle_single_cache(condition, n_trips)
    q_fn = getattr(policy, "q_values", None)
    rows = []
    q_samples = []
    for seed in range(n_trips):
        env.reset(seed=seed)
        if force_extreme:
            env.traffic, env.weather = 3, 3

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

        orc_min, hot_orc, rew_orc = oracle[seed]
        rows.append({
            "seed": seed,
            "delivered": bool(info_ai["delivered"]),
            "ai_min": round(float(info_ai["elapsed_min"]), 1),
            "oracle_min": round(orc_min, 1),
            "extra_min": round(float(info_ai["elapsed_min"] - orc_min), 1),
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


def audit_multi(policy, condition: str, n_trips: int, oracle_cache=None):
    env, force_extreme = make_multi_env(condition)
    oracle = oracle_cache if oracle_cache is not None else _oracle_multi_cache(condition, n_trips)
    rows = []
    for seed in range(n_trips):
        env.reset(seed=seed)
        if force_extreme:
            env.traffic, env.weather = 3, 3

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

        orc_min, hot_orc, rew_orc = oracle[seed]
        rows.append({
            "seed": seed,
            "customers": int(info_ai["k"]),
            "delivered": bool(info_ai["delivered"]),
            "ai_min": round(float(info_ai["elapsed_min"]), 1),
            "oracle_min": round(orc_min, 1),
            "extra_min": round(float(info_ai["elapsed_min"] - orc_min), 1),
            "ai_jams": hot_ai,
            "oracle_jams": hot_orc,
            "wall_bumps": wall_bumps,
            "backtrack_loops": loops,
            "steps": int(info_ai["steps"]),
            "regret_pts": round(float(rew_orc - rew_ai), 2),
        })
    return pd.DataFrame(rows)


tab_stress, tab_milestones, tab_live_train = st.tabs(
    [
        "🧪  Multi-Model Stress Test",
        "📈  Learning Sanity (0 → Final)",
        "⚡  Live Scratch Training",
    ],
    key="p4_tabs",
    on_change="rerun",
)


# ==============================================================================
# TAB 1 · MULTI-MODEL STRESS COMPARISON & WORST-TRIP INSPECTOR
# ==============================================================================
with tab_stress:
  if tab_stress.open:
    c1, c2, c3 = st.columns([1.2, 1.8, 0.9], gap="medium")
    mode = c1.selectbox("Task", ["Single-order", "Multi-order"], index=0, key="audit_task_drop")
    if mode == "Single-order":
        avail_models = list(res["single_specs"])
        default_models = [m for m in ("Dueling DQN", "D3QN", "Q-Learning", "Greedy (Straight)") if m in avail_models]
        condition = c2.selectbox(
            "Test condition",
            ["Unseen map (seed 202)", "Seen map (seed 0)", "Extreme (Jam + Storm + 30% jams)"],
            key="audit_cond_s",
        )
    else:
        avail_models = list(res["multi_specs"])
        default_models = [m for m in ("D3QN Ensemble", "D3QN", "DQN", "Greedy (Nearest-first)") if m in avail_models]
        condition = c2.selectbox(
            "Test condition",
            ["Normal map (seed 0)", "Unseen map (seed 123)", "New order mid-trip", "Extreme (Jam + Storm + 30% jams)"],
            key="audit_cond_m",
        )
    n_trips = int(c3.selectbox("Trips", [50, 100, 200], index=0, key="audit_ntrips"))

    picked_models = ordered_multiselect(
        "Models to compare head-to-head (all scored on identical trips vs. Dijkstra Oracle)",
        avail_models,
        default_models or avail_models[:3],
        key=f"audit_pick_{mode}",
    )

    if not picked_models:
        st.info("Pick at least one model above, then click **Run stress comparison**.")
    else:
        audit_key = (mode, tuple(picked_models), condition, n_trips)
        run_clicked = st.button("▶ Run stress comparison", type="primary", key="audit_run_btn")
        if run_clicked or st.session_state.get("audit_key") == audit_key:
            if st.session_state.get("audit_key") != audit_key:
                bar = st.progress(0.0, text=f"Computing Dijkstra Oracle baseline on {n_trips} trips...")
                oracle = (
                    _oracle_single_cache(condition, n_trips)
                    if mode == "Single-order"
                    else _oracle_multi_cache(condition, n_trips)
                )
                per_model = {}
                summary_rows = []
                for idx, m_name in enumerate(picked_models):
                    bar.progress((idx + 0.2) / len(picked_models), text=f"Auditing {m_name} ({idx + 1}/{len(picked_models)})...")
                    if mode == "Single-order":
                        df_m, q_mean, q_max = audit_single(get_single_policy(m_name), condition, n_trips, oracle_cache=oracle)
                    else:
                        df_m = audit_multi(get_multi_policy(m_name), condition, n_trips, oracle_cache=oracle)
                        q_mean, q_max = float("nan"), float("nan")
                    per_model[m_name] = (df_m, q_mean, q_max)
                    summary_rows.append({
                        "Model": m_name,
                        "Delivered (%)": round(float(df_m["delivered"].mean()) * 100, 1),
                        "Timeouts": int((~df_m["delivered"]).sum()),
                        "Wall bumps": int(df_m["wall_bumps"].sum()),
                        "Backtrack loops": int(df_m["backtrack_loops"].sum()),
                        "Gap vs. Dijkstra (min)": round(float(df_m["extra_min"].mean()), 2),
                        "Extra jams/trip": round(float((df_m["ai_jams"] - df_m["oracle_jams"]).mean()), 2),
                        "Mean Q": round(q_mean, 2) if np.isfinite(q_mean) else None,
                        "Max |Q|": round(q_max, 2) if np.isfinite(q_max) else None,
                    })
                bar.empty()
                summary_df = pd.DataFrame(summary_rows).sort_values(
                    ["Delivered (%)", "Gap vs. Dijkstra (min)"], ascending=[False, True]
                ).reset_index(drop=True)
                st.session_state["audit_key"] = audit_key
                st.session_state["audit_per_model"] = per_model
                st.session_state["audit_summary"] = summary_df

            per_model = st.session_state["audit_per_model"]
            summary_df = st.session_state["audit_summary"]
            top = summary_df.iloc[0]

            # Highlight top model KPIs
            st.markdown(
                '<div class="kpi-grid">'
                + html_kpi("🏆", "Top performer", str(top["Model"]), f"Out of {len(summary_df)} models on {n_trips} trips", "good")
                + html_kpi("✅", "Delivered", f"{top['Delivered (%)']:.1f}%", f"{int(top['Timeouts'])} timeout(s)", "good" if top["Timeouts"] == 0 else "bad")
                + html_kpi("⏱️", "Gap vs. Dijkstra", f"{top['Gap vs. Dijkstra (min)']:+.2f} min", f"{top['Extra jams/trip']:+.2f} extra jams/trip", "good" if top["Gap vs. Dijkstra (min)"] < 1.5 else "bad")
                + html_kpi("🛡️", "Reliability", f"{int(top['Wall bumps'])} walls · {int(top['Backtrack loops'])} loops", "Zero = clean navigation", "good" if top["Wall bumps"] == 0 and top["Backtrack loops"] <= max(2, n_trips // 25) else "bad")
                + "</div>",
                unsafe_allow_html=True,
            )

            # Side-by-side comparison charts
            if len(summary_df) > 1:
                ch1, ch2 = st.columns(2, gap="medium")
                model_order = summary_df["Model"].tolist()
                with ch1:
                    st.markdown("**Delivery success (%) — higher is better**")
                    base_d = alt.Chart(summary_df).encode(
                        y=alt.Y("Model:N", sort=model_order, title=None, axis=alt.Axis(labelLimit=180)),
                        x=alt.X("Delivered (%):Q", title=None, scale=alt.Scale(domain=[0, 118]),
                                axis=alt.Axis(values=list(range(0, 101, 20)))),
                        tooltip=["Model", "Delivered (%)", "Timeouts", "Wall bumps", "Backtrack loops"],
                    )
                    bars_d = base_d.mark_bar(cornerRadiusEnd=4, size=20).encode(
                        color=alt.condition(
                            alt.datum.Model == top["Model"],
                            alt.value("#EA580C"), alt.value("#CBD5E1"),
                        )
                    )
                    txt_d = base_d.mark_text(align="left", dx=5, fontSize=11, color="#374151").encode(
                        text=alt.Text("Delivered (%):Q", format=".1f")
                    )
                    st.altair_chart((bars_d + txt_d).properties(height=max(130, 34 * len(summary_df))), width="stretch")

                with ch2:
                    st.markdown("**Extra time vs. Dijkstra Oracle (min) — lower is better**")
                    max_gap = max(float(summary_df["Gap vs. Dijkstra (min)"].max()) * 1.25, 2.0)
                    min_gap = min(0.0, float(summary_df["Gap vs. Dijkstra (min)"].min()) - 0.5)
                    base_g = alt.Chart(summary_df).encode(
                        y=alt.Y("Model:N", sort=model_order, title=None, axis=alt.Axis(labelLimit=180)),
                        x=alt.X("Gap vs. Dijkstra (min):Q", title=None, scale=alt.Scale(domain=[min_gap, max_gap])),
                        tooltip=["Model", "Gap vs. Dijkstra (min)", "Extra jams/trip"],
                    )
                    bars_g = base_g.mark_bar(cornerRadiusEnd=4, size=20).encode(
                        color=alt.condition(
                            alt.datum.Model == top["Model"],
                            alt.value("#15803D"), alt.value("#94A3B8"),
                        )
                    )
                    txt_g = base_g.mark_text(align="left", dx=5, fontSize=11, color="#374151").encode(
                        text=alt.Text("Gap vs. Dijkstra (min):Q", format="+.2f")
                    )
                    st.altair_chart((bars_g + txt_g).properties(height=max(130, 34 * len(summary_df))), width="stretch")

            st.markdown("**Head-to-head stress scoreboard**")
            display_cols = [c for c in summary_df.columns if summary_df[c].notna().any()]
            st.dataframe(summary_df[display_cols], hide_index=True, width="stretch")

            # ---- Worst-trip forensic inspector ----
            st.divider()
            section_title(
                "Inspect worst trips vs. Dijkstra Oracle",
                "Pick any audited model and replay its highest-regret trip step by step.",
            )
            ic1, ic2 = st.columns([1.2, 2.2], gap="medium")
            inspect_model = ic1.selectbox("Model to inspect", summary_df["Model"].tolist(), key="audit_inspect_model")
            df_ins, _, _ = per_model[inspect_model]
            worst = df_ins.sort_values(["delivered", "regret_pts"], ascending=[True, False]).head(12)
            inspect_seed = int(ic2.selectbox(
                "Worst trip (highest regret vs. Dijkstra)",
                worst["seed"].tolist(),
                format_func=lambda s: (
                    f"Seed {s} · regret {df_ins.loc[df_ins['seed'] == s, 'regret_pts'].iloc[0]:+.1f} pts · "
                    f"extra {df_ins.loc[df_ins['seed'] == s, 'extra_min'].iloc[0]:+.1f} min · "
                    f"{'Delivered' if df_ins.loc[df_ins['seed'] == s, 'delivered'].iloc[0] else 'Timed out'}"
                ),
                key="audit_inspect_seed",
            ))

            if mode == "Single-order":
                env_one, force_ext = make_single_env(condition)
                env_one.reset(seed=inspect_seed)
                if force_ext:
                    env_one.traffic, env_one.weather = 3, 3
                scen = {"env": env_one, "start": env_one.pos, "dest": env_one.dest}
                ai_trace = replay(get_single_policy(inspect_model), res["te_s"], scen, include_brain=True)
                orc_trace = replay(fastest_time_policy, res["te_s"], scen, include_brain=True)

                st.iframe(
                    race_animation_html(
                        inspect_model, f"{ai_trace['minutes']:.1f} min · {ai_trace['hotspot_hits']} jams", ai_trace,
                        "Dijkstra (Oracle)", f"{orc_trace['minutes']:.1f} min · {orc_trace['hotspot_hits']} jams", orc_trace,
                    ),
                    height=540,
                )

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
                with st.expander("Step-by-step Q-value forensic table"):
                    st.dataframe(pd.DataFrame(step_rows), hide_index=True, width="stretch")
            else:
                env_m, force_ext = make_multi_env(condition)
                env_m.reset(seed=inspect_seed)
                if force_ext:
                    env_m.traffic, env_m.weather = 3, 3
                start_m, n0 = env_m.pos, len(env_m.dests)
                trail, moves, events, delivered_at = [env_m.pos], [], [], {}
                new_step, total_r, hot_m, done, info_m = None, 0.0, 0, False, {}
                pol_m = get_multi_policy(inspect_model)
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
                st.iframe(multi_animation_html(inspect_model, {"label": "Audited trip", "episode": 4000}, run_obj), height=500)

            with st.expander(f"See worst 12 trips table for {inspect_model}"):
                st.dataframe(worst, hide_index=True, width="stretch")


# ==============================================================================
# TAB 2 · MILESTONE SANITY (MULTI-MODEL 0 -> FINAL PROGRESSION)
# ==============================================================================
with tab_milestones:
  if tab_milestones.open:
    section_title(
        "Compare learning progression from episode 0 to final",
        "Verify that delivery success climbs and backtrack loops disappear without Q-value explosion.",
    )
    cat = res["catalog"]
    ms_avail = [m for m in SINGLE_RL_MODELS if m in cat.get("models", {})]
    c_m1, c_m2 = st.columns([1.8, 1.2], gap="medium")
    with c_m1:
        ms_models = ordered_multiselect(
            "Saved models to compare",
            ms_avail,
            [m for m in ("Dueling DQN", "Q-Learning") if m in ms_avail] or ms_avail[:1],
            key="audit_ms_models",
        )
    ms_cond = c_m2.selectbox("Map", ["Unseen map (seed 202)", "Seen map (seed 0)"], key="audit_ms_cond")

    if not ms_models:
        st.info("Select at least one saved model above.")
    elif st.button("▶ Run milestone progression check", type="primary", key="audit_ms_btn"):
        oracle = _oracle_single_cache(ms_cond, 50)
        ms_rows = []
        total_jobs = sum(
            len([
                s for s in cat["models"][m]["stages"]
                if s["kind"] in ("milestone", "final") and (BASE_DIR / "compare" / "checkpoints" / s["file"]).is_file()
            ])
            for m in ms_models
        )
        done_jobs = 0
        bar = st.progress(0.0, text="Evaluating saved training checkpoints...")
        for m_name in ms_models:
            stages = sorted(
                [
                    s for s in cat["models"][m_name]["stages"]
                    if s["kind"] in ("milestone", "final") and (BASE_DIR / "compare" / "checkpoints" / s["file"]).is_file()
                ],
                key=lambda s: s["episode"],
            )
            for stage in stages:
                pol = load_policy(m_name, stage)
                df_s, q_mean, q_max = audit_single(pol, ms_cond, 50, oracle_cache=oracle)
                ms_rows.append({
                    "Model": m_name,
                    "Episode": int(stage["episode"]),
                    "Stage": stage["label"],
                    "Delivered (%)": round(df_s["delivered"].mean() * 100, 1),
                    "Wall bumps": int(df_s["wall_bumps"].sum()),
                    "Loops": int(df_s["backtrack_loops"].sum()),
                    "Gap vs. Dijkstra (min)": round(df_s["extra_min"].mean(), 2),
                    "Mean Q": round(q_mean, 2) if np.isfinite(q_mean) else None,
                    "Max |Q|": round(q_max, 2) if np.isfinite(q_max) else None,
                })
                done_jobs += 1
                bar.progress(done_jobs / max(total_jobs, 1), text=f"Evaluated {m_name} · episode {stage['episode']:,}")
        bar.empty()
        ms_df = pd.DataFrame(ms_rows)

        ch1, ch2 = st.columns(2, gap="medium")
        ch1.altair_chart(
            alt.Chart(ms_df).mark_line(point=True, strokeWidth=2.4).encode(
                x=alt.X("Episode:Q", title="Training episodes"),
                y=alt.Y("Delivered (%):Q", scale=alt.Scale(domain=[0, 105])),
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Model", "Stage", "Episode", "Delivered (%)", "Wall bumps", "Loops"],
            ).properties(height=260, title="Delivery success climbing"),
            width="stretch",
        )
        ch2.altair_chart(
            alt.Chart(ms_df).mark_line(point=True, strokeWidth=2.4).encode(
                x=alt.X("Episode:Q", title="Training episodes"),
                y=alt.Y("Loops:Q", title="Backtrack loops (50 trips)"),
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Model", "Stage", "Episode", "Loops", "Wall bumps"],
            ).properties(height=260, title="Backtrack loops disappearing"),
            width="stretch",
        )
        with st.expander("See milestone table"):
            st.dataframe(ms_df, hide_index=True, width="stretch")


# ==============================================================================
# TAB 3 · LIVE SCRATCH TRAINING (PROVE LEARNING FROM RANDOM WEIGHTS)
# ==============================================================================
with tab_live_train:
  if tab_live_train.open:
    section_title(
        "Train a brand-new agent live from random weights",
        "Verify the RL update loop learns in real time — no pre-saved weights loaded.",
    )
    lc1, lc2, lc3 = st.columns([1.4, 1.1, 0.9], gap="medium")
    algo = lc1.selectbox("Algorithm", ["Q-Learning (fast, ~2s)", "D3QN Neural Net (~10s)"], index=0, key="audit_live_algo")
    n_eps = int(lc2.slider("Live training episodes", 100, 600, 300, 50, key="audit_live_eps"))
    lr_seed = int(lc3.number_input("Random seed", 0, 999, 42, key="audit_live_seed"))

    if st.button("⚡ Train fresh agent live", type="primary", key="audit_live_btn"):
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
