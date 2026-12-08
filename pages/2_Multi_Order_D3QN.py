"""
Food Delivery Route AI — Page 2 (Several deliveries)

Fast, minimalist layout: pure sidebar navigation, lazy underline tabs,
dropdown controls, cached dataset, and instant inline-SVG 8-model comparison.
"""
import sys
from copy import deepcopy
from html import escape
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import altair as alt
import pandas as pd
import streamlit as st

from compare.multi_route_animation import multi_animation_html
from env_multi import MultiDeliveryEnv, greedy_policy_multi, planner_policy_multi, split_orders_3way
from multi_route_map import build_map, test_order_locations
from pages.multi_pickup_demo import plan_pickup_route
from pages.multi_trip_setup import prepare_trip
from ui_cache import app_versions, file_versions, load_orders_cached, read_csv, route_result
from ui_shared import (
    answer_card,
    apply_theme,
    html_kpi,
    learn_steps,
    page_hero,
    section_title,
    sidebar_header,
    step_nav_footer,
    step_progress_bar,
    trip_chip_html,
)

RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
TRAFFIC = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
TRAFFIC_ICONS = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
WEATHER_ICONS = {0: "☀️", 1: "🌬️", 2: "🌫️", 3: "⛈️"}

METHODS = {
    "D3QN ensemble": ("D3QN Ensemble", "#dc2626", "Five tuned D3QN models vote together on every turn."),
    "D3QN": ("D3QN", "#ea580c", "Combines Dueling DQN and Double DQN for multi-stop deliveries."),
    "Dueling DQN": ("Dueling DQN", "#0891b2", "Weighs overall trip difficulty and each turn separately."),
    "Double DQN": ("Double DQN", "#7c3aed", "Double-checks its own turn estimates before moving."),
    "DQN": ("DQN", "#2563eb", "Standard neural network trained for multi-stop deliveries."),
    "Greedy (nearest first)": ("Greedy (Nearest-first)", "#64748b", "Simple rule: drive straight to the closest customer, ignoring traffic."),
    "Planner (oracle)": ("Dijkstra (Oracle)", "#334155", "Cheapest drop-off order and path under the simulator's cost rules — sees the entire traffic map in advance."),
    "Random": ("Random", "#a855f7", "Moves randomly every step — used as a sanity-check floor."),
}
PART_A_MODELS = ("DQN", "Double DQN", "D3QN", "Dueling DQN")  # fixed display order
REFERENCE_METHODS = ("Greedy (nearest first)", "Planner (oracle)", "Random")
CHECKPOINT_NAMES = {"DQN": "dqn", "Double DQN": "double_dqn", "D3QN": "d3qn", "Dueling DQN": "dueling_dqn"}
SCENARIO_LABELS = {
    "Normal trip": "Normal trip",
    "New order mid-trip": "A new order arrives mid-trip",
    "Unfamiliar traffic map": "Unfamiliar traffic map",
}
PCT_FORMAT = {
    "Trips completed (%)": "{:.1f}%",
    "Orders on time (%)": "{:.1f}%",
    "Avg completed trip (min)": "{:.1f}",
    "Avg delivery steps": "{:.1f}",
}
SITUATION_NAMES = {
    "normal test": "Normal trip",
    "new order mid-trip": "New order mid-trip",
    "unseen hotspot map": "Unfamiliar traffic map",
}
BENCHMARK_VIEWS = (
    "5-agent ensemble (500 test trips)",
    "Top 2 tuned (500 test trips)",
    "All 4 RL agents (validation)",
)


def label(name):
    return METHODS.get(name, (name,))[0]


st.set_page_config(page_title="Delivery Route RL · Several deliveries", page_icon="📦", layout="wide")
apply_theme()

with st.sidebar:
    sidebar_header("pages/2_Multi_Order_D3QN.py")


@st.cache_resource(show_spinner="Preparing multi-delivery environments...", max_entries=2)
def load_multi_context(inventory):
    orders = load_orders_cached(DATA_PATH)
    tr_o, _, te_o = split_orders_3way(orders)
    max_km = float(tr_o["distance_km"].quantile(0.95))
    envs = {
        "Normal trip": MultiDeliveryEnv(te_o, max_km=max_km),
        "A new order arrives mid-trip": MultiDeliveryEnv(te_o, max_km=max_km, dynamic=True),
        "Unfamiliar traffic map": MultiDeliveryEnv(te_o, max_km=max_km, map_seed=123),
    }

    policy_specs = {
        "Greedy (nearest first)": ("builtin", "greedy"),
        "Planner (oracle)": ("builtin", "planner"),
        "Random": ("builtin", "random"),
    }
    selected_checkpoints = {}
    validation_leader = None
    runs_path = RESULT_DIR / "ladder_default_runs.csv"
    if runs_path.exists():
        runs_df = read_csv(runs_path)
        counts = runs_df.groupby("variant")["seed"].nunique()
        if all(counts.get(name, 0) >= 3 for name in PART_A_MODELS):
            means = runs_df.groupby("variant")[
                ["success_rate", "on_time_order_rate", "avg_trip_time_min", "avg_reward"]
            ].mean()
            validation_leader = means.sort_values(
                ["success_rate", "on_time_order_rate", "avg_trip_time_min", "avg_reward"],
                ascending=[False, False, True, False],
            ).index[0]
        for name in PART_A_MODELS:
            options = runs_df[runs_df["variant"] == name].copy()
            options["path"] = options["seed"].map(
                lambda s: RESULT_DIR / f"ladder_default_{CHECKPOINT_NAMES[name]}_seed{int(s)}.pt"
            )
            options = options[options["path"].map(Path.exists)]
            if options.empty:
                continue
            best = options.sort_values(
                ["success_rate", "on_time_order_rate", "avg_trip_time_min", "avg_reward"],
                ascending=[False, False, True, False],
            ).iloc[0]
            policy_specs[name] = ("single_pt", str(best["path"]))
            selected_checkpoints[name] = best

    ens_paths = sorted(RESULT_DIR.glob("d3qn_multi_seed*.pt"))
    if len(ens_paths) >= 2:
        policy_specs["D3QN ensemble"] = ("ensemble", tuple(str(p) for p in ens_paths))

    return envs, policy_specs, selected_checkpoints, validation_leader


@st.cache_resource(show_spinner=False, max_entries=16)
def _load_multi_policy(name, kind, target, inventory):
    if kind == "builtin":
        if target == "greedy":
            return greedy_policy_multi
        if target == "planner":
            return planner_policy_multi
        return lambda env: int(env.rng.integers(4))
    import d3qn_multi as dm
    if kind == "single_pt":
        return dm.make_policy(dm.load_model(Path(target))[0])
    from ensemble_multi import make_ensemble_policy
    nets = [dm.load_model(Path(p))[0] for p in target]
    pol = make_ensemble_policy(nets)
    pol.ensemble_nets = nets
    return pol


def get_multi_policy(name):
    kind, target = policy_specs[name]
    return _load_multi_policy(name, kind, target, RESOURCE_VERSIONS)


@st.cache_data(show_spinner=False)
def map_order_locations(data_version):
    return test_order_locations(DATA_PATH)


@st.cache_data(show_spinner=False, max_entries=32, ttl=3600)
def cached_multi_map_html(versions, cache_key, _runs, primary, setup, _locations):
    return build_map(_runs, primary, setup, _locations)[0]


@st.cache_data(show_spinner=False, max_entries=32)
def checkpoint_episodes(path, versions):
    import d3qn_multi as dm
    return int(dm.load_model(Path(path))[1]["episodes"])


def _inspect_ensemble_vote(nets, env, chosen_action: int) -> dict:
    """Compute each individual seed's preferred direction and the z-scored Q average."""
    import numpy as np
    import torch

    x = torch.tensor(env.obs_v3()).unsqueeze(0)
    votes, zs = [], []
    with torch.no_grad():
        for net in nets:
            net.eval()
            q = net(x).squeeze(0).numpy().astype(np.float64)
            z = (q - q.mean()) / (q.std() + 1e-8)
            votes.append(int(np.argmax(z)))
            zs.append(z)
    mean_z = np.mean(zs, axis=0)
    return {
        "votes": votes,
        "mean_z": [round(float(v), 2) for v in mean_z],
        "chosen": int(chosen_action),
    }


def rollout(env, policy, seed, setup):
    prepare_trip(env, seed, setup)
    pickup = None
    if setup.get("pickup"):
        restaurants = setup["pickup"].get("restaurants") or [env.pos]
        pickup = plan_pickup_route(env, restaurants)
        env.elapsed_min = pickup["minutes"]
    start, n0 = env.pos, len(env.dests)
    trail, moves, events, delivered_at, new_order_step, new_order_time = [env.pos], [], [], {}, None, None
    total = pickup["reward"] if pickup else 0.0
    hot = pickup["hotspots"] if pickup else 0
    done, info = False, {}
    ens_nets = getattr(policy, "ensemble_nets", None)
    while not done:
        before_flags, before_n = list(env.delivered_flags), len(env.dests)
        before_pos = tuple(env.pos)
        action = int(policy(env))
        ens_vote = _inspect_ensemble_vote(ens_nets, env, action) if ens_nets is not None else None
        _, rew, term, trunc, info = env.step(action)
        total += rew
        hot += int(env.hotspots[env.pos])
        trail.append(env.pos)
        if len(env.dests) > before_n and new_order_step is None:
            new_order_step = env.steps
            new_order_time = float(env.elapsed_min)
        for i, (b, a) in enumerate(zip(before_flags, env.delivered_flags)):
            if a and not b:
                events.append((env.steps, i))
                delivered_at[i] = float(env.elapsed_min)
        feedback = (
            f"Delivered {info['newly_delivered']} order(s)" if info["newly_delivered"] else
            "New order arrived" if len(env.dests) > before_n else
            "Trip stopped at move limit" if trunc else
            "Map edge" if env.pos == before_pos else
            "Traffic jam" if env.hotspots[env.pos] else "Moved to next block"
        )
        move_entry = {
            "action": ("Up", "Down", "Left", "Right")[action],
            "reward": round(float(rew), 2),
            "total": round(float(total), 2),
            "minutes": round(float(env.elapsed_min), 1),
            "feedback": feedback,
            "delivered_count": int(info["n_delivered"]),
            "order_count": int(info["k"]),
        }
        if ens_vote is not None:
            move_entry["ensemble"] = ens_vote
        moves.append(move_entry)
        done = term or trunc
    return dict(
        trail=trail, moves=moves, start=start, dests=list(env.dests),
        deadlines=list(env.deadlines), events=events,
        new_order_step=new_order_step, new_order_time=new_order_time,
        n_initial=n0, delivered_at=delivered_at, reward=total, hot=hot,
        info=info, hotspots=env.hotspots.copy(), traffic=env.traffic,
        weather=env.weather, pickup=pickup,
    )


def multi_grid_svg(result: dict, color: str = "#2563eb", n: int = 10, cell: int = 22) -> str:
    """Instant lightweight inline SVG for a 10x10 multi-order grid (100x faster than pyplot)."""
    size = n * cell
    parts = [f'<svg viewBox="0 0 {size} {size}" style="width:100%;height:auto;display:block;border-radius:8px;border:1px solid #e2e8f0">']
    hotspots = result["hotspots"]
    for r in range(n):
        for c in range(n):
            fill = "#fecaca" if hotspots[r, c] else "#f8fafc"
            parts.append(
                f'<rect x="{c * cell}" y="{r * cell}" width="{cell}" height="{cell}" '
                f'fill="{fill}" stroke="#e2e8f0" stroke-width="0.8"/>'
            )

    if result.get("pickup") and result["pickup"].get("steps"):
        pts = " ".join(f"{c * cell + cell / 2:.1f},{r * cell + cell / 2:.1f}" for r, c in result["pickup"]["path"])
        parts.append(f'<polyline points="{pts}" fill="none" stroke="#15803d" stroke-width="2.5" stroke-dasharray="4 3" stroke-linecap="round"/>')

    pts = " ".join(f"{c * cell + cell / 2:.1f},{r * cell + cell / 2:.1f}" for r, c in result["trail"])
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>')

    if result.get("pickup"):
        for idx, (r, c) in enumerate(result["pickup"]["restaurants"]):
            cx, cy = c * cell + cell / 2, r * cell + cell / 2
            parts.append(f'<rect x="{cx - 7:.1f}" y="{cy - 7:.1f}" width="14" height="14" rx="3" fill="#15803d" stroke="#fff" stroke-width="1.2"/>')
            parts.append(f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff" font-family="system-ui">{chr(65 + idx)}</text>')
    else:
        sr, sc = result["start"]
        cx, cy = sc * cell + cell / 2, sr * cell + cell / 2
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="#16a34a" stroke="#fff" stroke-width="1.4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy + 3:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#fff" font-family="system-ui">S</text>')

    for idx, (r, c) in enumerate(result["dests"]):
        cx, cy = c * cell + cell / 2, r * cell + cell / 2
        is_new = idx >= result["n_initial"]
        c_fill = "#ea580c" if is_new else "#1d4ed8"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{c_fill}" stroke="#fff" stroke-width="1.4"/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff" font-family="system-ui">{idx + 1}</text>')

    parts.append("</svg>")
    return "".join(parts)


RESOURCE_VERSIONS = app_versions(BASE_DIR, ("d3qn/result_multi",))
try:
    envs, policy_specs, selected_checkpoints, validation_leader = load_multi_context(RESOURCE_VERSIONS)
    load_error = None
except Exception as exc:
    envs, policy_specs, selected_checkpoints, validation_leader, load_error = {}, {}, {}, None, exc

page_hero(
    "Several deliveries · Interactive demo",
    "Multi-Stop Delivery Route Optimization",
    "Watch one RL agent handle 1 to 3 customers at once — choosing both the drop-off order and the path around traffic jams.",
)

if load_error is not None:
    st.error(f"Could not load the multi-order models: {load_error}")
    st.info(
        "Check `data/dataset_clean.csv` and `d3qn/result_multi/`. "
        "Run `python d3qn/ladder_multi.py --seeds 3` and `python d3qn/d3qn_multi.py --stage C`."
    )
    st.stop()

test_orders = envs["Normal trip"].orders
order_labels = [
    f"Order #{i + 1} · {row.distance_km:.1f} km · {TRAFFIC[int(row.traffic)]} traffic · {row.time_taken:.0f} min"
    for i, row in enumerate(test_orders.itertuples(index=False))
]

ai_choices = [name for name in PART_A_MODELS + ("D3QN ensemble",) if name in policy_specs]
if not ai_choices:
    ai_choices = list(REFERENCE_METHODS)
# The ensemble stays the default agent even though it is listed last.
default_ai = "D3QN ensemble" if "D3QN ensemble" in ai_choices else ai_choices[0]

P2_STEPS = ("Try a Route", "Compare Agents", "Ensemble & Learning")
# One fixed display order for the agent picker and the grid cards (this page has no Q-Learning;
# the D3QN ensemble sits after the single RL agents, before the reference methods).
COMPARE_POOL = [
    n for n in ("DQN", "Double DQN", "D3QN", "Dueling DQN", "D3QN ensemble",
                "Planner (oracle)", "Greedy (nearest first)", "Random")
    if n in policy_specs
]


def in_display_order(names) -> list:
    """Return the chosen agents sorted into COMPARE_POOL order (unknown names dropped)."""
    chosen = set(names)
    return [n for n in COMPARE_POOL if n in chosen]

st.session_state.setdefault("p2_step", 0)
st.session_state.setdefault("p2_scen_short", "Normal trip")
st.session_state.setdefault("p2_active_scen", "Normal trip")
st.session_state.setdefault("p2_n_customers", 2)
st.session_state.setdefault("p2_primary_val", default_ai)
st.session_state.setdefault("p2_view_val", "🗺️ Street map")
st.session_state.setdefault("p2_active_seed", 7)
st.session_state.setdefault("p2_active_setup", {"mode": "dataset", "order_indices": [7, 8], "pickup": {"restaurants": []}})
st.session_state.setdefault("p2_trip_ui", {
    "source": "From dataset", "ds_restaurants": 1, "order_indices": [7, 8], "late_index": None,
    "traffic": 1, "weather": 0, "jam_pct": 15, "custom_restaurants": 1,
})
st.session_state.setdefault("p2_show_greedy", True)
st.session_state.setdefault("p2_ov_all_val", False)
st.session_state.setdefault("p2_ov_orc_val", False)
st.session_state.setdefault("p2_bench_val", BENCHMARK_VIEWS[0])
st.session_state.setdefault("p2_visual_models", list(COMPARE_POOL))
st.session_state.setdefault("p2_watch_model_val", default_ai)


def cached_rollout(name, seed, setup, scenario):
    def compute():
        base = envs[scenario]
        if setup["mode"] == "custom":
            local_env = MultiDeliveryEnv(
                base.orders, max_km=base.max_km, dynamic=base.dynamic,
                map_seed=123 if scenario == "Unfamiliar traffic map" else 0,
                hotspot_frac=setup["hotspot_frac"],
            )
        else:
            local_env = deepcopy(base)
        return rollout(local_env, get_multi_policy(name), seed, setup)

    return route_result(
        "multi-trip", RESOURCE_VERSIONS,
        dict(model=name, seed=seed, setup=setup, scenario=scenario),
        compute,
    )


# ==============================================================================
# POP-UP DIALOGS (CLUTTER-FREE MAIN SCREEN)
# ==============================================================================
@st.dialog("Customize multi-stop trip", width="medium", icon="⚙️")
def p2_trip_dialog():
    scen_opts = list(SCENARIO_LABELS)
    cur_s = st.session_state["p2_scen_short"]
    c1, c2 = st.columns(2)
    scen_short = c1.selectbox("Trip situation", scen_opts, index=scen_opts.index(cur_s) if cur_s in scen_opts else 0)
    scen_name = SCENARIO_LABELS[scen_short]
    is_dyn = scen_name == "A new order arrives mid-trip"
    cust_opts = [1, 2] if is_dyn else [1, 2, 3]
    cur_c = min(int(st.session_state["p2_n_customers"]), max(cust_opts))

    c3, c4 = st.columns(2)
    cur_m = st.session_state["p2_primary_val"]
    primary = c3.selectbox(
        "RL agent", ai_choices,
        index=ai_choices.index(cur_m) if cur_m in ai_choices else 0,
        format_func=label,
    )
    view_opts = ["🗺️ Street map", "🎮 Live moving grid"]
    cur_v = st.session_state["p2_view_val"]
    p2_view = c4.selectbox("Display view", view_opts, index=view_opts.index(cur_v) if cur_v in view_opts else 0)

    # Source-specific widgets reopen with whatever was last applied (not hard-coded defaults),
    # so changing only the view or agent doesn't wipe the chosen orders or custom trip.
    ui = st.session_state["p2_trip_ui"]
    st.divider()
    source_opts = ["From dataset", "Make my own", "Ready-made test trip"]
    source = st.radio(
        "Order source",
        source_opts,
        index=source_opts.index(ui["source"]) if ui["source"] in source_opts else 0,
        horizontal=True,
        label_visibility="collapsed",
    )
    ui_new = {"source": source}

    # The Customers box sits beside "Trip situation" (column c2) but depends on the source:
    # a ready-made test trip takes its customer count from the dataset, so the box is hidden there.
    if source == "Ready-made test trip":
        n_cust = cur_c  # unused for this source; keeps the last choice for the other sources
        c2.selectbox("Customers", ["Set by the test trip"], disabled=True,
                     help="Ready-made test trips use the order's own number of customers (1–3).")
    else:
        n_cust = int(c2.selectbox("Customers", cust_opts, index=cust_opts.index(cur_c)))

    def _pick(opts, value, fallback=0):
        return opts.index(value) if value in opts else min(fallback, len(opts) - 1)

    if source == "Ready-made test trip":
        seed = int(st.number_input("Test trip number (0–499)", 0, 499, int(st.session_state["p2_active_seed"]), step=1))
        setup = {"mode": "example"}
    elif source == "From dataset":
        r_col, s_col = st.columns(2)
        if not is_dyn:
            rest_opts = list(range(1, n_cust + 1))
            n_rest = int(r_col.selectbox(
                "Pickup restaurants", rest_opts, index=_pick(rest_opts, ui["ds_restaurants"]),
                help="Pick 2 or 3 to include a restaurant-to-restaurant pickup route before deliveries.",
            ))
            ui_new["ds_restaurants"] = n_rest
        else:
            n_rest = 1
        seed = int(s_col.number_input("Map layout # (0–499)", 0, 499, int(st.session_state["p2_active_seed"]), step=1))
        available = list(range(len(test_orders)))
        saved_orders = ui["order_indices"]
        selected = []
        for i in range(n_cust):
            choice = st.selectbox(
                f"Customer {i + 1}", available,
                index=_pick(available, saved_orders[i] if i < len(saved_orders) else None, 7 + i),
                format_func=lambda idx: order_labels[idx],
                key=f"p2_dlg_ord_{n_cust}_{i}",
            )
            selected.append(choice)
            available.remove(choice)
        setup = {"mode": "dataset", "order_indices": selected}
        ui_new["order_indices"] = selected
        if not is_dyn:
            ds_rests = [(4, 3), (4, 6), (6, 6)]
            setup["pickup"] = {"restaurants": ds_rests[:n_rest] if n_rest > 1 else []}
        else:
            setup["late_index"] = st.selectbox(
                "Mid-trip arriving order", available,
                index=_pick(available, ui["late_index"], 9),
                format_func=lambda idx: order_labels[idx],
            )
            ui_new["late_index"] = setup["late_index"]
    else:
        traffic_opts, weather_opts = list(TRAFFIC), list(WEATHER)
        mc1, mc2 = st.columns(2)
        t_v = mc1.selectbox("Traffic", traffic_opts, index=_pick(traffic_opts, ui["traffic"], 1), format_func=lambda x: TRAFFIC[x])
        w_v = mc2.selectbox("Weather", weather_opts, index=_pick(weather_opts, ui["weather"]), format_func=lambda x: WEATHER[x])
        mc3, mc4 = st.columns(2)
        jam_pct = mc3.slider("Jam blocks", 0, 50, int(ui["jam_pct"]), 5, format="%d%%")
        if not is_dyn:
            rest_opts = list(range(1, n_cust + 1))
            n_rest = int(mc4.selectbox("Restaurants", rest_opts, index=_pick(rest_opts, ui["custom_restaurants"])))
            ui_new["custom_restaurants"] = n_rest
        else:
            n_rest = 1
        ui_new.update(traffic=t_v, weather=w_v, jam_pct=int(jam_pct))
        defaults = [(2, 6), (7, 3), (8, 8)]
        restaurants = [(4, 4), (4, 6), (6, 6)][:n_rest] if not is_dyn else []
        start = restaurants[-1] if restaurants else (4, 4)
        destinations, deadlines = defaults[:n_cust], [40] * n_cust
        setup = {
            "mode": "custom", "start": start, "destinations": destinations,
            "deadlines": deadlines, "traffic": int(t_v), "weather": int(w_v),
            "hotspot_frac": jam_pct / 100.0,
        }
        if not is_dyn:
            setup["pickup"] = {"restaurants": restaurants}
        seed = 7
        if is_dyn:
            setup["arrival_step"] = 5
            setup["late_distance_km"] = 6.0
            setup["late_target_min"] = 40

    ov1, ov2 = st.columns(2)
    ov_all = ov1.checkbox("Overlay all 4 RL agents", value=bool(st.session_state["p2_ov_all_val"]))
    ov_orc = ov2.checkbox("Overlay Dijkstra (Oracle)", value=bool(st.session_state["p2_ov_orc_val"]))
    show_greedy = ov1.checkbox(
        "Show Greedy route on street map",
        value=bool(st.session_state["p2_show_greedy"]),
        help="The Greedy comparison numbers stay either way.",
    )

    if st.button("Apply changes", type="primary", width="stretch"):
        st.session_state["p2_scen_short"] = scen_short
        st.session_state["p2_active_scen"] = scen_name
        st.session_state["p2_n_customers"] = n_cust
        st.session_state["p2_primary_val"] = primary
        st.session_state["p2_view_val"] = p2_view
        st.session_state["p2_active_seed"] = int(seed)
        st.session_state["p2_active_setup"] = setup
        st.session_state["p2_ov_all_val"] = ov_all
        st.session_state["p2_ov_orc_val"] = ov_orc
        st.session_state["p2_show_greedy"] = bool(show_greedy)
        st.session_state["p2_trip_ui"] = {**ui, **ui_new}
        st.rerun()


@st.dialog("Compare options", width="small", icon="⚙️")
def p2_compare_dialog():
    cur_b = st.session_state["p2_bench_val"]
    new_b = st.selectbox(
        "Benchmark view", BENCHMARK_VIEWS,
        index=BENCHMARK_VIEWS.index(cur_b) if cur_b in BENCHMARK_VIEWS else 0,
    )
    # Keyed so the chips can be re-sorted after every add/remove (Streamlit appends new picks at the end).
    pick_key = "p2_dlg_visual_models"
    if pick_key not in st.session_state:
        st.session_state[pick_key] = in_display_order(st.session_state["p2_visual_models"])

    def _keep_order():
        st.session_state[pick_key] = in_display_order(st.session_state[pick_key])

    new_models = st.multiselect(
        "Agents shown on 10×10 grids",
        options=COMPARE_POOL,
        format_func=label,
        key=pick_key,
        on_change=_keep_order,
    )
    if st.button("Apply", type="primary", width="stretch"):
        st.session_state["p2_bench_val"] = new_b
        st.session_state["p2_visual_models"] = in_display_order(new_models) or list(COMPARE_POOL)
        st.rerun()


@st.dialog("Choose RL agent to watch", width="small", icon="⚙️")
def p2_watch_dialog(replay_models):
    cur_w = st.session_state["p2_watch_model_val"]
    new_w = st.selectbox(
        "RL agent", replay_models,
        index=replay_models.index(cur_w) if cur_w in replay_models else 0,
        format_func=label,
    )
    if st.button("Apply", type="primary", width="stretch"):
        st.session_state["p2_watch_model_val"] = new_w
        st.rerun()


step_idx = int(st.session_state["p2_step"])
step_progress_bar(step_idx, P2_STEPS)


# ==============================================================================
# STEP 1 · TRY A ROUTE (ZERO CLUTTER — ONE POP-UP BUTTON + NEXT STEP)
# ==============================================================================
if step_idx == 0:
    scen_short = st.session_state["p2_scen_short"]
    scen_name = st.session_state["p2_active_scen"]
    n_customers = int(st.session_state["p2_n_customers"])
    primary = st.session_state["p2_primary_val"]
    p2_view = st.session_state["p2_view_val"]
    seed = int(st.session_state["p2_active_seed"])
    setup = st.session_state["p2_active_setup"]
    compare_all = bool(st.session_state["p2_ov_all_val"])
    include_oracle = bool(st.session_state["p2_ov_orc_val"])

    chosen = list(dict.fromkeys(
        [primary]
        + ([name for name in PART_A_MODELS if name in policy_specs] if compare_all else [])
        + (["Greedy (nearest first)"] if primary != "Greedy (nearest first)" else [])
        + (["Planner (oracle)"] if include_oracle else [])
    ))

    run_error = None
    try:
        runs = {name: cached_rollout(name, seed, setup, scen_name) for name in chosen}
    except ValueError as exc:
        run_error, runs = exc, {}

    # Count the customers actually on the trip (a ready-made test trip picks 1-3 from the data),
    # not the dialog's dropdown. Customers who appear mid-trip are not counted here.
    if runs:
        n_customers = int(runs[primary]["n_initial"])

    bar_l, bar_r = st.columns([3.5, 1.1], gap="small")
    with bar_l:
        st.markdown(
            trip_chip_html([
                ("Trip", scen_short, f'{n_customers} customer{"s" if n_customers != 1 else ""}'),
                ("Agent", label(primary), ""),
                ("View", p2_view, ""),
            ]),
            unsafe_allow_html=True,
        )
    with bar_r:
        if st.button("⚙️ Change trip", width="stretch", key="p2_open_trip_dlg"):
            # Drop customer picks left by a cancelled (✕) dialog so it reopens with the applied trip.
            for k in [k for k in st.session_state if str(k).startswith("p2_dlg_ord_")]:
                del st.session_state[k]
            p2_trip_dialog()

    if run_error is not None:
        st.error(str(run_error))

    if runs:
        ref = runs[primary]
        greedy_ref = runs.get("Greedy (nearest first)") or cached_rollout("Greedy (nearest first)", seed, setup, scen_name)
        delivered_at = ref["delivered_at"]
        delivered = ref["info"].get("n_delivered", len(ref["events"]))
        total_orders = len(ref["dests"])
        elapsed = ref["info"].get("elapsed_min", 0.0)
        on_time = sum(t <= ref["deadlines"][i] for i, t in delivered_at.items())
        saved_min = round(greedy_ref["info"].get("elapsed_min", 0.0) - elapsed, 1)

        if delivered == total_orders:
            # Always state the on-time count, so a fast but partly late trip is not shown as a clean win.
            faster = f" — **{saved_min:.1f} min faster** than Greedy (Nearest-first)" if saved_min > 0 else ""
            st.success(
                f"**{label(primary)}** delivered all **{delivered}/{total_orders}** orders in **{elapsed:.1f} min** "
                f"({on_time}/{total_orders} on time){faster}."
            )
        else:
            st.warning(f"**{label(primary)}** delivered **{delivered}/{total_orders}** before the move limit.")

        kpi_time = html_kpi(
            "⏱️", "Total trip time", f"{elapsed:.1f} min",
            f"{delivered}/{total_orders} delivered · {on_time}/{total_orders} on time",
            "good" if delivered == total_orders and on_time == total_orders else "",
        )
        if saved_min > 0:
            kpi_vs = html_kpi("⚡", "Time saved", f"{saved_min:.1f} min", "Faster than Greedy (Nearest-first)", "good")
        elif saved_min == 0:
            kpi_vs = html_kpi("⚡", "vs. Greedy", "Same time", "Matched Nearest-first speed")
        else:
            kpi_vs = html_kpi("⚡", "vs. Greedy", f"+{abs(saved_min):.1f} min", "Slower on this trip", "bad")
        kpi_jams = html_kpi(
            "🚦", "Traffic jams hit", str(ref["hot"]),
            f"Greedy hit {greedy_ref['hot']} · {TRAFFIC[ref['traffic']]} traffic",
            "good" if ref["hot"] < greedy_ref["hot"] else "",
        )
        st.markdown(f'<div class="kpi-grid">{kpi_time}{kpi_vs}{kpi_jams}</div>', unsafe_allow_html=True)

        if ref["pickup"] and len(ref["pickup"]["restaurants"]) > 1:
            st.markdown(
                f'<div class="note warm"><span class="note-icon">🏪</span><div>'
                f'<b>Multi-restaurant pickup ({ref["pickup"]["minutes"]:.1f} min):</b> '
                f'A fixed fastest-path rule collects from each restaurant first; <b>{escape(label(primary))}</b> '
                "plans customer drop-offs from the last restaurant.</div></div>",
                unsafe_allow_html=True,
            )

        if p2_view == "🎮 Live moving grid":
            stage_meta = {"label": "5-agent ensemble" if primary == "D3QN ensemble" else "Trained agent", "episode": 4000}
            st.iframe(
                multi_animation_html(label(primary), stage_meta, ref),
                height=575 if primary == "D3QN ensemble" else 500,
            )
        else:
            col_map, col_plan = st.columns([2.2, 1], gap="medium")
            with col_map:
                try:
                    import json as _json
                    locations = map_order_locations(file_versions([DATA_PATH])) if setup["mode"] == "dataset" else pd.DataFrame()
                    show_greedy = bool(st.session_state["p2_show_greedy"])
                    map_runs = runs if show_greedy else {
                        k: v for k, v in runs.items() if k != "Greedy (nearest first)" or k == primary
                    }
                    m_key = (scen_name, seed, primary, tuple(map_runs), _json.dumps(setup, sort_keys=True))
                    map_html = cached_multi_map_html(RESOURCE_VERSIONS, m_key, map_runs, primary, setup, locations)
                    st.iframe(map_html, height=480)
                    st.markdown(
                        '<div class="real-sim">'
                        '<span><span class="tag real">Real</span>Street-map background</span>'
                        '<span><span class="tag sim">Simulated</span>10×10 grid route, traffic jams & time</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                except (ValueError, IndexError, KeyError, OSError) as exc:
                    st.warning(f"Street-map view unavailable: {exc}")

            with col_plan:
                if ref["pickup"]:
                    timeline = []
                    rcount = len(ref["pickup"]["restaurants"])
                    for idx, minute in enumerate(ref["pickup"]["arrivals"]):
                        custs = [str(i + 1) for i in range(ref["n_initial"]) if min(i, rcount - 1) == idx]
                        detail = f"Orders for customer {', '.join(custs)}"
                        timeline.append((minute, idx, "store", "🏪", f"Pick up at Rest. {chr(65 + idx)}", detail, ""))
                else:
                    timeline = [(0.0, 0, "rider", "🛵", "Rider starts", "Orders already picked up", "")]

                if ref["new_order_time"] is not None:
                    timeline.append((ref["new_order_time"], 1, "store", "🆕", "New order arrives",
                                     f"Customer {ref['n_initial'] + 1} added mid-trip", ""))

                for stp, idx in ref["events"]:
                    arrival, target = delivered_at[idx], ref["deadlines"][idx]
                    pill = '<span class="pill good">On time</span>' if arrival <= target else '<span class="pill bad">Late</span>'
                    timeline.append((arrival, 2, "home", "🏠", f"Deliver to customer {idx + 1}",
                                     f"Target ≤ {target:.0f} min · move {stp}", pill))
                timeline.sort(key=lambda item: (item[0], item[1]))

                stops = [
                    f'<div class="stop"><div class="stop-icon {kind}">{icon}</div><div class="stop-body">'
                    f'<div class="stop-row"><span class="stop-title">{title}{pill}</span>'
                    f'<span class="stop-time">{minute:.0f} min</span></div>'
                    f'<div class="stop-meta">{detail}</div></div></div>'
                    for minute, _, kind, icon, title, detail, pill in timeline
                ]
                for idx in range(total_orders):
                    if idx not in delivered_at:
                        stops.append(
                            '<div class="stop"><div class="stop-icon home">⚠️</div><div class="stop-body">'
                            f'<div class="stop-row"><span class="stop-title">Customer {idx + 1}'
                            '<span class="pill bad">Not reached</span></span><span class="stop-time">—</span></div>'
                            f'<div class="stop-meta">Target ≤ {ref["deadlines"][idx]:.0f} min</div></div></div>'
                        )

                total_steps = ref["info"].get("steps", len(ref["trail"]) - 1) + (ref["pickup"]["steps"] if ref["pickup"] else 0)
                facts_html = "".join(
                    f'<div class="fact"><span>{k}</span><span>{v}</span></div>'
                    for k, v in [
                        ("Agent", escape(label(primary))),
                        ("Traffic", f"{TRAFFIC_ICONS[ref['traffic']]} {TRAFFIC[ref['traffic']]}"),
                        ("Weather", f"{WEATHER_ICONS[ref['weather']]} {WEATHER[ref['weather']]}"),
                        ("Total moves", str(total_steps)),
                    ]
                )
                st.markdown(
                    '<div class="panel"><div class="panel-title">Stop-by-stop plan</div>'
                    '<div class="panel-sub">Click ▶ Watch ride on the map to race live</div>'
                    f'<div class="stops">{"".join(stops)}</div>'
                    f'<div class="facts">{facts_html}</div></div>',
                    unsafe_allow_html=True,
                )

        if len(runs) > 1:
            with st.expander("Route comparison table", expanded=compare_all or include_oracle):
                rows = []
                for name, result in runs.items():
                    info = result["info"]
                    order_txt = " → ".join(f"#{i + 1}" for _, i in result["events"]) or "none"
                    total_mv = info.get("steps", 0) + (result["pickup"]["steps"] if result["pickup"] else 0)
                    rows.append({
                        "Agent / Baseline": label(name),
                        "Delivered": f"{info.get('n_delivered', len(result['events']))}/{len(result['dests'])}",
                        "Trip time (min)": round(info.get("elapsed_min", 0.0), 1),
                        "Drop-off order": order_txt,
                        "Late (min)": round(info.get("late_total", 0.0), 1),
                        "Jams hit": result["hot"],
                        "Moves": total_mv,
                        "Score": round(result["reward"], 1),
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    step_nav_footer("p2_step", step_idx, P2_STEPS)


# ==============================================================================
# STEP 2 · COMPARE AGENTS (BENCHMARKS + INLINE-SVG GRIDS + POP-UP OPTIONS)
# ==============================================================================
elif step_idx == 1:
    active_scen = st.session_state["p2_active_scen"]
    active_seed = int(st.session_state["p2_active_seed"])
    active_setup = st.session_state["p2_active_setup"]

    h_l, h_r = st.columns([3.5, 1.1])
    with h_l:
        section_title("Which multi-stop RL agent performs best?", "Tested across 500 shared trips in three delivery situations.")
    with h_r:
        st.write("")
        if st.button("⚙️ Options", width="stretch", key="p2_open_cmp_dlg"):
            # Drop any draft left by a cancelled (✕) dialog so it reopens with the applied picks.
            st.session_state.pop("p2_dlg_visual_models", None)
            p2_compare_dialog()

    team_path = RESULT_DIR / "voting_teams_500_summary.csv"
    reference_path = RESULT_DIR / "ensemble_summary.csv"
    team = (
        pd.concat([
            read_csv(team_path),
            read_csv(reference_path).query("model in ['Greedy', 'Planner']"),
        ], ignore_index=True)
        if team_path.exists() and reference_path.exists() else None
    )

    normal = team[team["scenario"] == "normal test"].set_index("model") if team is not None else None
    if normal is not None and {"Dueling DQN voting team", "D3QN voting team", "Greedy", "Planner"} <= set(normal.index):
        d3qn, greedy, planner = (normal.loc[n] for n in ("D3QN voting team", "Greedy", "Planner"))
        answer_card(
            "Bottom line",
            "5-agent ensembles beat Greedy (Nearest-first) and approach full-map perfection",
            f"On normal multi-stop trips, D3QN Ensemble and Dueling DQN Ensemble tied at "
            f"{d3qn['on_time_order_rate'] * 100:.1f}% on-time (100% delivered), beating Nearest-first "
            f"({greedy['on_time_order_rate'] * 100:.1f}%) and coming close to the Dijkstra Oracle "
            f"({planner['on_time_order_rate'] * 100:.1f}%). D3QN Ensemble edged ahead on mid-trip new orders and unfamiliar maps.",
        )

    bench_view = st.session_state["p2_bench_val"]
    if bench_view == BENCHMARK_VIEWS[2]:
        comparison_path = RESULT_DIR / "ladder_default_runs.csv"
        if not comparison_path.exists():
            st.info("Four-agent comparison results have not been saved yet.")
        else:
            comparison = read_csv(comparison_path)
            comparison = comparison[comparison["variant"].isin(PART_A_MODELS)]
            metrics = (
                comparison.groupby("variant").agg(
                    Delivered=("success_rate", "mean"),
                    On_time=("on_time_order_rate", "mean"),
                    Time_min=("avg_trip_time_min", "mean"),
                    Steps=("avg_steps", "mean"),
                ).reindex(PART_A_MODELS).dropna(how="all")
            )
            table = pd.DataFrame({
                "Agent": metrics.index,
                "Trips completed (%)": metrics["Delivered"].to_numpy() * 100,
                "Orders on time (%)": metrics["On_time"].to_numpy() * 100,
                "Avg completed trip (min)": metrics["Time_min"].to_numpy(),
                "Avg delivery steps": metrics["Steps"].to_numpy(),
            })
            for col, field in zip(st.columns(2, gap="medium"), ("Trips completed (%)", "Orders on time (%)")):
                with col:
                    st.markdown(f"**{field}**")
                    base = alt.Chart(table).encode(
                        y=alt.Y("Agent:N", sort=list(PART_A_MODELS), title=None, axis=alt.Axis(labelLimit=145)),
                        x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 118]),
                                axis=alt.Axis(values=list(range(0, 101, 20)))),
                        tooltip=["Agent", alt.Tooltip(f"{field}:Q", format=".1f")],
                    )
                    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                        color=alt.condition(
                            alt.datum.Agent == (validation_leader or ""),
                            alt.value("#EA580C"), alt.value("#CBD5E1"),
                        )
                    )
                    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#374151").encode(
                        text=alt.Text(f"{field}:Q", format=".1f")
                    )
                    st.altair_chart((bars + labels).properties(height=180), width="stretch")
            with st.expander("See exact numbers"):
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    elif bench_view == BENCHMARK_VIEWS[1]:
        tuned_path = RESULT_DIR / "dueling_part_b" / "part_b_single_model_comparison.csv"
        if not tuned_path.exists():
            st.info("Tuned comparison results have not been saved yet.")
        else:
            tuned_models = ("Dueling DQN (tuned)", "D3QN (tuned)")
            situations = tuple(SITUATION_NAMES)
            tuned = read_csv(tuned_path)
            tuned = tuned[tuned["model"].isin(tuned_models) & tuned["scenario"].isin(situations)].copy()
            chart = tuned[["scenario", "model", "on_time_order_rate"]].copy()
            chart["Situation"] = chart["scenario"].map(SITUATION_NAMES)
            chart["Orders on time (%)"] = chart["on_time_order_rate"] * 100
            base = alt.Chart(chart).encode(
                y=alt.Y("model:N", title=None, sort=list(tuned_models), axis=alt.Axis(labelLimit=200)),
                x=alt.X("Orders on time (%):Q", title="Orders on time (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Situation", "model", alt.Tooltip("Orders on time (%):Q", format=".1f")],
            )
            bars = base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("model:N", title=None, sort=list(tuned_models),
                                scale=alt.Scale(range=["#CBD5E1", "#EA580C"]), legend=None),
            )
            labels = base.mark_text(align="left", dx=5, fontSize=11, color="#374151").encode(
                text=alt.Text("Orders on time (%):Q", format=".1f")
            )
            st.altair_chart(
                (bars + labels).properties(height=54).facet(
                    row=alt.Row("Situation:N", title=None, sort=[SITUATION_NAMES[s] for s in situations],
                                header=alt.Header(labelAngle=0, labelAlign="left"))
                ),
                width="stretch",
            )
            with st.expander("See exact numbers"):
                table = tuned[["scenario", "model", "success_rate", "on_time_order_rate", "avg_trip_time_min"]].copy()
                table.columns = ["Situation", "Agent", "Trips completed (%)", "Orders on time (%)", "Avg completed trip (min)"]
                table["Situation"] = table["Situation"].map(SITUATION_NAMES)
                table["Trips completed (%)"] *= 100
                table["Orders on time (%)"] *= 100
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    else:
        if team is None:
            st.info("Ensemble comparison results have not been saved yet.")
        else:
            keep = {
                "D3QN voting team": "D3QN Ensemble",
                "Dueling DQN voting team": "Dueling DQN Ensemble",
                "Greedy": "Greedy (Nearest-first)",
                "Planner": "Dijkstra (Oracle)",
            }
            chart = team[team["model"].isin(keep)].copy()
            chart["Agent"] = chart["model"].map(keep)
            chart["Situation"] = chart["scenario"].map(SITUATION_NAMES)
            chart["Orders on time (%)"] = chart["on_time_order_rate"] * 100
            order = list(keep.values())
            base = alt.Chart(chart).encode(
                y=alt.Y("Agent:N", title=None, sort=order, axis=alt.Axis(labelLimit=240)),
                x=alt.X("Orders on time (%):Q", title="Orders on time (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Situation", "Agent", alt.Tooltip("Orders on time (%):Q", format=".1f")],
            )
            bars = base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("Agent:N", sort=order, legend=None,
                                scale=alt.Scale(range=["#EA580C", "#2563EB", "#CBD5E1", "#64748B"])),
            )
            labels = base.mark_text(align="left", dx=5, fontSize=11, color="#374151").encode(
                text=alt.Text("Orders on time (%):Q", format=".1f")
            )
            st.altair_chart(
                (bars + labels).properties(height=92).facet(
                    row=alt.Row("Situation:N", title=None, sort=list(SITUATION_NAMES.values()),
                                header=alt.Header(labelAngle=0, labelAlign="left"))
                ),
                width="stretch",
            )
            with st.expander("See exact numbers"):
                table = chart[["Situation", "Agent", "success_rate", "Orders on time (%)", "avg_trip_time_min"]].copy()
                table.columns = ["Situation", "Agent / Baseline", "Trips completed (%)", "Orders on time (%)", "Avg completed trip (min)"]
                table["Trips completed (%)"] *= 100
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    st.divider()
    section_title(
        "Visual grid comparison on your Step 1 trip",
        "RL agents beside Dijkstra (Oracle, the lowest-cost drop-off order and path), Greedy (Nearest-first), and Random.",
    )
    picked_multi = in_display_order(st.session_state["p2_visual_models"])
    if picked_multi:
        vis_runs = {}
        for name in picked_multi:
            try:
                vis_runs[name] = cached_rollout(name, active_seed, active_setup, active_scen)
            except ValueError as exc:
                st.warning(f"{label(name)}: {exc}")
        if vis_runs:
            cols_per_row = min(4, len(vis_runs))
            cols = st.columns(cols_per_row, gap="small")
            for idx, (name, result) in enumerate(vis_runs.items()):
                is_win = name == "D3QN ensemble"
                is_ref = name in REFERENCE_METHODS
                border_col = "#16a34a" if is_win else ("#94a3b8" if is_ref else "#e2e8f0")
                tag = " · 🏆" if is_win else (" · ref" if is_ref else "")
                info = result["info"]
                n_del = info.get("n_delivered", len(result["events"]))
                n_tot = len(result["dests"])
                status = f"✅ {n_del}/{n_tot} delivered" if n_del == n_tot else f"⚠️ {n_del}/{n_tot} delivered"
                line_color = METHODS.get(name, ("", "#2563eb"))[1]
                with cols[idx % cols_per_row]:
                    st.markdown(
                        f'<div style="border:2px solid {border_col};border-radius:10px;padding:10px;margin-bottom:10px;background:#fff">'
                        f'<div style="font-weight:700;font-size:13.5px;margin-bottom:4px">{escape(label(name))}{tag}</div>'
                        + multi_grid_svg(result, color=line_color, n=envs[active_scen].n)
                        + f'<div style="font-size:12px;line-height:1.55;margin-top:8px">'
                        f'{status}<br>{info.get("elapsed_min", 0):.1f} min · {result["hot"]} jams<br>'
                        f'Score: {result["reward"]:.1f}</div></div>',
                        unsafe_allow_html=True,
                    )
            cmp_rows = [
                {
                    "Agent / Baseline": label(name),
                    "Type": "Baseline / Oracle" if name in REFERENCE_METHODS else (
                        "5-Agent Ensemble" if name == "D3QN ensemble" else "Single RL Agent"
                    ),
                    "Delivered": f"{r['info'].get('n_delivered', len(r['events']))}/{len(r['dests'])}",
                    "Trip time (min)": round(r["info"].get("elapsed_min", 0.0), 1),
                    "Late (min)": round(r["info"].get("late_total", 0.0), 1),
                    "Jams hit": r["hot"],
                    "Moves": r["info"].get("steps", 0) + (r["pickup"]["steps"] if r["pickup"] else 0),
                    "Score": round(r["reward"], 1),
                }
                for name, r in vis_runs.items()
            ]
            st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")

    with st.expander("How reliable are these results?"):
        st.markdown(
            "- **All 4 RL agents:** 5 seeds × 4,000 training episodes scored on 500 shared **validation** trips.\n"
            "- **Top 2 tuned & 5-agent ensembles:** 5 seeds × 500 held-out **test** trips per situation (2,000-trip D3QN Ensemble study is in Data & experiments).\n"
            "- **Split:** 70% train / 15% validation / 15% test. All saved benchmarks start after pickup; multi-restaurant pickup is a fixed shortest-path demo."
        )

    step_nav_footer("p2_step", step_idx, P2_STEPS)


# ==============================================================================
# STEP 3 · ENSEMBLE & LEARNING (LIVE 5-AGENT VOTING + LEARNING CURVE)
# ==============================================================================
else:
    active_scen = st.session_state["p2_active_scen"]
    active_seed = int(st.session_state["p2_active_seed"])
    active_setup = st.session_state["p2_active_setup"]
    replay_models = [name for name in PART_A_MODELS + ("D3QN ensemble",) if name in policy_specs]

    h_l, h_r = st.columns([3.5, 1.1])
    with h_l:
        section_title(
            "How the 5-Agent D3QN Ensemble works",
            "Watch all 5 independently trained D3QN agents vote step-by-step on your Step 1 multi-stop trip.",
        )
    with h_r:
        st.write("")
        if replay_models and st.button("⚙️ Choose agent", width="stretch", key="p2_open_watch_dlg"):
            p2_watch_dialog(replay_models)

    learn_steps([
        ("5 Independent Agents", "Five D3QN agents are trained from different random seeds (Seed 0–4) over 4,000 episodes each."),
        ("Z-Score Normalize", "On every turn, each agent's 4 Q-values (Up/Down/Left/Right) are z-scored so no single agent dominates."),
        ("Vote & Pick Best Move", "The 5 normalized Q-vectors are averaged and the highest safe direction wins — reducing single-agent mistakes."),
    ])

    if replay_models:
        watch_model = st.session_state["p2_watch_model_val"]
        if watch_model not in replay_models:
            watch_model = replay_models[0]
        try:
            if watch_model in selected_checkpoints:
                selected = selected_checkpoints[watch_model]
                checkpoint_path = Path(selected["path"])
                completed_episodes = checkpoint_episodes(str(checkpoint_path), file_versions([checkpoint_path]))
                checkpoint_stage = {
                    "label": "Single trained agent",
                    "episode": completed_episodes,
                    "training_seed": int(selected["seed"]),
                }
            else:
                checkpoint_stage = {"label": "5-agent z-score ensemble", "episode": 4000}
            watched = cached_rollout(watch_model, active_seed, active_setup, active_scen)
            st.iframe(
                multi_animation_html(label(watch_model), checkpoint_stage, watched),
                height=575 if watch_model == "D3QN ensemble" else 500,
            )
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.warning(f"Could not replay this agent: {exc}")
    else:
        st.info("No saved multi-delivery agents are available to replay.")

    learning_curve = RESULT_DIR / "stageA_learning_curves.png"
    if learning_curve.exists():
        st.divider()
        section_title(
            "Multi-stop training learning curves",
            "How DQN, Double DQN, Dueling DQN, and D3QN improve across 4,000 practice episodes (5 seeds each).",
        )
        st.image(str(learning_curve), width="stretch")

    step_nav_footer("p2_step", step_idx, P2_STEPS)
