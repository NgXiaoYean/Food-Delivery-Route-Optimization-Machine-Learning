"""
Food Delivery Route AI — Page 2 (Several deliveries)

Guided 4-step walkthrough on the main page; pure section navigation in the sidebar.
"""
import sys
from copy import deepcopy
from html import escape
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "d3qn"))

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from compare.multi_route_animation import multi_animation_html
from env_multi import MultiDeliveryEnv
from multi_route_map import build_map, test_order_locations
from pages.multi_pickup_demo import plan_pickup_route
from pages.multi_trip_setup import prepare_trip
from ui_cache import app_versions, file_versions, read_csv, route_result
from ui_shared import (
    answer_card,
    apply_theme,
    beginner_model_guide,
    guided_stepper,
    html_kpi,
    learn_steps,
    page_hero,
    section_title,
    sidebar_header,
    step_footer,
    story_cards,
)

RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
STEPS = ("1 · Start Here", "2 · Try a Route", "3 · Compare AI", "4 · Watch It Learn")
TRAFFIC = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
TRAFFIC_ICONS = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
WEATHER_ICONS = {0: "☀️", 1: "🌬️", 2: "🌫️", 3: "⛈️"}

METHODS = {
    "D3QN ensemble": ("D3QN Voting Team", "#dc2626", "Five tuned D3QN models vote together on every turn."),
    "D3QN": ("D3QN", "#ea580c", "Combines Dueling DQN and Double DQN for multi-stop deliveries."),
    "Dueling DQN": ("Dueling DQN", "#0891b2", "Weighs overall trip difficulty and each turn separately."),
    "Double DQN": ("Double DQN", "#7c3aed", "Double-checks its own turn estimates before moving."),
    "DQN": ("DQN", "#2563eb", "Standard neural network trained for multi-stop deliveries."),
    "Greedy (nearest first)": ("Nearest customer first", "#9a9a9a", "Simple rule: drive straight to the closest customer, ignoring traffic."),
    "Planner (oracle)": ("Perfect-knowledge planner", "#333333", "Best-case reference that sees the entire traffic map in advance."),
}
PART_A_MODELS = ("DQN", "Double DQN", "Dueling DQN", "D3QN")
REFERENCE_METHODS = ("Greedy (nearest first)", "Planner (oracle)")
CHECKPOINT_NAMES = dict(zip(PART_A_MODELS, ("dqn", "double_dqn", "dueling_dqn", "d3qn")))
SCENARIO_LABELS = {
    "Normal": "Normal trip",
    "New order mid-trip": "A new order arrives mid-trip",
    "New traffic map": "Unfamiliar traffic map",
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
RESULT_STEPS = ("All 4 AI models", "Top 2 tuned", "5-model voting team")


def label(name):
    return METHODS.get(name, (name,))[0]


st.set_page_config(page_title="Delivery Route AI · Several deliveries", page_icon="📦", layout="wide")
apply_theme()

with st.sidebar:
    sidebar_header("pages/2_Multi_Order_D3QN.py")


@st.cache_resource(show_spinner="Loading multi-delivery AI models...", max_entries=2)
def load_everything(inventory):
    import d3qn_multi as dm
    from ensemble_multi import make_ensemble_policy
    from env_multi import greedy_policy_multi, planner_policy_multi

    ctx = dm.make_context(False)
    paths = sorted(RESULT_DIR.glob("d3qn_multi_seed*.pt"))
    nets = [dm.load_model(p)[0] for p in paths]
    policies = {
        "Greedy (nearest first)": greedy_policy_multi,
        "Planner (oracle)": planner_policy_multi,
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
            policies[name] = dm.make_policy(dm.load_model(best["path"])[0])
            selected_checkpoints[name] = best
    if len(nets) >= 2:
        policies["D3QN ensemble"] = make_ensemble_policy(nets)
    envs = {
        "Normal trip": ctx["test_env"],
        "A new order arrives mid-trip": ctx["dynamic_env"],
        "Unfamiliar traffic map": ctx["unseen_map_env"],
    }
    return envs, policies, selected_checkpoints, validation_leader


@st.cache_data(show_spinner=False)
def map_order_locations(data_version):
    return test_order_locations(DATA_PATH)


@st.cache_data(show_spinner=False, max_entries=32)
def checkpoint_episodes(path, versions):
    import d3qn_multi as dm
    return int(dm.load_model(Path(path))[1]["episodes"])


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
    while not done:
        before_flags, before_n = list(env.delivered_flags), len(env.dests)
        before_pos = tuple(env.pos)
        action = int(policy(env))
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
        moves.append({
            "action": ("Up", "Down", "Left", "Right")[action],
            "reward": round(float(rew), 2),
            "total": round(float(total), 2),
            "minutes": round(float(env.elapsed_min), 1),
            "feedback": feedback,
            "delivered_count": int(info["n_delivered"]),
            "order_count": int(info["k"]),
        })
        done = term or trunc
    return dict(
        trail=trail, moves=moves, start=start, dests=list(env.dests),
        deadlines=list(env.deadlines), events=events,
        new_order_step=new_order_step, new_order_time=new_order_time,
        n_initial=n0, delivered_at=delivered_at, reward=total, hot=hot,
        info=info, hotspots=env.hotspots.copy(), traffic=env.traffic,
        weather=env.weather, pickup=pickup,
    )


def draw(runs, n, size=(6.4, 6.6)):
    ref = next(iter(runs.values()))
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(ref["hotspots"], cmap="Reds", vmin=0, vmax=2.2, extent=(-0.5, n - 0.5, n - 0.5, -0.5))
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if ref["pickup"] and ref["pickup"]["steps"]:
        pickup_y, pickup_x = zip(*ref["pickup"]["path"])
        ax.plot(pickup_x, pickup_y, color="#15803d", lw=2.8, linestyle="--", zorder=3, label="Restaurant pickups")
    for j, (name, r) in enumerate(runs.items()):
        ys, xs = zip(*r["trail"])
        off = (j - (len(runs) - 1) / 2) * 0.07
        ax.plot(np.array(xs) + off, np.array(ys) + off, color=METHODS.get(name, (0, "C0"))[1],
                lw=2.4, alpha=0.9, label=label(name))
    if ref["pickup"]:
        for index, cell in enumerate(ref["pickup"]["restaurants"]):
            row, col = cell
            ax.scatter([col], [row], marker="s", s=230, color="#15803d", edgecolor="black", zorder=5)
            ax.annotate(chr(65 + index), (col, row), ha="center", va="center", fontsize=9,
                        zorder=6, color="white", weight="bold")
    else:
        sr, sc = ref["start"]
        ax.scatter([sc], [sr], marker="o", s=160, color="#2ca02c", edgecolor="black", zorder=5, label="Rider start")
    for i, (r, c) in enumerate(ref["dests"]):
        is_new = i >= ref["n_initial"]
        ax.scatter([c], [r], marker="*", s=460, color="#ff7f0e" if is_new else "#1f77b4", edgecolor="black", zorder=6)
        ax.annotate(f"{i + 1}", (c, r), ha="center", va="center", fontsize=8, zorder=7, color="white", weight="bold")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


RESOURCE_VERSIONS = app_versions(BASE_DIR, ("d3qn/result_multi",))
try:
    envs, policies, selected_checkpoints, validation_leader = load_everything(RESOURCE_VERSIONS)
    load_error = None
except Exception as exc:
    envs, policies, selected_checkpoints, validation_leader, load_error = {}, {}, {}, None, exc

page_hero(
    "Several deliveries · Guided tour",
    "Multi-Stop Delivery Route AI",
    "Watch one AI rider handle 1 to 3 customers at once — choosing both the drop-off order and the path around jams.",
)
st.write("")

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

ai_choices = [name for name in ("D3QN ensemble", "D3QN", "Dueling DQN", "Double DQN", "DQN") if name in policies]
if not ai_choices:
    ai_choices = list(REFERENCE_METHODS)

# Shared trip state across Steps 2, 3, and 4
st.session_state.setdefault("p2_scen_short", "Normal")
st.session_state.setdefault("p2_n_customers", 2)
st.session_state.setdefault("p2_primary", ai_choices[0])
st.session_state.setdefault("p2_show_greedy", True)
st.session_state.setdefault("p2_seed", 7)
st.session_state.setdefault("p2_setup", {"mode": "dataset", "order_indices": [7, 8], "pickup": {"restaurants": []}})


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
        return rollout(local_env, policies[name], seed, setup)

    return route_result(
        "multi-trip", RESOURCE_VERSIONS,
        dict(model=name, seed=seed, setup=setup, scenario=scenario),
        compute,
    )


step_idx = guided_stepper("p2_step", STEPS)


# ==============================================================================
# STEP 1 · START HERE
# ==============================================================================
if step_idx == 0:
    story_cards([
        ("📦", "1. Multiple stops at once",
         "A rider carries up to 3 customer orders in one trip and must decide which customer to visit first."),
        ("🆕", "2. Live mid-trip surprises",
         "We also test what happens when a brand-new order pops up on the rider's phone mid-delivery, or when jams move."),
        ("🤝", "3. Five AI brains voting",
         "Our top performer combines 5 trained D3QN models that vote on every move, beating the naive nearest-first rule."),
    ])

    section_title("Quick guide to the AI names", "Same neural-network family, now trained to juggle multiple customers.")
    beginner_model_guide([
        ("D3QN Voting Team", "Five separately trained D3QN models vote together on every turn for the most reliable routes.", "Top pick"),
        ("D3QN", "Single Dueling + Double DQN model — strong on both drop-off order and jam avoidance.", None),
        ("Dueling DQN", "Weighs overall trip difficulty separately from each turn.", None),
        ("Double DQN", "Double-checks turn values to reduce over-optimistic choices.", None),
        ("DQN", "Standard neural network baseline for multi-stop deliveries.", None),
    ])

    st.write("")
    col_cta, _ = st.columns([1.6, 2.4])
    with col_cta:
        if st.button("Start: Try a Route →", type="primary", width="stretch", key="p2_hero_start"):
            st.session_state["p2_step"] = 1
            st.rerun()


# ==============================================================================
# STEP 2 · TRY A ROUTE (ALL CONTROLS CLEANLY ON THE MAIN PAGE)
# ==============================================================================
elif step_idx == 1:
    c_scen, c_cust, c_model, c_ref = st.columns([1.9, 0.9, 1.3, 1.0], gap="medium")
    with c_scen:
        scen_short = st.segmented_control(
            "Trip situation", list(SCENARIO_LABELS),
            default=st.session_state["p2_scen_short"], required=True,
            key="p2_scen_ctrl",
        ) or "Normal"
        st.session_state["p2_scen_short"] = scen_short
    scen_name = SCENARIO_LABELS[scen_short]
    is_dynamic = scen_name == "A new order arrives mid-trip"
    customer_options = [1, 2] if is_dynamic else [1, 2, 3]
    default_n = min(int(st.session_state["p2_n_customers"]), max(customer_options))

    with c_cust:
        n_cust = st.segmented_control(
            "Customers", customer_options,
            default=default_n, required=True,
            key=f"p2_cust_ctrl_{is_dynamic}",
        )
        n_customers = int(n_cust) if n_cust is not None else default_n
        st.session_state["p2_n_customers"] = n_customers

    with c_model:
        primary = st.selectbox(
            "AI planner", ai_choices,
            index=ai_choices.index(st.session_state["p2_primary"]) if st.session_state["p2_primary"] in ai_choices else 0,
            format_func=label,
            help=METHODS.get(st.session_state["p2_primary"], ("", "", ""))[2],
        )
        st.session_state["p2_primary"] = primary

    with c_ref:
        st.write("")
        st.session_state["p2_show_greedy"] = st.toggle(
            "Compare nearest-first",
            value=st.session_state["p2_show_greedy"],
            help="Show a grey reference route that always drives to the closest customer ignoring traffic.",
        )

    # ---- Optional advanced customization ----
    compare_all = False
    include_oracle = False
    with st.expander("Customize orders, restaurants, or grid"):
        source = st.segmented_control(
            "Order source", ["From dataset", "Make my own", "Ready-made test trip"],
            default="From dataset", required=True, label_visibility="collapsed", key="p2_source_ctrl",
        ) or "From dataset"

        if source == "Ready-made test trip":
            seed = int(st.number_input("Test trip number (0–499)", 0, 499, int(st.session_state["p2_seed"]), step=1))
            setup = {"mode": "example"}
        elif source == "From dataset":
            r_col, s_col = st.columns([1.4, 1])
            if not is_dynamic:
                n_rest = r_col.segmented_control(
                    "Pickup restaurants", list(range(1, n_customers + 1)),
                    default=1, required=True, key=f"p2_ds_rest_{n_customers}",
                    help="Pick 2 or 3 to include a restaurant-to-restaurant pickup route before deliveries.",
                )
                n_restaurants = int(n_rest) if n_rest is not None else 1
            else:
                n_restaurants = 1
            seed = int(s_col.number_input("Map layout # (0–499)", 0, 499, int(st.session_state["p2_seed"]), step=1))
            available = list(range(len(test_orders)))
            selected = []
            ord_cols = st.columns(n_customers)
            for i in range(n_customers):
                choice = ord_cols[i].selectbox(
                    f"Customer {i + 1}", available,
                    index=min(7 + i, len(available) - 1),
                    format_func=lambda idx: order_labels[idx],
                    key=f"p2_ord_{n_customers}_{i}",
                )
                selected.append(choice)
                available.remove(choice)
            setup = {"mode": "dataset", "order_indices": selected}
            if not is_dynamic:
                ds_rests = [(4, 3), (4, 6), (6, 6)]
                setup["pickup"] = {"restaurants": ds_rests[:n_restaurants] if n_restaurants > 1 else []}
            else:
                setup["late_index"] = st.selectbox(
                    "Mid-trip arriving order", available,
                    index=min(9, len(available) - 1),
                    format_func=lambda idx: order_labels[idx],
                )
        else:
            mc1, mc2, mc3, mc4 = st.columns([1.2, 1.2, 1.1, 1.1])
            t_v = mc1.segmented_control("Traffic", list(TRAFFIC), default=1, required=True, format_func=lambda x: TRAFFIC[x])
            w_v = mc2.segmented_control("Weather", list(WEATHER), default=0, required=True, format_func=lambda x: WEATHER[x])
            jam_pct = mc3.slider("Jam blocks", 0, 50, 15, 5, format="%d%%")
            if not is_dynamic:
                n_r = mc4.segmented_control("Restaurants", list(range(1, n_customers + 1)), default=1, required=True, key=f"p2_cu_rest_{n_customers}")
                n_restaurants = int(n_r) if n_r is not None else 1
            else:
                n_restaurants = 1

            defaults = [(2, 6), (7, 3), (8, 8)]
            restaurants = []
            if not is_dynamic:
                rcols = st.columns(n_restaurants)
                for i in range(n_restaurants):
                    r0, c0 = [(4, 4), (4, 6), (6, 6)][i]
                    letter = chr(65 + i)
                    with rcols[i]:
                        rr = st.number_input(f"Rest. {letter} row", 0, 9, r0, key=f"p2_rr_{i}")
                        rc = st.number_input(f"Rest. {letter} col", 0, 9, c0, key=f"p2_rc_{i}")
                        restaurants.append((rr, rc))
                start = restaurants[-1]
            else:
                sc1, sc2 = st.columns(2)
                start = (sc1.number_input("Rider row", 0, 9, 4), sc2.number_input("Rider col", 0, 9, 4))

            destinations, deadlines = [], []
            ccols = st.columns(n_customers)
            for i in range(n_customers):
                with ccols[i]:
                    cr = st.number_input(f"Cust. {i + 1} row", 0, 9, defaults[i][0], key=f"p2_cr_{i}")
                    cc = st.number_input(f"Cust. {i + 1} col", 0, 9, defaults[i][1], key=f"p2_cc_{i}")
                    dl = st.number_input(f"Cust. {i + 1} target (min)", 5, 180, 40, step=5, key=f"p2_dl_{i}")
                    destinations.append((cr, cc))
                    deadlines.append(dl)

            setup = {
                "mode": "custom", "start": start, "destinations": destinations,
                "deadlines": deadlines,
                "traffic": int(t_v) if t_v is not None else 1,
                "weather": int(w_v) if w_v is not None else 0,
                "hotspot_frac": jam_pct / 100.0,
            }
            if not is_dynamic:
                setup["pickup"] = {"restaurants": restaurants}
            seed = 7
            if is_dynamic:
                dc1, dc2, dc3 = st.columns(3)
                setup["arrival_step"] = dc1.number_input("Arrives at move", 3, 8, 5)
                setup["late_distance_km"] = dc2.number_input("New order km", 1.0, 30.0, 6.0, step=1.0)
                setup["late_target_min"] = dc3.number_input("New order target (min)", 5, 180, 40, step=5)

        t1, t2 = st.columns(2)
        compare_all = t1.toggle("Overlay all 4 AI models on map", value=False)
        include_oracle = t2.toggle("Overlay perfect-knowledge planner", value=False)

    st.session_state["p2_seed"] = seed
    st.session_state["p2_setup"] = setup

    chosen = list(dict.fromkeys(
        [primary]
        + ([name for name in PART_A_MODELS if name in policies] if compare_all else [])
        + (["Greedy (nearest first)"] if st.session_state["p2_show_greedy"] and primary != "Greedy (nearest first)" else [])
        + (["Planner (oracle)"] if include_oracle else [])
    ))

    env = envs[scen_name]
    if setup["mode"] == "custom":
        env = MultiDeliveryEnv(
            env.orders, max_km=env.max_km, dynamic=is_dynamic,
            map_seed=123 if scen_name == "Unfamiliar traffic map" else 0,
            hotspot_frac=setup["hotspot_frac"],
        )

    try:
        runs = {name: cached_rollout(name, int(seed), setup, scen_name) for name in chosen}
    except ValueError as exc:
        st.error(str(exc))
        runs = {}

    if runs:
        ref = runs[primary]
        greedy_ref = runs.get("Greedy (nearest first)") or cached_rollout("Greedy (nearest first)", int(seed), setup, scen_name)
        delivered_at = ref["delivered_at"]
        delivered = ref["info"].get("n_delivered", len(ref["events"]))
        total_orders = len(ref["dests"])
        elapsed = ref["info"].get("elapsed_min", 0.0)
        on_time = sum(t <= ref["deadlines"][i] for i, t in delivered_at.items())
        saved_min = round(greedy_ref["info"].get("elapsed_min", 0.0) - elapsed, 1)

        if delivered == total_orders and saved_min > 0:
            st.success(
                f"**{label(primary)}** delivered all **{delivered}/{total_orders}** orders in **{elapsed:.1f} min** — "
                f"**{saved_min:.1f} min faster** than Nearest-first."
            )
        elif delivered == total_orders:
            st.info(
                f"**{label(primary)}** delivered all **{delivered}/{total_orders}** orders in **{elapsed:.1f} min** "
                f"({on_time}/{total_orders} on time)."
            )
        else:
            st.warning(f"**{label(primary)}** delivered **{delivered}/{total_orders}** before the move limit.")

        # 3 clean KPI cards
        kpi_time = html_kpi(
            "⏱️", "Total trip time", f"{elapsed:.1f} min",
            f"{delivered}/{total_orders} delivered · {on_time}/{total_orders} on time",
            "good" if delivered == total_orders and on_time == total_orders else "",
        )
        if saved_min > 0:
            kpi_vs = html_kpi("⚡", "Time saved", f"{saved_min:.1f} min", "Faster than Nearest-first", "good")
        elif saved_min == 0:
            kpi_vs = html_kpi("⚡", "vs. Nearest-first", "Same time", "Matched baseline speed")
        else:
            kpi_vs = html_kpi("⚡", "vs. Nearest-first", f"+{abs(saved_min):.1f} min", "Slower on this trip", "bad")
        kpi_jams = html_kpi(
            "🚦", "Traffic jams hit", str(ref["hot"]),
            f"Nearest-first hit {greedy_ref['hot']} · {TRAFFIC[ref['traffic']]} traffic",
            "good" if ref["hot"] < greedy_ref["hot"] else "",
        )
        st.markdown(f'<div class="kpi-grid">{kpi_time}{kpi_vs}{kpi_jams}</div>', unsafe_allow_html=True)

        p2_views = ("🗺️ Street map", "🎮 Live moving grid")
        p2_view = st.segmented_control(
            "Display mode", p2_views, default=p2_views[0],
            required=True, label_visibility="collapsed", key="p2_view_mode",
        ) or p2_views[0]

        if p2_view == p2_views[1]:
            stage_meta = {"label": "Trained model", "episode": 4000}
            st.iframe(multi_animation_html(label(primary), stage_meta, ref), height=500)
        else:
            col_map, col_plan = st.columns([2.2, 1], gap="medium")
            with col_map:
                try:
                    locations = map_order_locations(file_versions([DATA_PATH])) if setup["mode"] == "dataset" else pd.DataFrame()
                    map_html, _ = build_map(runs, primary, setup, locations)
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
                        ("Planner", escape(label(primary))),
                        ("Traffic", f"{TRAFFIC_ICONS[ref['traffic']]} {TRAFFIC[ref['traffic']]}"),
                        ("Weather", f"{WEATHER_ICONS[ref['weather']]} {WEATHER[ref['weather']]}"),
                        ("Total moves", str(total_steps)),
                    ]
                )
                st.markdown(
                    '<div class="panel"><div class="panel-title">Stop-by-stop plan</div>'
                    '<div class="panel-sub">Drop-off order chosen by the AI</div>'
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
                    rows.append({
                        "Planner": label(name),
                        "Delivered": f"{info.get('n_delivered', len(result['events']))}/{len(result['dests'])}",
                        "Trip time (min)": round(info.get("elapsed_min", 0.0), 1),
                        "Drop-off order": order_txt,
                        "Jams hit": result["hot"],
                        "Score": round(result["reward"], 1),
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    step_footer("p2_step", step_idx, STEPS)


# ==============================================================================
# STEP 3 · COMPARE AI
# ==============================================================================
elif step_idx == 2:
    section_title("Which multi-stop AI performs best?", "Tested across 500 shared trips in three delivery situations.")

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
            "5-model AI voting teams beat Nearest-first and approach full-map perfection",
            f"On normal multi-stop trips, the D3QN and Dueling DQN voting teams tied at "
            f"{d3qn['on_time_order_rate'] * 100:.1f}% on-time (100% delivered), beating Nearest-first "
            f"({greedy['on_time_order_rate'] * 100:.1f}%) and coming close to the full-map oracle "
            f"({planner['on_time_order_rate'] * 100:.1f}%). D3QN edged ahead on mid-trip new orders and unfamiliar maps.",
        )

    step_choice = st.segmented_control(
        "Experiment stage", RESULT_STEPS, default=RESULT_STEPS[2],
        required=True, key="multi_results_step", label_visibility="collapsed",
    ) or RESULT_STEPS[2]

    if step_choice == RESULT_STEPS[0]:
        comparison_path = RESULT_DIR / "ladder_default_runs.csv"
        if not comparison_path.exists():
            st.info("Four-model comparison results have not been saved yet.")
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
                "Model": metrics.index,
                "Trips completed (%)": metrics["Delivered"].to_numpy() * 100,
                "Orders on time (%)": metrics["On_time"].to_numpy() * 100,
                "Avg completed trip (min)": metrics["Time_min"].to_numpy(),
                "Avg delivery steps": metrics["Steps"].to_numpy(),
            })
            for col, field in zip(st.columns(2, gap="medium"), ("Trips completed (%)", "Orders on time (%)")):
                with col:
                    st.markdown(f"**{field}**")
                    base = alt.Chart(table).encode(
                        y=alt.Y("Model:N", sort=list(PART_A_MODELS), title=None, axis=alt.Axis(labelLimit=145)),
                        x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 118]),
                                axis=alt.Axis(values=list(range(0, 101, 20)))),
                        tooltip=["Model", alt.Tooltip(f"{field}:Q", format=".1f")],
                    )
                    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                        color=alt.condition(
                            alt.datum.Model == (validation_leader or ""),
                            alt.value("#EA580C"), alt.value("#CBD5E1"),
                        )
                    )
                    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#374151").encode(
                        text=alt.Text(f"{field}:Q", format=".1f")
                    )
                    st.altair_chart((bars + labels).properties(height=180), width="stretch")
            with st.expander("See exact numbers"):
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    elif step_choice == RESULT_STEPS[1]:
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
                table.columns = ["Situation", "Model", "Trips completed (%)", "Orders on time (%)", "Avg completed trip (min)"]
                table["Situation"] = table["Situation"].map(SITUATION_NAMES)
                table["Trips completed (%)"] *= 100
                table["Orders on time (%)"] *= 100
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    else:
        if team is None:
            st.info("Voting-team comparison results have not been saved yet.")
        else:
            keep = {
                "D3QN voting team": "D3QN Voting Team",
                "Dueling DQN voting team": "Dueling DQN Voting Team",
                "Greedy": "Nearest customer first (rule)",
                "Planner": "Perfect-knowledge planner",
            }
            chart = team[team["model"].isin(keep)].copy()
            chart["Planner"] = chart["model"].map(keep)
            chart["Situation"] = chart["scenario"].map(SITUATION_NAMES)
            chart["Orders on time (%)"] = chart["on_time_order_rate"] * 100
            order = list(keep.values())
            base = alt.Chart(chart).encode(
                y=alt.Y("Planner:N", title=None, sort=order, axis=alt.Axis(labelLimit=240)),
                x=alt.X("Orders on time (%):Q", title="Orders on time (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Situation", "Planner", alt.Tooltip("Orders on time (%):Q", format=".1f")],
            )
            bars = base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("Planner:N", sort=order, legend=None,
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
                table = chart[["Situation", "Planner", "success_rate", "Orders on time (%)", "avg_trip_time_min"]].copy()
                table.columns = ["Situation", "Planner", "Trips completed (%)", "Orders on time (%)", "Avg completed trip (min)"]
                table["Trips completed (%)"] *= 100
                st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")

    with st.expander("Compare all 4 AI paths on your Step 2 trip"):
        scen_name = SCENARIO_LABELS[st.session_state["p2_scen_short"]]
        cur_seed = int(st.session_state["p2_seed"])
        cur_setup = st.session_state["p2_setup"]
        avail = [n for n in PART_A_MODELS if n in policies]
        cols = st.columns(min(4, max(1, len(avail))), gap="small")
        for idx, name in enumerate(avail):
            try:
                res = cached_rollout(name, cur_seed, cur_setup, scen_name)
            except ValueError as exc:
                st.warning(f"{name}: {exc}")
                continue
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"**{label(name)}**")
                    fig = draw({name: res}, envs[scen_name].n, size=(3.2, 3.5))
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)
                    st.caption(
                        f"{res['info'].get('n_delivered', len(res['events']))}/{len(res['dests'])} delivered · "
                        f"{res['info'].get('elapsed_min', 0):.1f} min"
                    )

    step_footer("p2_step", step_idx, STEPS)


# ==============================================================================
# STEP 4 · WATCH IT LEARN
# ==============================================================================
else:
    section_title("Watch the multi-stop AI in action", "Press Play to follow the trained AI move by move.")
    learn_steps([
        ("Explore", "Early on, the rider moves randomly and visits customers in any order."),
        ("Get feedback", "Each delivered order earns +50 points; jams and late minutes lose points."),
        ("Improve", "Over 4,000 practice trips it learns both the smartest visit order and how to dodge jams."),
    ])

    replay_models = [name for name in PART_A_MODELS if name in selected_checkpoints]
    if replay_models:
        watch_model = st.selectbox(
            "AI model to watch", replay_models, key="multi_learning_model",
            index=replay_models.index(validation_leader) if validation_leader in replay_models else 0,
        )
        selected = selected_checkpoints[watch_model]
        checkpoint_path = Path(selected["path"])
        try:
            completed_episodes = checkpoint_episodes(str(checkpoint_path), file_versions([checkpoint_path]))
            checkpoint_stage = {
                "label": "Trained model",
                "episode": completed_episodes,
                "training_seed": int(selected["seed"]),
            }
            scen_name = SCENARIO_LABELS[st.session_state["p2_scen_short"]]
            watched = cached_rollout(watch_model, int(st.session_state["p2_seed"]), st.session_state["p2_setup"], scen_name)
            st.iframe(multi_animation_html(watch_model, checkpoint_stage, watched), height=500)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.warning(f"Could not replay this model: {exc}")
    else:
        st.info("No saved multi-delivery models are available to replay.")

    learning_curve = RESULT_DIR / "stageA_learning_curves.png"
    if learning_curve.exists():
        with st.expander("See training reward curve"):
            st.image(str(learning_curve), width="stretch")

    step_footer("p2_step", step_idx, STEPS, next_page=("pages/3_Data_and_Experiments.py", "Explore Data & Experiments"))
