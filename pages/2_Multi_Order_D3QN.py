"""
"Several deliveries" page: one rider, 1 to 3 customers, optional new order mid-trip.
Restaurant pickups use a separate reference plan; D3QN still plans deliveries only.
Shows the four trained Part A DQN-family agents, a tuned D3QN ensemble, and two rule-based references.

Opened from the delivery choice in the sidebar.
Run from the project root:  streamlit run app.py
Needs saved models in d3qn/result_multi/ (made by ladder_multi.py and d3qn_multi.py --stage C).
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
from ui_cache import app_versions, file_versions, read_csv, route_result

from ui_shared import (answer_card, apply_theme, html_kpi, learn_steps, page_hero,
                       section_title, sidebar_header, step_head)
from env_multi import MultiDeliveryEnv
from pages.multi_pickup_demo import plan_pickup_route
from pages.multi_trip_setup import prepare_trip
from compare.multi_route_animation import multi_animation_html
from multi_route_map import build_map, test_order_locations

RESULT_DIR = BASE_DIR / "d3qn" / "result_multi"
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
TRAFFIC = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
TRAFFIC_ICONS = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}
WEATHER_ICONS = {0: "☀️", 1: "🌬️", 2: "🌫️", 3: "⛈️"}

# Internal method name -> (short label, colour, one-line explanation)
METHODS = {
    "DQN": ("DQN", "#2563eb", "Standard Deep Q-Network trained for several deliveries."),
    "Double DQN": ("Double DQN", "#7c3aed", "Uses separate networks to select and score the next move."),
    "Dueling DQN": ("Dueling DQN", "#0891b2", "Separates the value of a situation from the advantage of each move."),
    "D3QN": ("D3QN", "#ea580c", "Combines Double DQN and Dueling DQN."),
    "D3QN ensemble": ("D3QN ensemble · tuned", "#dc2626",
                      "Part B: several tuned D3QN models vote on each move; trained separately from the four-model comparison."),
    "Greedy (nearest first)": ("Nearest customer first", "#9a9a9a",
                               "Simple rule: always drive to the closest customer, ignoring traffic."),
    "Planner (oracle)": ("Perfect-knowledge planner", "#333333",
                         "Sees the whole traffic map in advance. A best-case reference, not a real rider."),
}
PART_A_MODELS = ("DQN", "Double DQN", "Dueling DQN", "D3QN")
REFERENCE_METHODS = ("Greedy (nearest first)", "Planner (oracle)")
CHECKPOINT_NAMES = dict(zip(PART_A_MODELS, ("dqn", "double_dqn", "dueling_dqn", "d3qn")))
SCENARIOS = {
    "Normal trip": "All orders are known when the rider leaves.",
    "A new order arrives mid-trip": "An extra customer is added while the rider is already driving.",
    "Unfamiliar traffic map": "Traffic jams are in places the AI never saw during training.",
}


def label(name):
    return METHODS.get(name, (name,))[0]


st.set_page_config(page_title="Several deliveries", page_icon="📦", layout="wide")
apply_theme()


@st.cache_resource(show_spinner="Loading data and trained models ...", max_entries=2)
def load_everything(inventory):
    import d3qn_multi as dm
    from ensemble_multi import make_ensemble_policy
    from env_multi import greedy_policy_multi, planner_policy_multi

    ctx = dm.make_context(False)
    paths = sorted(RESULT_DIR.glob("d3qn_multi_seed*.pt"))
    nets = [dm.load_model(p)[0] for p in paths]
    policies = {"Greedy (nearest first)": greedy_policy_multi, "Planner (oracle)": planner_policy_multi}
    selected_checkpoints = {}
    validation_leader = None
    runs_path = RESULT_DIR / "ladder_default_runs.csv"
    if runs_path.exists():
        runs = read_csv(runs_path)
        counts = runs.groupby("variant")["seed"].nunique()
        if all(counts.get(name, 0) >= 3 for name in PART_A_MODELS):
            means = runs.groupby("variant")[["success_rate", "on_time_order_rate",
                                            "avg_trip_time_min", "avg_reward"]].mean()
            validation_leader = means.sort_values(
                ["success_rate", "on_time_order_rate", "avg_trip_time_min", "avg_reward"],
                ascending=[False, False, True, False],
            ).index[0]
        for name in PART_A_MODELS:
            options = runs[runs["variant"] == name].copy()
            options["path"] = options["seed"].map(
                lambda seed: RESULT_DIR / f"ladder_default_{CHECKPOINT_NAMES[name]}_seed{int(seed)}.pt")
            options = options[options["path"].map(Path.exists)]
            if options.empty:
                continue
            # Success first, then on-time orders, travel time and reward on validation trips.
            best = options.sort_values(
                ["success_rate", "on_time_order_rate", "avg_trip_time_min", "avg_reward"],
                ascending=[False, False, True, False],
            ).iloc[0]
            policies[name] = dm.make_policy(dm.load_model(best["path"])[0])
            selected_checkpoints[name] = best
    if len(nets) >= 2:
        policies["D3QN ensemble"] = make_ensemble_policy(nets)
    envs = {"Normal trip": ctx["test_env"], "A new order arrives mid-trip": ctx["dynamic_env"],
            "Unfamiliar traffic map": ctx["unseen_map_env"]}
    return envs, policies, selected_checkpoints, validation_leader


def model_inventory():
    """Refresh cached models when training adds a checkpoint or results file."""
    return app_versions(BASE_DIR, ("d3qn/result_multi",))


@st.cache_data(show_spinner=False)
def map_order_locations(data_version):
    return test_order_locations(DATA_PATH)


def rollout(env, policy, seed, setup):
    """Drive one trip and record the path and the delivery events."""
    prepare_trip(env, seed, setup)
    pickup = None
    if setup.get("pickup"):
        restaurants = setup["pickup"].get("restaurants") or [env.pos]
        pickup = plan_pickup_route(env, restaurants)
        # D3QN begins at the last restaurant; its clock includes earlier pickup legs.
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
            "Trip stopped at the move limit" if trunc else
            "Map edge" if env.pos == before_pos else
            "Traffic jam" if env.hotspots[env.pos] else "Moved to next block"
        )
        moves.append({"action": ("Up", "Down", "Left", "Right")[action],
                      "reward": round(float(rew), 2), "total": round(float(total), 2),
                      "minutes": round(float(env.elapsed_min), 1), "feedback": feedback,
                      "delivered_count": int(info["n_delivered"]),
                      "order_count": int(info["k"])})
        done = term or trunc
    return dict(trail=trail, moves=moves, start=start, dests=list(env.dests), deadlines=list(env.deadlines), events=events,
                new_order_step=new_order_step, new_order_time=new_order_time, n_initial=n0,
                delivered_at=delivered_at, reward=total, hot=hot, info=info,
                hotspots=env.hotspots.copy(), traffic=env.traffic, weather=env.weather,
                pickup=pickup)


def cached_rollout(name, seed, setup, scenario):
    def compute():
        # Never mutate a shared cached environment while serving a visitor.
        base = envs[scenario]
        if setup["mode"] == "custom":
            local_env = MultiDeliveryEnv(base.orders, max_km=base.max_km, dynamic=base.dynamic,
                map_seed=123 if scenario == "Unfamiliar traffic map" else 0,
                hotspot_frac=setup["hotspot_frac"])
        else:
            local_env = deepcopy(base)
        return rollout(local_env, policies[name], seed, setup)
    return route_result("multi-trip", RESOURCE_VERSIONS,
        dict(model=name, seed=seed, setup=setup, scenario=scenario), compute)


@st.cache_data(show_spinner=False, max_entries=32)
def checkpoint_episodes(path, versions):
    import d3qn_multi as dm
    return int(dm.load_model(Path(path))[1]["episodes"])


def draw(runs, n, size=(6.4, 6.6)):
    ref = next(iter(runs.values()))
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(ref["hotspots"], cmap="Reds", vmin=0, vmax=2.2, extent=(-0.5, n - 0.5, n - 0.5, -0.5))
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True); ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if ref["pickup"] and ref["pickup"]["steps"]:
        pickup_y, pickup_x = zip(*ref["pickup"]["path"])
        ax.plot(pickup_x, pickup_y, color="#15803d", lw=2.8, linestyle="--", zorder=3,
                label="Restaurant pickups")
    for j, (name, r) in enumerate(runs.items()):
        ys, xs = zip(*r["trail"])
        off = (j - (len(runs) - 1) / 2) * 0.07
        ax.plot(np.array(xs) + off, np.array(ys) + off, color=METHODS.get(name, (0, "C0"))[1],
                lw=2.4, alpha=0.9, label=label(name))
    if ref["pickup"]:
        for index, cell in enumerate(ref["pickup"]["restaurants"]):
            letter = chr(65 + index)
            row, col = cell
            ax.scatter([col], [row], marker="s", s=230, color="#15803d", edgecolor="black", zorder=5)
            ax.annotate(letter, (col, row), ha="center", va="center", fontsize=9,
                        zorder=6, color="white", weight="bold")
    else:
        sr, sc = ref["start"]
        ax.scatter([sc], [sr], marker="o", s=160, color="#2ca02c", edgecolor="black", zorder=5, label="Rider starts here")
    for i, (r, c) in enumerate(ref["dests"]):
        is_new = i >= ref["n_initial"]
        ax.scatter([c], [r], marker="*", s=460, color="#ff7f0e" if is_new else "#1f77b4", edgecolor="black", zorder=6)
        ax.annotate(f"{i + 1}", (c, r), ha="center", va="center", fontsize=8, zorder=7, color="white", weight="bold")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ==============================================================================
# SIDEBAR: trip inputs and route-planner choice
# ==============================================================================
RESOURCE_VERSIONS = model_inventory()
try:
    envs, policies, selected_checkpoints, validation_leader = load_everything(RESOURCE_VERSIONS)
    load_error = None
except Exception as exc:  # missing data or models: tell the user exactly what to run
    envs, policies, selected_checkpoints, validation_leader, load_error = {}, {}, {}, None, exc

if load_error is None:
    test_orders = envs["Normal trip"].orders
    order_labels = [
        (f"Test order #{i + 1} · {row.distance_km:.1f} km · "
         f"{TRAFFIC[int(row.traffic)]} traffic · {row.time_taken:.0f} historical min")
        for i, row in enumerate(test_orders.itertuples(index=False))
    ]

    def order_label(index):
        return order_labels[index]

with st.sidebar:
    sidebar_header("pages/2_Multi_Order_D3QN.py")
    if load_error is None:
        step_head(1, "Choose orders")
        source = st.segmented_control(
            "Where the orders come from", ["From dataset", "Make my own"],
            default="From dataset", label_visibility="collapsed",
            help="Pick held-out dataset rows, or set the traffic and customer locations yourself.",
        ) or "From dataset"
        with st.expander("More options: trip situation"):
            scen_name = st.selectbox("Situation", list(SCENARIOS))
            st.caption(SCENARIOS[scen_name])
        is_dynamic = scen_name == "A new order arrives mid-trip"
        customer_options = [1, 2] if is_dynamic else [1, 2, 3]

        if source == "From dataset":
            example_trip = st.toggle("Use a ready-made example trip", value=False,
                                     help="Reproduce one of the original numbered test trips; orders are already picked up.")
            if example_trip:
                seed = st.number_input("Example trip number (0–499)", 0, 499, 7, step=1,
                                       help="Every planner sees the same generated test trip.")
                setup = {"mode": "example"}
                st.caption("This saved example starts after pickup, so restaurant count is unavailable.")
            else:
                n_customers = st.segmented_control(
                    "Customers at start", customer_options,
                    default=2, key=f"dataset_count_{is_dynamic}")
                n_restaurants = (st.segmented_control(
                    "Restaurants to collect from", list(range(1, n_customers + 1)),
                    default=1, key=f"dataset_restaurants_{n_customers}") if not is_dynamic else 1)
                if is_dynamic:
                    st.caption("The new mid-trip order is already picked up; restaurant stops are not simulated here.")
                else:
                    st.caption("Collect all orders at Restaurant A if you choose 1. With more restaurants, "
                               "the rider visits A, B, then C before delivering. Extra orders are collected "
                               "at the last restaurant.")
                available = list(range(len(test_orders)))
                selected = []
                for i in range(n_customers):
                    choice = st.selectbox(f"Customer {i + 1} · dataset order", available,
                                          index=min(7 + i, len(available) - 1),
                                          format_func=order_label)
                    selected.append(choice)
                    available.remove(choice)
                setup = {"mode": "dataset", "order_indices": selected}
                if not is_dynamic:
                    dataset_restaurants = [(4, 3), (4, 6), (6, 6)]
                    setup["pickup"] = {"restaurants": dataset_restaurants[:n_restaurants]
                                       if n_restaurants > 1 else []}
                if is_dynamic:
                    setup["late_index"] = st.selectbox("Order arriving mid-trip", available,
                                                         index=min(9, len(available) - 1),
                                                         format_func=order_label)
                with st.expander("Change the map layout"):
                    seed = st.number_input("Layout number (0–499)", 0, 499, 7, step=1,
                                           help="Controls the starting cell and the placement of customers.")
                st.caption("These are separate test-set orders combined into a simulated trip, "
                           "not a recorded group delivery. Their distances become grid destinations; "
                           "historical times act as delivery targets. The first order sets traffic and weather.")
                if n_restaurants > 1 and not is_dynamic:
                    st.caption("The restaurant stops are illustrative grid locations, not the recorded GPS "
                               "positions of the selected dataset orders.")
        else:
            n_customers = st.segmented_control(
                "Customers at start", customer_options,
                default=2, key=f"custom_count_{is_dynamic}")
            n_restaurants = (st.segmented_control(
                "Restaurants to collect from", list(range(1, n_customers + 1)),
                default=1, key=f"custom_restaurants_{n_customers}") if not is_dynamic else 1)
            if is_dynamic:
                st.caption("The new mid-trip order is already picked up; restaurant stops are not simulated here.")
            else:
                st.caption("The rider collects all orders before delivery. Extra orders come from the last restaurant.")
            traffic = st.segmented_control("Traffic", list(TRAFFIC), default=1,
                                           format_func=lambda x: TRAFFIC[x])
            weather = st.segmented_control("Weather", list(WEATHER), default=0,
                                           format_func=lambda x: WEATHER[x])
            jam_pct = st.slider("Traffic-jam blocks", 0, 50, 15, 5, format="%d%%")
            defaults = [(2, 6), (7, 3), (8, 8)]
            with st.expander("Set restaurants and customers" if not is_dynamic else
                             "Set rider and customer locations", expanded=True):
                st.caption("Choose cells on the 10×10 grid. Row 0 is the top; column 0 is the left.")
                restaurants = []
                for i in range(n_restaurants if not is_dynamic else 0):
                    col1, col2 = st.columns(2)
                    row, col = [(4, 4), (4, 6), (6, 6)][i]
                    letter = chr(65 + i)
                    restaurants.append((col1.number_input(f"Restaurant {letter} row", 0, 9, row),
                                        col2.number_input(f"Restaurant {letter} column", 0, 9, col)))
                if not is_dynamic:
                    start = restaurants[-1]
                else:
                    col1, col2 = st.columns(2)
                    start = (col1.number_input("Rider row", 0, 9, 4),
                             col2.number_input("Rider column", 0, 9, 4))
                destinations = []
                for i in range(n_customers):
                    col1, col2 = st.columns(2)
                    destinations.append((col1.number_input(f"Customer {i + 1} row", 0, 9, defaults[i][0]),
                                         col2.number_input(f"Customer {i + 1} column", 0, 9, defaults[i][1])))
            deadlines = [st.number_input(f"Customer {i + 1} target (min)", 5, 180, 40, step=5)
                         for i in range(n_customers)]
            st.caption("Each customer's target is measured from the start of the trip.")
            setup = {"mode": "custom", "start": start, "destinations": destinations,
                     "deadlines": deadlines, "traffic": traffic, "weather": weather,
                     "hotspot_frac": jam_pct / 100}
            if not is_dynamic:
                setup["pickup"] = {"restaurants": restaurants}
            seed = 7
            if is_dynamic:
                setup["arrival_step"] = st.number_input("New order arrives after step", 3, 8, 5)
                setup["late_distance_km"] = st.number_input("New order distance (km)", 1.0, 30.0, 6.0,
                                                              step=1.0)
                setup["late_target_min"] = st.number_input("New order target after arrival (min)", 5, 180, 40,
                                                             step=5)
                st.caption("The new customer's grid cell is generated at roughly this distance "
                           "from the rider when the order arrives.")

        step_head(2, "Choose a route planner")
        available_part_a = [name for name in PART_A_MODELS if name in policies]
        if available_part_a:
            primary = st.selectbox(
                "Route planner", available_part_a,
                index=available_part_a.index(validation_leader) if validation_leader in available_part_a else 0,
                format_func=label,
            )
            if validation_leader:
                st.caption(f"Best of these four on shared validation trips: {validation_leader}. "
                           "See Compare results for all four models.")
        else:
            primary = st.selectbox("Route planner", list(REFERENCE_METHODS), format_func=label)
            st.caption("The four trained AI models are unavailable. Showing reference planners only.")
        st.caption(METHODS[primary][2])
        if primary in selected_checkpoints:
            row = selected_checkpoints[primary]
            st.caption(f"Part A · 4,000 training episodes · checkpoint seed {int(row['seed'])} "
                       "selected using validation trips.")
        with st.expander("Compare on this trip"):
            compare_all = st.toggle("Compare all four AI models", value=False)
            include_ensemble = st.toggle("Add tuned D3QN team (separate experiment)", value=False) if "D3QN ensemble" in policies else False
            include_references = st.toggle("Add simple reference planners", value=False)
        chosen = list(dict.fromkeys(
            [primary]
            + ([name for name in PART_A_MODELS if name in policies] if compare_all else [])
            + (["D3QN ensemble"] if include_ensemble else [])
            + ([name for name in REFERENCE_METHODS if name in policies] if include_references else [])
        ))

page_hero(
    "Several deliveries · Reinforcement learning",
    "Plan several deliveries",
    "One rider serves 1 to 3 customers. Choose a ready-to-deliver trip or collect orders from up to three restaurants; "
    "the selected planner decides the customer route after pickup.",
    ["Choose orders", "Choose a route planner", "See the route and results"],
)
st.write("")

if load_error is not None:
    st.error(f"Could not load the multi-order models: {load_error}")
    st.info("Check `data/dataset_clean.csv` and the saved models in `d3qn/result_multi/`. "
            "The four Part A models are made by `python d3qn/ladder_multi.py --seeds 3`; "
            "the tuned D3QN team is made by `python d3qn/d3qn_multi.py --stage C`.")
    st.stop()

if not any(name in policies for name in (*PART_A_MODELS, "D3QN ensemble")):
    st.markdown(
        '<div class="note warm"><span class="note-icon">ℹ️</span><div><b>The trained AI models are not on this computer.</b> '
        "Only the reference methods are shown. Run <code>python d3qn/ladder_multi.py --seeds 3</code> "
        "to train the four Part A models.</div></div>",
        unsafe_allow_html=True,
    )
elif 0 < sum(name in policies for name in PART_A_MODELS) < len(PART_A_MODELS):
    st.info("The multi-delivery comparison is still training. Part A shows only models with "
            "saved checkpoints and validation results so far.")

tab_trip, tab_results, tab_learning = st.tabs([
    "🗺️  1 · Try a route",
    "📊  2 · Compare results",
    "🧠  3 · How the AI learns",
])

with tab_trip:
    env = envs[scen_name]
    if setup["mode"] == "custom":
        env = MultiDeliveryEnv(env.orders, max_km=env.max_km, dynamic=is_dynamic,
                               map_seed=123 if scen_name == "Unfamiliar traffic map" else 0,
                               hotspot_frac=setup["hotspot_frac"])
    try:
        runs = {name: cached_rollout(name, int(seed), setup, scen_name) for name in chosen}
    except ValueError as exc:
        st.error(str(exc))
        runs = {}
    if not runs:
        if not chosen:
            st.info("Choose a route planner in step 2 of the sidebar.")
    else:
        if setup["mode"] == "custom":
            st.caption("Your scenario is simulated on the same grid for every planner. "
                       "The results below are for this trip only.")
        ref = runs[primary]
        delivered_at = ref["delivered_at"]
        delivered = ref["info"].get("n_delivered", len(ref["events"]))
        total_orders = len(ref["dests"])
        elapsed = ref["info"].get("elapsed_min", 0.0)
        on_time = sum(t <= ref["deadlines"][i] for i, t in delivered_at.items())
        outcome = (f"**{label(primary)}** delivered {delivered}/{total_orders} orders "
                   f"in {elapsed:.1f} simulated minutes.")
        if delivered == total_orders and on_time == total_orders:
            st.success(outcome + " Every order was on time.")
        elif delivered == total_orders:
            st.warning(outcome + f" {on_time}/{total_orders} orders were on time.")
        else:
            st.warning(outcome + f" The trip ended early; {on_time}/{total_orders} orders were on time.")

        chips = [f"📦 {total_orders} customer{'s' if total_orders != 1 else ''}",
                 f"{TRAFFIC_ICONS[ref['traffic']]} {TRAFFIC[ref['traffic']]} traffic",
                 f"{WEATHER_ICONS[ref['weather']]} {WEATHER[ref['weather']]}"]
        if ref["pickup"]:
            stops_label = " → ".join(f"Restaurant {chr(65 + i)}"
                                     for i in range(len(ref["pickup"]["restaurants"])))
            chips.insert(0, f"🏪 {stops_label} → customers")
        if ref["new_order_step"]:
            chips.append(f"🆕 New order appears at step {ref['new_order_step']}")
        st.markdown('<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>",
                    unsafe_allow_html=True)

        st.markdown(
            '<div class="kpi-grid">'
            + html_kpi("⏱️", "Total trip time", f"{elapsed:.1f} min",
                       "Until the rider finished or the simulation stopped")
            + html_kpi("📦", "Orders delivered", f"{delivered}/{total_orders}",
                       "Customers reached on this trip", "good" if delivered == total_orders else "bad")
            + html_kpi("✅" if on_time == total_orders else "⚠️", "On time",
                       f"{on_time}/{total_orders}", "Customer delivery targets met",
                       "good" if on_time == total_orders else "bad")
            + html_kpi("🚦", "Traffic jams", str(ref["hot"]),
                       "Congested grid blocks entered")
            + "</div>",
            unsafe_allow_html=True,
        )
        if compare_all:
            best = max(runs, key=lambda name: runs[name]["reward"])
            st.caption(f"On this trip, {label(best)} earned the highest score "
                       f"({runs[best]['reward']:.1f} points).")
        if ref["pickup"] and len(ref["pickup"]["restaurants"]) > 1:
            st.info(
                f"Restaurant pickups take {ref['pickup']['minutes']:.1f} simulated minutes. "
                f"A simple fastest-time rule plans each pickup leg; {label(primary)} plans customer deliveries "
                "from the last restaurant. Total trip time, jam count, score and delivery targets include pickup travel. "
                "Waiting at restaurants is not modelled, and the AI was not retrained to choose pickups."
            )

        col_map, col_plan = st.columns([2.15, 1], gap="medium")
        with col_map:
            st.markdown("**Route on the street map**")
            try:
                locations = map_order_locations(file_versions([DATA_PATH])) if setup["mode"] == "dataset" else pd.DataFrame()
                map_html, map_caption = build_map(runs, primary, setup, locations)
                st.iframe(map_html, height=500)
                st.markdown(
                    '<div class="real-sim">'
                    '<span><span class="tag real">Real</span>Street-map background</span>'
                    '<span><span class="tag sim">Simulated</span>Grid route, pins, traffic and travel time</span>'
                    f'<span>ℹ️ {escape(map_caption)}</span></div>',
                    unsafe_allow_html=True,
                )
            except (ValueError, IndexError, KeyError, OSError) as exc:
                st.warning(f"Street-map view unavailable for this trip: {exc}")
            with st.expander("See the AI's 10×10 grid"):
                fig = draw(runs, env.n)
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Red blocks = traffic jams (slower). Blue stars = customers, orange star = "
                           "an order arriving mid-trip. Green dashed lines show restaurant pickups. "
                           "The model plans customer deliveries on this grid.")

        with col_plan:
            if ref["pickup"]:
                timeline = []
                restaurant_count = len(ref["pickup"]["restaurants"])
                for index, minute in enumerate(ref["pickup"]["arrivals"]):
                    customers = [str(i + 1) for i in range(ref["n_initial"])
                                 if min(i, restaurant_count - 1) == index]
                    detail = f"Order(s) for customer(s) {', '.join(customers)}"
                    if index == restaurant_count - 1:
                        detail += " · AI delivery route starts"
                    timeline.append((minute, index, "store", "🏪",
                                     f"Pick up at Restaurant {chr(65 + index)}", detail, ""))
            else:
                timeline = [(0.0, 0, "rider", "🛵", "Rider starts",
                             "Starting orders are already picked up", "")]
            if ref["new_order_time"] is not None:
                timeline.append((ref["new_order_time"], 1, "store", "📦", "New order arrives",
                                 f"Customer {ref['n_initial'] + 1} added during the trip", ""))
            for step, index in ref["events"]:
                arrival = delivered_at[index]
                target = ref["deadlines"][index]
                is_on_time = arrival <= target
                pill = '<span class="pill good">On time</span>' if is_on_time else '<span class="pill bad">Late</span>'
                timeline.append((arrival, 2, "home", "🏠", f"Deliver to customer {index + 1}",
                                 f"Target by {target:.0f} min · "
                                 f"{'delivery move' if ref['pickup'] else 'step'} {step}", pill))
            timeline.sort(key=lambda item: (item[0], item[1]))
            stops = []
            for minute, _, kind, icon, title, detail, pill in timeline:
                stops.append(
                    f'<div class="stop"><div class="stop-icon {kind}">{icon}</div><div class="stop-body">'
                    f'<div class="stop-row"><span class="stop-title">{title}{pill}</span>'
                    f'<span class="stop-time">{minute:.0f} min</span></div>'
                    f'<div class="stop-meta">{detail}</div></div></div>'
                )
            for index in range(total_orders):
                if index not in delivered_at:
                    stops.append(
                        '<div class="stop"><div class="stop-icon home">⚠️</div><div class="stop-body">'
                        f'<div class="stop-row"><span class="stop-title">Customer {index + 1} not reached'
                        '<span class="pill bad">Not delivered</span></span><span class="stop-time">—</span></div>'
                        f'<div class="stop-meta">Target by {ref["deadlines"][index]:.0f} min</div></div></div>'
                    )
            facts = [
                ("Planner", escape(label(primary))),
                ("Steps", str(ref["info"].get("steps", len(ref["trail"]) - 1)
                              + (ref["pickup"]["steps"] if ref["pickup"] else 0))),
                ("Score", f"{ref['reward']:.1f} points"),
            ]
            facts_html = "".join(
                f'<div class="fact"><span>{name}</span><span>{value}</span></div>'
                for name, value in facts
            )
            st.markdown(
                '<div class="panel"><div class="panel-title">Trip plan</div>'
                '<div class="panel-sub">Stops in order, with simulated minutes since the trip started</div>'
                f'<div class="stops">{"".join(stops)}</div>'
                f'<div class="facts">{facts_html}</div></div>',
                unsafe_allow_html=True,
            )

        with st.expander("Route details and planner scores", expanded=compare_all):
            rows = []
            for name, result in runs.items():
                info = result["info"]
                visit_order = " → ".join(f"#{i + 1}" for _, i in result["events"]) or "none"
                rows.append({"Planner": label(name),
                             "Type": "Part A AI" if name in PART_A_MODELS else
                                     "Part B AI" if name == "D3QN ensemble" else "Reference",
                             "Score": round(result["reward"], 1),
                             "Delivered": f"{info.get('n_delivered', len(result['events']))}/{len(result['dests'])}",
                             "Trip time (min)": round(info.get("elapsed_min", 0.0), 1),
                             "Visit order": visit_order,
                             "Late (min)": round(info.get("late_total", 0.0), 1),
                             "Jam blocks": result["hot"],
                             "Steps": info.get("steps", 0) + (result["pickup"]["steps"] if result["pickup"] else 0)})
            results = pd.DataFrame(rows)
            if compare_all or include_ensemble or include_references:
                for group in ("Part A AI", "Part B AI", "Reference"):
                    group_rows = results[results["Type"] == group].drop(columns="Type")
                    if not group_rows.empty:
                        st.markdown(f"**{group}**")
                        st.dataframe(group_rows.set_index("Planner"), width="stretch")
            else:
                st.dataframe(results.drop(columns="Type").set_index("Planner"), width="stretch")
            st.caption("Score uses this multi-order simulator's reward rules. Visit order is the sequence of "
                       "customers reached; late minutes and jam blocks are lower when the route avoids delays. "
                       "The perfect-knowledge planner sees the full traffic map as a best-case reference. "
                       + ("This demo includes the same fixed pickup route for every planner; "
                          "saved test averages below do not include pickups."
                          if ref["pickup"] and ref["pickup"]["steps"] else ""))

PCT_FORMAT = {"Trips completed (%)": "{:.1f}%", "Orders on time (%)": "{:.1f}%",
              "Avg completed trip (min)": "{:.1f}", "Avg delivery steps": "{:.1f}"}
SITUATION_NAMES = {"normal test": "Normal trip", "new order mid-trip": "New order mid-trip",
                   "unseen hotspot map": "Unfamiliar traffic map"}
RESULT_STEPS = ("1 · Pick a design", "2 · Tune", "3 · Voting team")


def show_design_step():
    """Step 1 (Part A): four DQN-family models with equal settings, compared on validation trips."""
    st.caption("Four DQN-family designs were trained with the same settings and compared on the same "
               "**validation** trips. This step only chooses which designs are worth tuning.")
    comparison_path = RESULT_DIR / "ladder_default_runs.csv"
    if not comparison_path.exists():
        st.info("The four-model validation results have not been saved yet.")
        return
    comparison = read_csv(comparison_path)
    comparison = comparison[comparison["variant"].isin(PART_A_MODELS)]
    if comparison.empty:
        st.info("No saved results for the four-model validation comparison were found.")
        return
    metrics = (comparison.groupby("variant").agg(
        Seeds=("seed", "nunique"), Delivered=("success_rate", "mean"),
        On_time=("on_time_order_rate", "mean"),
        Time_min=("avg_trip_time_min", "mean"), Steps=("avg_steps", "mean"),
    ).reindex(PART_A_MODELS).dropna(how="all"))
    if validation_leader:
        note = f"Most promising design on validation: **{validation_leader}**."
        if {"Dueling DQN", "D3QN"} <= set(metrics.index):
            duel, d3qn = metrics.loc["Dueling DQN"], metrics.loc["D3QN"]
            note += (f" Dueling DQN and D3QN were very close ({duel['On_time'] * 100:.1f}% vs "
                     f"{d3qn['On_time'] * 100:.1f}% of orders on time), so both go on to step 2.")
        st.success(note)
    table = pd.DataFrame({
        "Model": metrics.index,
        "Trips completed (%)": metrics["Delivered"].to_numpy() * 100,
        "Orders on time (%)": metrics["On_time"].to_numpy() * 100,
        "Avg completed trip (min)": metrics["Time_min"].to_numpy(),
        "Avg delivery steps": metrics["Steps"].to_numpy(),
    })
    for col, field in zip(st.columns(2, gap="medium"), ("Trips completed (%)", "Orders on time (%)")):
        with col:
            st.caption(field)
            base = alt.Chart(table).encode(
                y=alt.Y("Model:N", sort=list(PART_A_MODELS), title=None,
                        axis=alt.Axis(labelLimit=145, labelFontSize=11)),
                x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 120]),
                        axis=alt.Axis(values=list(range(0, 101, 20)))),
                tooltip=["Model", alt.Tooltip(f"{field}:Q", format=".1f")],
            )
            # The validation leader is drawn in the brand colour; the others in grey.
            bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                color=alt.condition(alt.datum.Model == (validation_leader or ""),
                                    alt.value("#EA580C"), alt.value("#CBD5E1")))
            labels = base.mark_text(align="left", dx=4, fontSize=11).encode(
                text=alt.Text(f"{field}:Q", format=".1f"))
            st.altair_chart((bars + labels).properties(height=185), width="stretch")
    with st.expander("See the exact numbers"):
        st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")
        st.caption("**Trips completed:** every customer reached before the move limit. **Orders on time:** "
                   "each customer compared with a simulated target based on recorded delivery duration. "
                   "Trip time counts completed trips only; steps are delivery moves after pickup.")


def show_tuning_step():
    """Step 2 (Part B): tuned Dueling DQN versus tuned D3QN on the same held-out test trips."""
    st.caption("The two closest designs from step 1 were tuned and then tested on the same held-out "
               "**test** trips in three situations (5 training seeds, 500 trips each).")
    tuned_path = RESULT_DIR / "dueling_part_b" / "part_b_single_model_comparison.csv"
    if not tuned_path.exists():
        st.info("No saved tuned Dueling-versus-D3QN test comparison was found.")
        return
    tuned_models = ("Dueling DQN (tuned)", "D3QN (tuned)")
    situations = tuple(SITUATION_NAMES)
    tuned = read_csv(tuned_path)
    tuned = tuned[tuned["model"].isin(tuned_models) & tuned["scenario"].isin(situations)].copy()
    if not all(set(tuned_models) <= set(tuned.loc[tuned["scenario"] == s, "model"]) for s in situations):
        st.info("The saved tuned comparison is incomplete for one or more situations.")
        return
    by_model = tuned.set_index(["scenario", "model"])
    gains = [(by_model.loc[(s, "D3QN (tuned)"), "on_time_order_rate"]
              - by_model.loc[(s, "Dueling DQN (tuned)"), "on_time_order_rate"]) * 100 for s in situations]
    st.success("Tuned **D3QN** got slightly more orders on time than tuned Dueling DQN in all three "
               f"situations (+{gains[0]:.1f}, +{gains[1]:.1f} and +{gains[2]:.1f} percentage points), "
               "so step 3 compares five-model teams of both designs. The gaps are small.")
    chart = tuned[["scenario", "model", "on_time_order_rate"]].copy()
    chart["Situation"] = chart["scenario"].map(SITUATION_NAMES)
    chart["Orders on time (%)"] = chart["on_time_order_rate"] * 100
    st.altair_chart(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", title=None, sort=list(tuned_models), axis=alt.Axis(labelLimit=220)),
        x=alt.X("Orders on time (%):Q", title="Orders on time (%)"),
        color=alt.Color("model:N", title=None, sort=list(tuned_models),
                        scale=alt.Scale(range=["#CBD5E1", "#EA580C"]), legend=None),
        row=alt.Row("Situation:N", title=None, sort=[SITUATION_NAMES[s] for s in situations],
                    header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=["Situation", "model", alt.Tooltip("Orders on time (%):Q", format=".1f")],
    ).properties(height=48), width="stretch")
    with st.expander("See the exact numbers"):
        table = tuned[["scenario", "model", "success_rate", "on_time_order_rate", "avg_trip_time_min"]].copy()
        table.columns = ["Situation", "Model", "Trips completed (%)", "Orders on time (%)",
                         "Avg completed trip (min)"]
        table["Situation"] = table["Situation"].map(SITUATION_NAMES)
        table["Trips completed (%)"] *= 100
        table["Orders on time (%)"] *= 100
        st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")


def show_team_step(team):
    """Step 3 (Part B ensemble): compare two five-model voting teams."""
    st.caption("Five tuned models of each design vote on every move for one rider. Both teams were "
               "tested on the same 500 trips in each situation, next to two non-AI references. "
               "All trips start after pickup.")
    if team is None:
        st.info("No saved matched voting-team comparison was found.")
        return
    keep = {"Dueling DQN voting team": "Dueling DQN voting team",
            "D3QN voting team": "D3QN voting team",
            "Greedy": "Nearest customer first (Greedy)",
            "Planner": "Perfect-knowledge planner (Dijkstra)"}
    chart = team[team["model"].isin(keep)].copy()
    chart["Planner"] = chart["model"].map(keep)
    chart["Situation"] = chart["scenario"].map(SITUATION_NAMES)
    chart["Orders on time (%)"] = chart["on_time_order_rate"] * 100
    order = list(keep.values())
    st.altair_chart(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Planner:N", title=None, sort=order, axis=alt.Axis(labelLimit=260)),
        x=alt.X("Orders on time (%):Q", title="Orders on time (%)"),
        color=alt.Color("Planner:N", sort=order, legend=None,
                        scale=alt.Scale(range=["#2563EB", "#EA580C", "#CBD5E1", "#64748B"])),
        row=alt.Row("Situation:N", title=None, sort=list(SITUATION_NAMES.values()),
                    header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=["Situation", "Planner", alt.Tooltip("Orders on time (%):Q", format=".1f")],
    ).properties(height=88), width="stretch")
    st.caption("The perfect-knowledge planner sees the whole traffic map in advance, so it is a best-case "
               "reference. The AI rider only sees nearby traffic.")
    with st.expander("See the exact numbers"):
        table = chart[["Situation", "Planner", "success_rate", "Orders on time (%)", "avg_trip_time_min"]].copy()
        table.columns = ["Situation", "Planner", "Trips completed (%)", "Orders on time (%)",
                         "Avg completed trip (min)"]
        table["Trips completed (%)"] *= 100
        st.dataframe(table.style.format(PCT_FORMAT), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------
# TAB 2: COMPARE RESULTS  (answer first, then one experiment at a time)
# ------------------------------------------------------------------------------
with tab_results:
    section_title("Which AI plans several deliveries best?",
                  "Saved experiments. Changing the trip on the left only changes the example routes below.")
    team_path = RESULT_DIR / "voting_teams_500_summary.csv"
    reference_path = RESULT_DIR / "ensemble_summary.csv"
    if team_path.exists() and reference_path.exists():
        team = pd.concat([
            read_csv(team_path),
            read_csv(reference_path).query("model in ['Greedy', 'Planner']"),
        ], ignore_index=True)
    else:
        team = None
    normal = team[team["scenario"] == "normal test"].set_index("model") if team is not None else None
    if normal is not None and {"Dueling DQN voting team", "D3QN voting team", "Greedy", "Planner"} <= set(normal.index):
        dueling, d3qn, greedy, planner = (normal.loc[name] for name in
                                           ("Dueling DQN voting team", "D3QN voting team", "Greedy", "Planner"))
        answer_card(
            "Answer",
            "Voting teams tied on normal trips",
            f"On 500 shared normal test trips, the Dueling DQN voting team got "
            f"{dueling['on_time_order_rate'] * 100:.1f}% of orders on time and the D3QN voting team "
            f"got {d3qn['on_time_order_rate'] * 100:.1f}%. They completed "
            f"{dueling['success_rate'] * 100:.0f}% and {d3qn['success_rate'] * 100:.0f}% of trips, "
            "respectively. D3QN was slightly ahead on the two harder "
            f"situations shown below. The normal-trip references got "
            f"{greedy['on_time_order_rate'] * 100:.1f}% (Greedy) and "
            f"{planner['on_time_order_rate'] * 100:.1f}% (full-map Dijkstra). "
            "These small gaps do not prove one voting team is always better.",
        )
    learn_steps([
        ("Pick a design", "Four DQN-family models with equal settings; validation shows which are worth tuning."),
        ("Tune", "The two closest designs get tuned settings and are tested on held-out trips."),
        ("Voting team", "The two tuned designs each form a five-model team and face the same test trips."),
    ])
    step = st.segmented_control("Show the evidence for", RESULT_STEPS, default=RESULT_STEPS[0],
                                key="multi_results_step") or RESULT_STEPS[0]
    if step == RESULT_STEPS[0]:
        show_design_step()
    elif step == RESULT_STEPS[1]:
        show_tuning_step()
    else:
        show_team_step(team)

    # ---- The four designs on the trip chosen in the sidebar ----
    section_title("Try the models on your trip",
                  "Same customers, restaurants, traffic and weather for every model. "
                  "One trip does not decide the winner; the results above do.")
    with st.expander("Show the example routes", expanded=False):
        available_models = [name for name in PART_A_MODELS if name in policies]
        if available_models:
            example_runs = {}
            for name in available_models:
                try:
                    example_runs[name] = runs.get(name) or cached_rollout(name, int(seed), setup, scen_name)
                except ValueError as exc:
                    st.warning(f"{name} could not run on this example: {exc}")
            cols = st.columns(min(4, len(available_models)), gap="small")
            for index, name in enumerate(available_models):
                if name not in example_runs:
                    continue
                result = example_runs[name]
                with cols[index % len(cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{label(name)}**")
                        fig = draw({name: result}, env.n, size=(3.2, 3.5))
                        st.pyplot(fig, width="stretch")
                        plt.close(fig)
                        st.caption(f"{result['info'].get('n_delivered', len(result['events']))}/"
                                   f"{len(result['dests'])} delivered · "
                                   f"{result['info'].get('elapsed_min', 0):.1f} min · "
                                   f"{result['info'].get('steps', 0)} delivery steps")
        else:
            st.info("No saved DQN-family models are available for an example route.")
        if st.toggle("Also show the two non-AI reference routes", value=False):
            reference_cols = st.columns(2)
            for index, name in enumerate(REFERENCE_METHODS):
                if name not in policies:
                    continue
                result = runs.get(name) or cached_rollout(name, int(seed), setup, scen_name)
                with reference_cols[index]:
                    with st.container(border=True):
                        st.markdown(f"**{label(name)}**")
                        fig = draw({name: result}, env.n, size=(3.2, 3.5))
                        st.pyplot(fig, width="stretch")
                        plt.close(fig)
                        st.caption(f"{result['info'].get('n_delivered', len(result['events']))}/"
                                   f"{len(result['dests'])} delivered · "
                                   f"{result['info'].get('elapsed_min', 0):.1f} min")
            st.caption("Nearest customer first is a Greedy rule. The perfect-knowledge planner uses full-map "
                       "Dijkstra search and checks customer order. Neither is an AI model.")

    # ---- Trust and limitations, kept together and closed by default ----
    with st.expander("How reliable are these results?"):
        st.markdown(
            "- **Step 1** uses 5 training seeds, 4,000 training episodes per seed and 500 shared "
            "**validation** trips per seed. It chooses designs; it is not a final test ranking.\n"
            "- **Step 2** uses 5 seeds and 500 held-out **test** trips per seed in each situation.\n"
            "- **Step 3** compares two five-model teams on the same 500 test trips in each situation. "
            "A separate D3QN-only 2,000-trip study is in Data & experiments.\n"
            "- Orders are split 70/15/15 into training, validation and test. On-time rate counts each "
            "order against a simulated target based on recorded delivery duration, not a real-world "
            "guarantee.\n"
            "- Multi-restaurant pickup routes are an **extension demo (not learned by the AI)**: a fixed "
            "shortest-path routine handles restaurant-to-restaurant pickup legs before the AI takes over; "
            "all saved evaluations begin after pickup. All results are simulated, not real road times.")
    st.page_link("pages/3_Data_and_Experiments.py",
                 label="See detailed several-delivery experiments", icon="🔬")

# ------------------------------------------------------------------------------
# TAB 3: HOW THE AI LEARNS
# ------------------------------------------------------------------------------
with tab_learning:
    section_title("How the AI learns",
                  "Watch a saved model serve the orders or custom trip you selected in the sidebar.")
    st.markdown("### How learning works")
    learn_steps([
        ("Explore", "The rider starts with random moves and visits customers in a random order."),
        ("Get feedback", "Each delivered order earns +50; late minutes, jams and slow moves cost points."),
        ("Improve", "Over 4,000 practice trips it learns which customer to visit first and which blocks to avoid."),
    ])
    st.markdown("### Watch a saved model")
    st.caption("The saved model decides the customer route on your selected trip. Restaurant pickups, when "
               "chosen, use the same separate reference route shown in Try a route. Changing the trip does "
               "not retrain the model.")
    replay_models = [name for name in PART_A_MODELS if name in selected_checkpoints]
    if replay_models:
        model_col, stage_col = st.columns([1, 2], gap="medium")
        with model_col:
            watch_model = st.selectbox("Model", replay_models, key="multi_learning_model",
                                       index=replay_models.index(validation_leader)
                                       if validation_leader in replay_models else 0)
        selected = selected_checkpoints[watch_model]
        checkpoint_path = Path(selected["path"])
        completed_episodes = None
        try:
            completed_episodes = checkpoint_episodes(str(checkpoint_path), file_versions([checkpoint_path]))
            checkpoint_stage = {"label": "Final saved checkpoint", "episode": completed_episodes,
                                "training_seed": int(selected["seed"])}
            with stage_col:
                st.selectbox("Available training stage",
                             [f"Final saved checkpoint · {completed_episodes:,} episodes"],
                             key=f"multi_learning_stage_{watch_model}")
            watched = cached_rollout(watch_model, int(seed), setup, scen_name)
            st.iframe(multi_animation_html(watch_model, checkpoint_stage, watched), height=480)
            if watched["pickup"] and watched["pickup"]["steps"]:
                st.caption("The green pickup route was planned by the reference rule before the AI took "
                           "over. Step count, simulated time and cumulative reward include that pickup.")
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.warning(f"This saved model could not be replayed: {exc}")
    else:
        st.info("No saved multi-delivery model with validation results is available to replay.")

    st.markdown("### Training progress")
    learning_curve = RESULT_DIR / "stageA_learning_curves.png"
    st.info("Training reward and delivery success were not recorded for the four selected final "
            "checkpoints, so their learning curves cannot be shown here.")
    if learning_curve.exists():
        with st.expander("See a separate design-run reward curve"):
            st.image(str(learning_curve), caption="Recorded average reward from a different design run",
                     width="stretch")
            st.caption("This curve is not from the four selected model files above. It cannot mark "
                       "their best checkpoint episode. Per-trip evaluation CSVs are validation "
                       "results, not training-progress records.")

    st.markdown("### What was saved")
    st.info("These four models have final weights only. One final model per algorithm was selected "
            "among training seeds using validation trip completion, then on-time orders, trip time and "
            "reward. There is no saved earlier or separate best-episode checkpoint to replay.")
    if replay_models:
        st.caption(f"{watch_model}: validation-selected seed {int(selected['seed'])}; final checkpoint "
                   f"after {completed_episodes:,} completed training episodes."
                   if completed_episodes is not None else
                   f"{watch_model}: validation-selected seed {int(selected['seed'])}.")
    with st.expander("What would be needed for earlier training stages?"):
        st.write("Save model weights and validation results at chosen episode milestones during training, "
                 "and record delivery success beside reward for every training episode. Then the "
                 "earlier stages and a success curve can be shown without inventing results.")

    st.markdown("### More details")
    col_one, col_data = st.columns(2)
    with col_one:
        st.page_link("app.py", label="See one-delivery learning stages", icon="🛵")
    with col_data:
        st.page_link("pages/3_Data_and_Experiments.py",
                     label="See tuning, test results and difficult cases", icon="🔬")
