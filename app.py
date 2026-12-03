"""
Food Delivery Route Dispatch & Analysis

Streamlit dashboard for evaluating reinforcement learning route optimization models
(Tabular Q-Learning, Deep Q-Network, Dueling Double DQN, and Ensemble) on
real-world Zomato delivery orders with multi-order VRP batching and 45-minute SLA tracking.

Run from project root:
    streamlit run app.py
"""
from itertools import permutations
from pathlib import Path
import json
import re
import time
import urllib.request
import altair as alt
import folium
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import streamlit as st
from env import DeliveryEnv, TRAFFIC_MAP, WEATHER_MAP, haversine_km, load_orders
from shared import split_orders
from ui_shared import (answer_card, apply_theme, html_kpi, learn_steps, page_hero,
                       sidebar_header, step_head)
from shared import split_orders, split_orders_single_3way
from ui_shared import apply_theme, html_kpi, page_hero, route_tabs, sidebar_header, step_head
from evaluate import (
    greedy_policy,
    make_cross_algorithm_ensemble,
    planner_policy,
    random_policy,
)

try:
    import torch
    from dqn.dqn_v1 import QNetwork as QNetV1, dqn_policy as dqn_policy_v1
    from dqn.dqn_v2 import QNetwork as QNetV2, dqn_policy as dqn_policy_v2
    from dqn.dqn_v3 import OBS_DIM_V3, dqn_policy_v3
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    QNetV1 = dqn_policy_v1 = QNetV2 = dqn_policy_v2 = OBS_DIM_V3 = dqn_policy_v3 = None
    TORCH_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
QL_RESULT_DIR = BASE_DIR / "q_learning" / "result"
DQN_RESULT_DIR = BASE_DIR / "dqn" / "result"
D3QN_RESULT_DIR = BASE_DIR / "d3qn" / "result"

SLA_LIMIT_MIN = 45.0  # Maximum allowed minutes from order pickup to customer drop-off

CITY_PREFIX_MAP = {
    "MUM": "Mumbai",
    "BANG": "Bangalore",
    "PUNE": "Pune",
    "HYD": "Hyderabad",
    "KOL": "Kolkata",
    "CHEN": "Chennai",
    "JAI": "Jaipur",
    "COIMB": "Coimbatore",
    "IND": "Indore",
    "KOC": "Kochi",
    "LUDH": "Ludhiana",
    "DEH": "Dehradun",
    "MYS": "Mysore",
    "AGR": "Agra",
    "ALH": "Allahabad",
    "AURG": "Aurangabad",
    "BHP": "Bhopal",
    "GOA": "Goa",
    "KNPR": "Kanpur",
    "KNP": "Kanpur",
    "RANCHI": "Ranchi",
    "SUR": "Surat",
    "VAD": "Vadodara",
}

TRAFFIC_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER_LABELS = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
ACTION_LABELS = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}

ROUTE_STYLES = {
    "Direct Route (Baseline)": {"color": "#A21CAF", "weight": 5.5, "dash": "10, 7"},
    "Random Baseline": {"color": "#94A3B8", "weight": 2, "dash": "4, 6"},
    "Shortest-Time Planner (Dijkstra)": {"color": "#475569", "weight": 3, "dash": "4, 4"},
    "Double DQN": {"color": "#0E7490", "weight": 4, "dash": "7, 3"},
    "Dueling DQN": {"color": "#7C3AED", "weight": 4, "dash": None},
    "Dueling Double DQN (D3QN)": {"color": "#2563EB", "weight": 4, "dash": None},
    "Deep Q-Network (DQN)": {"color": "#0891B2", "weight": 4, "dash": None},
    "Tabular Q-Learning": {"color": "#4F46E5", "weight": 4, "dash": None},
    "Ensemble (QL + DQN + D3QN)": {"color": "#0F766E", "weight": 4, "dash": None},
}

MODEL_INFO = {
    "Double DQN": ("Double DQN", "A tuned DQN variant that uses separate networks to select and evaluate actions (no dueling streams)."),
    "Dueling DQN": ("Dueling DQN", "Learns separate state-value and action-advantage estimates. Uses the saved Part A checkpoint."),
    "Dueling Double DQN (D3QN)": ("Dueling Double DQN (D3QN)", "Adds a dueling network to Double DQN for route decisions around traffic hotspots."),
    "Deep Q-Network (DQN)": ("Deep Q-Network", "Learns which way to move using the destination and nearby traffic."),
    "Tabular Q-Learning": ("Q-Learning", "A fast lookup table learned from thousands of trips."),
    "Ensemble (QL + DQN + D3QN)": ("Ensemble (Q-Learning + DQN + D3QN)", "Combines the votes of Q-Learning, DQN and D3QN."),
    "Direct Route (Baseline)": ("Direct route", "Heads straight for the customer and ignores traffic."),
    "Shortest-Time Planner (Dijkstra)": ("Fastest-time planner (full map)", "Classic map search that sees all traffic in advance."),
    "Random Baseline": ("Random moves", "Moves randomly. Used as a sanity check."),
}


def model_label(name: str) -> str:
    return MODEL_INFO.get(name, (name, ""))[0]


def model_desc(name: str) -> str:
    return MODEL_INFO.get(name, ("", ""))[1]


st.set_page_config(
    page_title="Food Delivery Route Planner",
    page_icon="🛵",
    layout="wide",
)

apply_theme()


def bar_chart(df: pd.DataFrame, value_col: str, color: str, fmt: str, ascending: bool):
    order = df.sort_values(value_col, ascending=ascending)["Model"].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12, ticks=False, domain=False)),
        x=alt.X(f"{value_col}:Q", title=None,
                scale=alt.Scale(domain=[0, float(df[value_col].max()) * 1.12 or 1], nice=False), axis=alt.Axis(grid=True, labelFontSize=11, domain=False, ticks=False)),
        tooltip=["Model", alt.Tooltip(f"{value_col}:Q", format=fmt)],
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=4, size=18)
    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#374151").encode(
        text=alt.Text(f"{value_col}:Q", format=fmt)
    )
    return (bars + labels).properties(height=max(160, 34 * len(df))).configure_view(stroke=None)


def section(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="section-title">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def style_sla_status(val: str) -> str:
    """Pandas Styler callback to color-code SLA Status cells."""
    if str(val).startswith("Compliant"):
        return "color: #15803D; background-color: #DCFCE7; font-weight: 600;"
    if str(val).startswith("Breached") or str(val).startswith("Timeout"):
        return "color: #B91C1C; background-color: #FEE2E2; font-weight: 600;"
    return "color: #334155;"


def extract_city_name(delivery_person_id: str) -> str:
    m = re.match(r"^([A-Z]+?)RES", str(delivery_person_id).strip())
    if m:
        prefix = m.group(1)
        return CITY_PREFIX_MAP.get(prefix, prefix.title())
    return "Urban"


def parse_order_minutes(time_str: str) -> int:
    parts = str(time_str).strip().split(":")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]) * 60 + int(parts[1])
    return 19 * 60 + 30


def load_orders_with_metadata(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for c in df.select_dtypes(include=["object", "str"]).columns:
        df[c] = df[c].astype(str).str.strip()

    df["traffic"] = df["Road_traffic_density"].map(TRAFFIC_MAP)
    df["weather"] = df["Weather_conditions"].str.split().str[-1].map(WEATHER_MAP)
    df["multi"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce")
    tt_col = next(c for c in df.columns if c.lower().replace(" ", "").startswith("time_taken"))
    df["time_taken"] = pd.to_numeric(df[tt_col].astype(str).str.extract(r"(\d+)")[0])
    coords = [
        "Restaurant_latitude",
        "Restaurant_longitude",
        "Delivery_location_latitude",
        "Delivery_location_longitude",
    ]
    for c in coords:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["distance_km"] = haversine_km(df[coords[0]], df[coords[1]], df[coords[2]], df[coords[3]])
    df = df.dropna(subset=["traffic", "weather", "multi", "time_taken", "distance_km"])
    df = df[(df[coords].abs() > 1).all(axis=1)]
    df = df[df["distance_km"] < 50]
    df["city_name"] = df["Delivery_person_ID"].apply(extract_city_name)
    df["order_min"] = df["Time_Orderd"].apply(parse_order_minutes)
    return df.reset_index(drop=True)


@st.cache_resource
def load_system_resources():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset missing at {DATA_PATH}. Run `python clean_data.py` first.")

    orders = load_orders(DATA_PATH)
    train_orders, _, test_orders, _ = split_orders_single_3way(orders)

    full_df = load_orders_with_metadata(DATA_PATH)
    _, test_meta = split_orders(full_df)

    catalog_rows = []
    for seed in range(500):
        rng = np.random.default_rng(seed)
        row_idx = int(rng.integers(len(test_meta)))
        row = test_meta.iloc[row_idx]
        catalog_rows.append({
            "seed": seed,
            "order_id": str(row.get("ID", f"ORD-{seed:03d}")),
            "city": str(row.get("city_name", "Urban")),
            "area_type": str(row.get("City", "Metropolitan")),
            "traffic_code": int(row["traffic"]),
            "traffic_label": TRAFFIC_LABELS.get(int(row["traffic"]), "Medium"),
            "weather_code": int(row["weather"]),
            "weather_label": WEATHER_LABELS.get(int(row["weather"]), "Clear"),
            "multi_count": max(1, int(row["multi"]) if int(row["multi"]) > 0 else 1),
            "raw_multi": int(row["multi"]),
            "order_type": str(row.get("Type_of_order", "Meal")).strip(),
            "vehicle_type": str(row.get("Type_of_vehicle", "motorcycle")).strip().title(),
            "rider_rating": float(row.get("Delivery_person_Ratings", 4.6)),
            "distance_km": round(float(row["distance_km"]), 2),
            "sla_min": float(row["time_taken"]),
            "rest_lat": float(row["Restaurant_latitude"]),
            "rest_lon": float(row["Restaurant_longitude"]),
            "cust_lat": float(row["Delivery_location_latitude"]),
            "cust_lon": float(row["Delivery_location_longitude"]),
            "time_ordered": str(row.get("Time_Orderd", "19:30")),
            "order_min": int(row.get("order_min", 1170)),
        })
    catalog_df = pd.DataFrame(catalog_rows)

    policies = {}

    ql_agent = None
    ql_ckpt = QL_RESULT_DIR / "ql_model_best.pkl"
    if ql_ckpt.exists():
        try:
            from q_learning.q_learning_pipeline import TabularQLearningAgent, make_ql_policy
            ql_agent = TabularQLearningAgent.load(ql_ckpt)
        except Exception:
            pass

    m1, m2, m3, tuned_ddqn = None, None, None, None
    d3qn_net = None
    if TORCH_AVAILABLE and torch is not None:
        p1 = DQN_RESULT_DIR / "dqn_model_v1.pt"
        if p1.exists() and QNetV1 is not None:
            m1 = QNetV1()
            m1.load_state_dict(torch.load(p1, map_location="cpu", weights_only=True))
            m1.eval()

        p2 = DQN_RESULT_DIR / "dqn_model_v2.pt"
        if p2.exists() and QNetV2 is not None:
            m2 = QNetV2()
            m2.load_state_dict(torch.load(p2, map_location="cpu", weights_only=True))
            m2.eval()

        p3 = DQN_RESULT_DIR / "dqn_model_v3.pt"
        if p3.exists() and QNetV2 is not None:
            m3 = QNetV2(obs_dim=OBS_DIM_V3)
            m3.load_state_dict(torch.load(p3, map_location="cpu", weights_only=True))
            m3.eval()

        tuned_path = DQN_RESULT_DIR / "dqn_model_tuned.pt"
        if tuned_path.exists() and QNetV2 is not None:
            try:
                tuned_ckpt = torch.load(tuned_path, map_location="cpu", weights_only=True)
                if tuned_ckpt.get("config", {}).get("double_dqn") is True:
                    tuned_ddqn = QNetV2(obs_dim=OBS_DIM_V3, hidden=tuned_ckpt.get("hidden", 128))
                    tuned_ddqn.load_state_dict(tuned_ckpt["state_dict"])
                    tuned_ddqn.eval()
            except (OSError, RuntimeError, KeyError, TypeError, ValueError):
                tuned_ddqn = None

        d3qn_ckpt = D3QN_RESULT_DIR / "d3qn_model_best.pt"
        if d3qn_ckpt.exists():
            try:
                from d3qn.d3qn_pipeline import load_best_d3qn, make_d3qn_policy
                d3qn_net = load_best_d3qn(d3qn_ckpt)
            except Exception:
                pass

    # Standard DQN and its tuned Double DQN extension use the same state/policy
    # at inference; the latter differs in how it was trained.
    if m3 is not None:
        policies["Deep Q-Network (DQN)"] = dqn_policy_v3(m3)
    elif m2 is not None:
        policies["Deep Q-Network (DQN)"] = dqn_policy_v2(m2)
    elif m1 is not None:
        policies["Deep Q-Network (DQN)"] = dqn_policy_v1(m1)
    if tuned_ddqn is not None:
        policies["Double DQN"] = dqn_policy_v3(tuned_ddqn)
    if d3qn_net is not None:
        try:
            from d3qn.d3qn_pipeline import make_d3qn_policy
            policies["Dueling Double DQN (D3QN)"] = make_d3qn_policy(d3qn_net)
        except Exception:
            policies["Dueling Double DQN (D3QN)"] = dqn_policy_v3(d3qn_net)
    if TORCH_AVAILABLE:
        from compare.learning_view import catalog as comparison_catalog, load_policy

        comparison = comparison_catalog()
        dueling_stages = (comparison or {}).get("models", {}).get("Dueling DQN", {}).get("stages", [])
        best_stage = next((stage for stage in dueling_stages if stage.get("kind") == "best"), None)
        if best_stage and (BASE_DIR / "compare" / "checkpoints" / best_stage["file"]).is_file():
            policies["Dueling DQN"] = load_policy("Dueling DQN", best_stage)
    if ql_agent is not None:
        from q_learning.q_learning_pipeline import make_ql_policy
        policies["Tabular Q-Learning"] = make_ql_policy(ql_agent)
    if ql_agent is not None and m2 is not None and m3 is not None and d3qn_net is not None:
        policies["Ensemble (QL + DQN + D3QN)"] = make_cross_algorithm_ensemble(
            ql_agent, m2, m3, d3qn_net
        )

    policies["Direct Route (Baseline)"] = greedy_policy
    policies["Shortest-Time Planner (Dijkstra)"] = planner_policy
    policies["Random Baseline"] = random_policy

    return train_orders, test_orders, test_meta, catalog_df, policies


def simulate_single_episode(policy_fn, test_orders, seed: int, custom_cfg=None, train_max_km=None):
    hotspot_frac = custom_cfg["hotspot_frac"] if custom_cfg else 0.15
    if train_max_km is None and "train_orders" in globals():
        train_max_km = float(train_orders["distance_km"].quantile(0.95))
    env = DeliveryEnv(test_orders, hotspot_frac=hotspot_frac, max_km=train_max_km)
    env.reset(seed=seed)

    if custom_cfg and custom_cfg.get("use_custom"):
        env.traffic = custom_cfg["traffic"]
        env.weather = custom_cfg["weather"]
        env.pos = custom_cfg["start"]
        env.dest = custom_cfg["dest"]
        env.steps = 0
        env.elapsed_min = 0.0

    start_pos, dest_pos = env.pos, env.dest
    manhattan_dist = abs(start_pos[0] - dest_pos[0]) + abs(start_pos[1] - dest_pos[1])
    path = [env.pos]
    actions_taken = []
    total_reward = 0.0
    hotspot_hits = 0
    done = False
    info = {"delivered": False, "steps": 0, "elapsed_min": 0.0}

    while not done:
        a = int(policy_fn(env))
        actions_taken.append(ACTION_LABELS.get(a, str(a)))
        _, r, term, trunc, info = env.step(a)
        total_reward += r
        path.append(env.pos)
        if env.hotspots[env.pos]:
            hotspot_hits += 1
        done = term or trunc

    on_time = info["delivered"] and (info["elapsed_min"] <= env.benchmark_min)
    sla_compliant = info["delivered"] and (info["elapsed_min"] <= SLA_LIMIT_MIN)
    eff = (manhattan_dist / max(1, info["steps"])) * 100.0 if info["delivered"] else 0.0

    return {
        "env": env,
        "start": start_pos,
        "dest": dest_pos,
        "path": path,
        "actions": actions_taken,
        "reward": round(total_reward, 2),
        "steps": info["steps"],
        "efficiency_pct": round(min(100.0, eff), 1),
        "minutes": round(info["elapsed_min"], 1),
        "benchmark_min": round(env.benchmark_min, 1),
        "delivered": info["delivered"],
        "on_time": on_time,
        "sla_compliant": sla_compliant,
        "hotspot_hits": hotspot_hits,
    }


def build_real_order_batch(
    primary_order: dict,
    test_meta: pd.DataFrame,
    n_deliveries: int,
    diff_restaurants: bool,
    primary_sim: dict,
    policy_fn,
    test_orders: pd.DataFrame,
    include_pickup_leg: bool = True,
    radius_km: float = 2.5,
    custom_cfg: dict = None,
):
    """Group nearby dataset orders, or illustrative stops for a custom trip,
    then estimate the drop-off sequence under the 45-minute target."""
    letters = ["A", "B", "C"]
    batch_orders = [
        {
            "tag": "A",
            "order_id": primary_order["order_id"],
            "order_type": primary_order["order_type"],
            "rest_lat": float(primary_order["rest_lat"]),
            "rest_lon": float(primary_order["rest_lon"]),
            "cust_lat": float(primary_order["cust_lat"]),
            "cust_lon": float(primary_order["cust_lon"]),
            "sla_min": float(primary_order["sla_min"]),
            "leg_minutes": float(primary_sim["minutes"]),
        }
    ]

    if n_deliveries > 1:
        city_df = (test_meta[
            (test_meta["city_name"] == primary_order["city"])
            & (test_meta["ID"] != primary_order["order_id"])
        ].copy() if not custom_cfg else pd.DataFrame())

        if not city_df.empty:
            city_df["rest_dist_km"] = haversine_km(
                primary_order["rest_lat"],
                primary_order["rest_lon"],
                city_df["Restaurant_latitude"],
                city_df["Restaurant_longitude"],
            )
            city_df["time_diff_min"] = (city_df["order_min"] - primary_order["order_min"]).abs()
            nearby = city_df[(city_df["rest_dist_km"] <= radius_km) & (city_df["rest_dist_km"] > 0.05)]
            if len(nearby) < (n_deliveries - 1):
                nearby = city_df[city_df["rest_dist_km"] > 0.05]
            nearby = nearby.sort_values(["rest_dist_km", "time_diff_min"]).head(n_deliveries - 1)
        else:
            nearby = pd.DataFrame()

        for idx in range(1, n_deliveries):
            tag = letters[idx]
            sub_sim = simulate_single_episode(
                policy_fn, test_orders, int(primary_order["seed"]) + idx * 19, custom_cfg
            )
            if idx <= len(nearby):
                r_row = nearby.iloc[idx - 1]
                r_lat = float(r_row["Restaurant_latitude"]) if diff_restaurants else float(primary_order["rest_lat"])
                r_lon = float(r_row["Restaurant_longitude"]) if diff_restaurants else float(primary_order["rest_lon"])
                c_lat = float(r_row["Delivery_location_latitude"])
                c_lon = float(r_row["Delivery_location_longitude"])
                o_id = str(r_row["ID"])
                o_type = str(r_row["Type_of_order"]).strip()
                o_sla = float(r_row["time_taken"])
            else:
                d_lat = primary_order["cust_lat"] - primary_order["rest_lat"]
                d_lon = primary_order["cust_lon"] - primary_order["rest_lon"]
                r_lat = (
                    float(primary_order["rest_lat"] + d_lat * 0.18 * idx + 0.005)
                    if diff_restaurants
                    else float(primary_order["rest_lat"])
                )
                r_lon = (
                    float(primary_order["rest_lon"] + d_lon * 0.18 * idx - 0.005)
                    if diff_restaurants
                    else float(primary_order["rest_lon"])
                )
                c_lat = float(primary_order["cust_lat"] + d_lat * 0.25 * idx + 0.007)
                c_lon = float(primary_order["cust_lon"] + d_lon * 0.25 * idx - 0.007)
                o_id = f"{primary_order['order_id']}-{tag}"
                o_type = primary_order["order_type"]
                o_sla = float(primary_order["sla_min"])

            dist_to_cust_a = float(haversine_km(primary_order["cust_lat"], primary_order["cust_lon"], c_lat, c_lon))
            if dist_to_cust_a > 4.5:
                c_lat = float(primary_order["cust_lat"] + (c_lat - primary_order["cust_lat"]) * (2.5 / dist_to_cust_a))
                c_lon = float(primary_order["cust_lon"] + (c_lon - primary_order["cust_lon"]) * (2.5 / dist_to_cust_a))

            batch_orders.append({
                "tag": tag,
                "order_id": o_id,
                "order_type": o_type,
                "rest_lat": r_lat,
                "rest_lon": r_lon,
                "cust_lat": c_lat,
                "cust_lon": c_lon,
                "sla_min": o_sla,
                "leg_minutes": round(sub_sim["minutes"] * 0.42, 1),
            })

    # Compute pickup timestamps & pickup distance
    total_batch_km = float(primary_order["distance_km"])
    if include_pickup_leg:
        total_batch_km += round(float(primary_order["distance_km"]) * 0.28, 2)

    elapsed = 0.0
    pickup_times = {}
    for i, item in enumerate(batch_orders):
        if i > 0:
            if diff_restaurants:
                d_km = float(
                    haversine_km(
                        batch_orders[i - 1]["rest_lat"],
                        batch_orders[i - 1]["rest_lon"],
                        item["rest_lat"],
                        item["rest_lon"],
                    )
                )
                total_batch_km += d_km
                elapsed += round(max(2.0, d_km * 2.4), 1)
            else:
                elapsed += 1.0
        pickup_times[item["tag"]] = round(elapsed, 1)
        item["pickup_min"] = pickup_times[item["tag"]]

    last_pickup_lat = batch_orders[-1]["rest_lat"]
    last_pickup_lon = batch_orders[-1]["rest_lon"]

    # Optimize drop-off permutation to prevent >45m SLA breaches
    best_perm = tuple(range(len(batch_orders)))
    best_score = float("inf")
    for perm in permutations(range(len(batch_orders))):
        t_cur = elapsed
        cur_lat, cur_lon = last_pickup_lat, last_pickup_lon
        penalty = 0.0
        for step_k, idx in enumerate(perm):
            bo = batch_orders[idx]
            if step_k == 0 and idx == 0:
                leg_t = primary_sim["minutes"]
            else:
                d_km = float(haversine_km(cur_lat, cur_lon, bo["cust_lat"], bo["cust_lon"]))
                leg_t = max(3.5, round(d_km * 2.6, 1)) if step_k > 0 else primary_sim["minutes"]
            t_cur += leg_t
            wait_min = t_cur - pickup_times[bo["tag"]]
            if wait_min > SLA_LIMIT_MIN:
                penalty += (wait_min - SLA_LIMIT_MIN) * 50.0
            penalty += wait_min
            cur_lat, cur_lon = bo["cust_lat"], bo["cust_lon"]
        if penalty < best_score:
            best_score = penalty
            best_perm = perm

    t_cur = elapsed
    cur_lat, cur_lon = last_pickup_lat, last_pickup_lon
    dropoff_sequence = []
    sla_rows = []
    for step_k, idx in enumerate(best_perm):
        bo = batch_orders[idx]
        if step_k == 0:
            leg_t = primary_sim["minutes"]
        else:
            d_km = float(haversine_km(cur_lat, cur_lon, bo["cust_lat"], bo["cust_lon"]))
            total_batch_km += d_km
            leg_t = max(3.5, round(d_km * 2.5, 1))
        t_cur = round(t_cur + leg_t, 1)
        wait_from_pickup = round(t_cur - pickup_times[bo["tag"]], 1)
        is_compliant = wait_from_pickup <= SLA_LIMIT_MIN

        bo_copy = dict(bo)
        bo_copy["pickup_min"] = pickup_times[bo["tag"]]
        bo_copy["dropoff_min"] = t_cur
        bo_copy["wait_min"] = wait_from_pickup
        bo_copy["leg_min"] = leg_t
        bo_copy["sla_compliant"] = is_compliant
        dropoff_sequence.append(bo_copy)

        sla_rows.append({
            "Order ID": f"Order {bo['tag']} ({bo['order_id']})",
            "Pickup ETA": f"+{pickup_times[bo['tag']]:.1f}m",
            "Dropoff ETA": f"+{t_cur:.1f}m",
            "Transit Wait": f"{wait_from_pickup:.1f} min",
            "SLA Status": "Compliant" if is_compliant else "Breached",
        })
        cur_lat, cur_lon = bo["cust_lat"], bo["cust_lon"]

    batch_summary = {
        "total_km": round(total_batch_km, 2),
        "total_duration_min": round(t_cur, 1),
        "max_wait_min": max(d["wait_min"] for d in dropoff_sequence),
        "all_compliant": all(d["sla_compliant"] for d in dropoff_sequence),
    }
    return batch_orders, dropoff_sequence, pd.DataFrame(sla_rows), batch_summary


@st.cache_data(show_spinner=False)
def run_validation_benchmark(n_episodes: int = 100):
    _, test_orders, _, _, all_policies = load_system_resources()

    greedy_times = []
    for ep in range(n_episodes):
        sim_g = simulate_single_episode(greedy_policy, test_orders, ep)
        greedy_times.append(sim_g["minutes"])
    mean_greedy_time = float(np.mean(greedy_times))

    rows = []
    for name, policy_fn in all_policies.items():
        t0 = time.perf_counter()
        successes, sla_ok, zomato_sla_ok = 0, 0, 0
        min_list, rew_list, hot_hits = [], [], []
        for ep in range(n_episodes):
            s = simulate_single_episode(policy_fn, test_orders, ep)
            successes += int(s["delivered"])
            sla_ok += int(s["sla_compliant"])
            zomato_sla_ok += int(s["on_time"])
            min_list.append(s["minutes"])
            rew_list.append(s["reward"])
            hot_hits.append(s["hotspot_hits"])
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, n_episodes)

        mean_min = float(np.mean(min_list))
        time_saved_min = mean_greedy_time - mean_min
        dist_saved_pct = ((mean_greedy_time - mean_min) / max(1.0, mean_greedy_time)) * 100.0

        rows.append({
            "Algorithm": name,
            "Delivery Rate": f"{(successes / n_episodes) * 100:.1f}%",
            "SLA Adherence (<=45m)": f"{(sla_ok / n_episodes) * 100:.1f}%",
            "Benchmark Time Proxy": f"{(zomato_sla_ok / n_episodes) * 100:.1f}%",
            "Avg Duration (min)": round(mean_min, 2),
            "Time Saved vs. Direct (min)": f"{time_saved_min:+.2f}",
            "Distance/Cost Saved (%)": f"{dist_saved_pct:+.1f}%",
            "Heavy Traffic Hit": round(float(np.mean(hot_hits)), 2),
            "Compute Time (ms/order)": round(elapsed_ms, 2),
            "Avg RL Reward": round(float(np.mean(rew_list)), 2),
        })
    return pd.DataFrame(rows)


def grid_to_gps_mapper(start_rc, dest_rc, rest_lat, rest_lon, cust_lat, cust_lon):
    sr, sc = start_rc
    dr, dc = dest_rc

    z_G = complex(dc - sc, -(dr - sr))
    if abs(z_G) < 1e-6:
        z_G = complex(3.0, 0.0)
    z_gps = complex(cust_lon - rest_lon, cust_lat - rest_lat)
    scale_rot = z_gps / z_G

    def to_latlon(r: float, c: float):
        z_g = complex(c - sc, -(r - sr))
        offset = z_g * scale_rot
        return float(rest_lat + offset.imag), float(rest_lon + offset.real)

    return to_latlon


def extract_route_waypoints(path, to_latlon, rest_lat, rest_lon, cust_lat, cust_lon):
    if len(path) <= 2:
        return [[rest_lat, rest_lon], [cust_lat, cust_lon]]

    corners = []
    for i in range(1, len(path) - 1):
        r_prev, c_prev = path[i - 1]
        r_curr, c_curr = path[i]
        r_next, c_next = path[i + 1]
        if (r_curr - r_prev, c_curr - c_prev) != (r_next - r_curr, c_next - c_curr):
            corners.append(path[i])

    if len(corners) == 1:
        chosen = [corners[0]]
    elif len(corners) >= 2:
        chosen = [corners[0], corners[-1]]
    else:
        chosen = [path[len(path) // 2]]

    waypoints = [[rest_lat, rest_lon]]
    for r, c in chosen:
        lat, lon = to_latlon(r, c)
        waypoints.append([lat, lon])
    waypoints.append([cust_lat, cust_lon])
    return waypoints


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_osrm_road_geometry(waypoints_tuple):
    coord_str = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in waypoints_tuple)
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=full&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FoodDeliveryRouteApp/1.0"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("code") == "Ok" and data.get("routes"):
                geojson_coords = data["routes"][0]["geometry"]["coordinates"]
                return [[float(c[1]), float(c[0])] for c in geojson_coords]
    except Exception:
        pass
    return [list(pt) for pt in waypoints_tuple]


def make_pin_icon(symbol: str, label: str, bg_color: str, border_color: str) -> folium.DivIcon:
    """Create a crisp HTML badge marker with Store (🏪) or Home (🏠) icon and compact label."""
    html = f"""
    <div style="
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background: {bg_color};
        color: #FFFFFF;
        border: 2px solid {border_color};
        border-radius: 16px;
        padding: 3px 9px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 11.5px;
        font-weight: 700;
        white-space: nowrap;
        box-shadow: 0 2px 5px rgba(15,23,42,0.28);
        transform: translate(-50%, -50%);
    ">
        <span style="font-size: 13px;">{symbol}</span>
        <span>{label}</span>
    </div>
    """
    return folium.DivIcon(html=html, icon_size=(120, 28), icon_anchor=(60, 14))


def synthetic_rider_point(rest_lat, rest_lon, cust_lat, cust_lon):
    """Fallback point a little behind the restaurant (opposite the customer). Not checked against land."""
    d_lat = (cust_lat - rest_lat) * 0.32
    d_lon = (cust_lon - rest_lon) * 0.32
    return rest_lat - d_lat + (d_lon * 0.35), rest_lon - d_lon - (d_lat * 0.35)


def pick_rider_start(order_meta: dict, test_meta: pd.DataFrame, min_km: float = 0.8, max_km: float = 3.0):
    """Start the rider at a real past drop-off address 0.8-3 km from the restaurant in the same city
    (riders usually wait near their last delivery). Real addresses keep the pin on land instead of in a
    lake or river; among the candidates, pick the one nearest the old synthetic point so the choice is
    stable and the rider still approaches from the side away from the customer."""
    rest_lat, rest_lon = float(order_meta["rest_lat"]), float(order_meta["rest_lon"])
    target_lat, target_lon = synthetic_rider_point(
        rest_lat, rest_lon, float(order_meta["cust_lat"]), float(order_meta["cust_lon"])
    )
    city = test_meta[test_meta["city_name"] == order_meta["city"]]
    pts = city[["Delivery_location_latitude", "Delivery_location_longitude"]].drop_duplicates()
    if pts.empty:
        return None
    d_rest = haversine_km(rest_lat, rest_lon, pts.iloc[:, 0], pts.iloc[:, 1])
    cand = pts[(d_rest >= min_km) & (d_rest <= max_km)]
    if cand.empty:
        cand = pts[d_rest > 0.3]
    if cand.empty:
        return None
    d_target = haversine_km(target_lat, target_lon, cand.iloc[:, 0], cand.iloc[:, 1])
    best = cand.iloc[int(np.argmin(np.asarray(d_target)))]
    return float(best.iloc[0]), float(best.iloc[1])


def build_route_map(
    order_meta: dict,
    sims: dict,
    primary_model: str,
    show_hotspots: bool,
    include_pickup_leg: bool = True,
    batch_orders: list = None,
    dropoff_sequence: list = None,
    diff_restaurants: bool = True,
    rider_start: tuple = None,
):
    first_sim = sims[primary_model]
    env = first_sim["env"]
    custom_map = order_meta["order_id"] == "Custom A"
    first_order_label = "Custom trip" if custom_map else f"Order #{order_meta['order_id']}"
    sr, sc = first_sim["start"]
    dr, dc = first_sim["dest"]

    rest_lat, rest_lon = order_meta["rest_lat"], order_meta["rest_lon"]
    cust_lat, cust_lon = order_meta["cust_lat"], order_meta["cust_lon"]
    to_latlon = grid_to_gps_mapper((sr, sc), (dr, dc), rest_lat, rest_lon, cust_lat, cust_lon)

    m = folium.Map(
        location=[(rest_lat + cust_lat) / 2.0, (rest_lon + cust_lon) / 2.0],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,
    )

    # Distinct heavy traffic zone markers instead of generic floating circles
    if show_hotspots:
        min_r, max_r = max(0, min(sr, dr) - 1), min(env.n - 1, max(sr, dr) + 1)
        min_c, max_c = max(0, min(sc, dc) - 1), min(env.n - 1, max(sc, dc) + 1)
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if env.hotspots[r, c] and (r, c) != (sr, sc) and (r, c) != (dr, dc):
                    h_lat, h_lon = to_latlon(r, c)
                    folium.Marker(
                        location=[h_lat, h_lon],
                        tooltip=f"Heavy Traffic Zone ({r}, {c}) — 2.0x Travel Delay",
                        icon=folium.DivIcon(
                            html="""
                            <div style="
                                width: 22px; height: 22px;
                                background: rgba(245, 158, 11, 0.92);
                                color: #FFFFFF;
                                border: 2px solid #B45309;
                                border-radius: 50%;
                                display: flex; align-items: center; justify-content: center;
                                font-size: 11px; font-weight: 700;
                                box-shadow: 0 1px 4px rgba(0,0,0,0.25);
                                transform: translate(-50%, -50%);
                            ">!</div>
                            """,
                            icon_size=(22, 22),
                            icon_anchor=(11, 11),
                        ),
                    ).add_to(m)

    all_lats = [rest_lat, cust_lat]
    all_lons = [rest_lon, cust_lon]

    # Leg 0: Rider starting location -> Rest A
    if include_pickup_leg:
        if rider_start is not None:
            rider_lat, rider_lon = rider_start
        else:
            rider_lat, rider_lon = synthetic_rider_point(rest_lat, rest_lon, cust_lat, cust_lon)
        pickup_coords = fetch_osrm_road_geometry(((rider_lat, rider_lon), (rest_lat, rest_lon)))
        if len(pickup_coords) > 2:
            # OSRM's route starts on the nearest drivable road: put the rider pin there
            rider_lat, rider_lon = pickup_coords[0]
        for lat, lon in pickup_coords:
            all_lats.append(lat)
            all_lons.append(lon)

        folium.PolyLine(
            locations=pickup_coords,
            color="#16A34A",
            weight=3.8,
            opacity=0.88,
            dash_array="6, 6",
            tooltip=f"Rider Dispatch -> Pickup Rest A ({first_order_label})",
        ).add_to(m)

        folium.Marker(
            location=[rider_lat, rider_lon],
            tooltip=f"Rider Origin | Dispatched for {first_order_label} (t = 0.0 min)",
            icon=make_pin_icon("🛵", "Rider", "#EA580C", "#9A3412"),
        ).add_to(m)

    # Pickup sequence across batched restaurants (Rest A -> Rest B -> Rest C)
    last_rest_lat, last_rest_lon = rest_lat, rest_lon
    if batch_orders and len(batch_orders) > 1 and diff_restaurants:
        for b_idx in range(1, len(batch_orders)):
            bo = batch_orders[b_idx]
            r_lat, r_lon = bo["rest_lat"], bo["rest_lon"]
            p_coords = fetch_osrm_road_geometry(((last_rest_lat, last_rest_lon), (r_lat, r_lon)))
            for lat, lon in p_coords:
                all_lats.append(lat)
                all_lons.append(lon)

            folium.PolyLine(
                locations=p_coords,
                color="#16A34A",
                weight=3.8,
                opacity=0.88,
                dash_array="6, 6",
                tooltip=f"Pickup Leg: Rest {batch_orders[b_idx - 1]['tag']} -> Rest {bo['tag']} (ETA: +{bo['pickup_min']} min)",
            ).add_to(m)

            folium.Marker(
                location=[r_lat, r_lon],
                tooltip=(
                    f"Pickup Rest {bo['tag']} | "
                    f"{'Custom order' if custom_map else 'Order #' + str(bo['order_id'])} | "
                    f"Pickup ETA: +{bo['pickup_min']} min"
                ),
                icon=make_pin_icon("🏪", f"Pickup {bo['tag']}", "#15803D", "#14532D"),
            ).add_to(m)
            last_rest_lat, last_rest_lon = r_lat, r_lon

    first_drop = dropoff_sequence[0] if dropoff_sequence else {
        "cust_lat": cust_lat,
        "cust_lon": cust_lon,
        "tag": "A",
        "order_id": order_meta["order_id"],
        "dropoff_min": first_sim["minutes"],
    }
    first_cust_lat, first_cust_lon = first_drop["cust_lat"], first_drop["cust_lon"]

    # Draw the direct-route dashes last so the blue route remains visible in their gaps.
    ordered_models = [primary_model] + [k for k in sims if k != primary_model]
    for model_name in ordered_models:
        sim = sims[model_name]
        is_primary = model_name == primary_model
        style = ROUTE_STYLES.get(model_name, {"color": "#2563EB", "weight": 4, "dash": None})
        color = "#2563EB" if is_primary else style["color"]
        weight = 4.6 if is_primary else style["weight"]
        dash = None if is_primary else style["dash"]

        waypoints = extract_route_waypoints(
            sim["path"], to_latlon, last_rest_lat, last_rest_lon, first_cust_lat, first_cust_lon
        )
        road_coords = fetch_osrm_road_geometry(tuple(tuple(pt) for pt in waypoints))

        for lat, lon in road_coords:
            all_lats.append(lat)
            all_lons.append(lon)

        if not is_primary:
            # A matching white dashed outline keeps the comparison legible on busy map tiles.
            folium.PolyLine(
                locations=road_coords,
                color="#FFFFFF",
                weight=weight + 3,
                opacity=0.98,
                dash_array=dash,
                interactive=False,
            ).add_to(m)

        folium.PolyLine(
            locations=road_coords,
            color=color,
            weight=weight,
            opacity=0.92 if is_primary else 1.0,
            dash_array=dash,
            tooltip=(f"{model_name} -> Cust {first_drop['tag']} "
                     f"({'Custom trip' if custom_map else 'Order #' + str(first_drop['order_id'])}): "
                     f"{sim['minutes']} min"),
        ).add_to(m)

    # Chained customer drop-offs (Dropoff Cust A -> Dropoff Cust B -> Dropoff Cust C)
    if dropoff_sequence and len(dropoff_sequence) > 1:
        prev_lat, prev_lon = first_cust_lat, first_cust_lon
        for d_idx in range(1, len(dropoff_sequence)):
            d_stop = dropoff_sequence[d_idx]
            s_lat, s_lon = d_stop["cust_lat"], d_stop["cust_lon"]
            leg_coords = fetch_osrm_road_geometry(((prev_lat, prev_lon), (s_lat, s_lon)))
            for lat, lon in leg_coords:
                all_lats.append(lat)
                all_lons.append(lon)

            folium.PolyLine(
                locations=leg_coords,
                color="#2563EB",
                weight=4.2,
                opacity=0.9,
                tooltip=(
                    f"Dropoff Leg: Cust {dropoff_sequence[d_idx - 1]['tag']} -> Cust {d_stop['tag']} "
                    f"({'Custom order' if custom_map else 'Order #' + str(d_stop['order_id'])}, "
                    f"ETA: +{d_stop['dropoff_min']}m)"
                ),
            ).add_to(m)
            prev_lat, prev_lon = s_lat, s_lon

    # Store Pickup Marker for Rest A
    rest_a_label = "Pickup A" if (batch_orders and len(batch_orders) > 1) else "Restaurant"
    folium.Marker(
        location=[rest_lat, rest_lon],
        tooltip=(
            f"Pickup Rest A | {first_order_label} | "
            f"City: {order_meta['city']} | Pickup ETA: +0.0 min"
        ),
        icon=make_pin_icon("🏪", rest_a_label, "#15803D", "#14532D"),
    ).add_to(m)

    # Customer Drop-off Home Markers with Order ID & ETA hover tooltips
    if dropoff_sequence:
        for d_stop in dropoff_sequence:
            if len(dropoff_sequence) == 1 and not first_sim["delivered"]:
                folium.Marker(
                    location=[d_stop["cust_lat"], d_stop["cust_lon"]],
                    tooltip=f"Customer for {'custom trip' if custom_map else 'order #' + str(d_stop['order_id'])} — not reached",
                    icon=make_pin_icon("🏠", "Customer · not reached", "#DC2626", "#7F1D1D"),
                ).add_to(m)
                continue
            sla_txt = "Compliant" if d_stop["sla_compliant"] else "Breached"
            bg_c = "#1D4ED8" if d_stop["sla_compliant"] else "#DC2626"
            bd_c = "#1E3A8A" if d_stop["sla_compliant"] else "#7F1D1D"
            folium.Marker(
                location=[d_stop["cust_lat"], d_stop["cust_lon"]],
                tooltip=(
                    f"Dropoff Cust {d_stop['tag']} | "
                    f"{'Custom order' if custom_map else 'Order #' + str(d_stop['order_id'])} | "
                    f"ETA: +{d_stop['dropoff_min']} min (Wait: {d_stop['wait_min']}m — {sla_txt})"
                ),
                icon=make_pin_icon("🏠", f"Drop-off {d_stop['tag']} · {d_stop['dropoff_min']:.0f} min", bg_c, bd_c),
            ).add_to(m)

    pad_lat = max((max(all_lats) - min(all_lats)) * 0.16, 0.003)
    pad_lon = max((max(all_lons) - min(all_lons)) * 0.16, 0.003)
    fit_box = [
        [min(all_lats) - pad_lat, min(all_lons) - pad_lon],
        [max(all_lats) + pad_lat, max(all_lons) + pad_lon],
    ]
    m.fit_bounds(fit_box)

    # Mount visual legend as a native Leaflet control (bottom-right corner) + OSRM street snapper
    map_var = m.get_name()
    leaflet_legend_and_snap_js = f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = window["{map_var}"];
        if (mapObj && typeof L !== "undefined") {{
            // Re-fit once the iframe has its real size (fitBounds at 0px size zooms far out).
            var fitBox = {json.dumps(fit_box)};
            var showPickup = {json.dumps(bool(include_pickup_leg or (batch_orders and len(batch_orders) > 1 and diff_restaurants)))};
            var showDirect = {json.dumps('Direct Route (Baseline)' in sims and primary_model != 'Direct Route (Baseline)')};
            var showTraffic = {json.dumps(bool(show_hotspots))};
            var refit = function() {{ mapObj.invalidateSize(); mapObj.fitBounds(fitBox); }};
            refit();
            if (window.ResizeObserver) {{
                var lastW = 0;
                new ResizeObserver(function(entries) {{
                    var w = entries[0].contentRect.width;
                    if (w > 0 && Math.abs(w - lastW) > 40) {{ lastW = w; refit(); }}
                }}).observe(mapObj.getContainer());
            }}
            var legend = L.control({{position: "bottomright"}});
            legend.onAdd = function(map) {{
                var div = L.DomUtil.create("div", "info legend");
                div.style.background = "rgba(255, 255, 255, 0.96)";
                div.style.border = "1px solid #CBD5E1";
                div.style.borderRadius = "10px";
                div.style.padding = "8px 12px";
                div.style.fontFamily = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
                div.style.fontSize = "11.5px";
                div.style.color = "#0F172A";
                div.style.boxShadow = "0 2px 8px rgba(15, 23, 42, 0.16)";
                div.style.lineHeight = "1.6";
                div.innerHTML =
                    '<div style="font-weight:700;margin-bottom:3px;color:#1E293B;font-size:12px;">Legend</div>' +
                    '<div style="display:flex;align-items:center;gap:7px;">' +
                        '<span style="display:inline-block;width:18px;height:3.5px;background:#2563EB;border-radius:2px;"></span>' +
                        '<span>Chosen route</span>' +
                    '</div>' +
                    (showPickup ? '<div style="display:flex;align-items:center;gap:7px;">' +
                        '<span style="display:inline-block;width:18px;height:0;border-top:3px dashed #16A34A;"></span>' +
                        '<span>Ride to restaurant</span>' +
                    '</div>' : '') +
                    (showDirect ? '<div style="display:flex;align-items:center;gap:7px;">' +
                        '<span style="display:inline-block;width:18px;height:0;border-top:4px dashed #A21CAF;"></span>' +
                        '<span>Direct route (purple dashes)</span>' +
                    '</div>' : '') +
                    '<div style="display:flex;align-items:center;gap:6px;margin-top:2px;">' +
                        '<span>🏪 Restaurant</span><span>&middot;</span>' +
                        '<span>🏠 Customer</span>' +
                        (showPickup ? '<span>&middot;</span><span>🛵 Rider</span>' : '') +
                        (showTraffic ? '<span>&middot;</span>' +
                        '<span style="display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;background:#F59E0B;color:#fff;border-radius:50%;font-size:9px;font-weight:700;">!</span>' +
                        '<span>Traffic jam</span>' : '') +
                    '</div>';
                return div;
            }};
            legend.addTo(mapObj);
        }}

        setTimeout(function() {{
            for (var key in window) {{
                if (key.indexOf("poly_line_") === 0 && window[key] && typeof window[key].getLatLngs === "function") {{
                    (function(poly) {{
                        var pts = poly.getLatLngs();
                        if (pts && pts.length >= 2 && pts.length <= 6) {{
                            var coordStr = pts.map(function(p) {{ return p.lng.toFixed(5) + "," + p.lat.toFixed(5); }}).join(";");
                            var url = "https://router.project-osrm.org/route/v1/driving/" + coordStr + "?overview=full&geometries=geojson";
                            fetch(url)
                                .then(function(r) {{ return r.json(); }})
                                .then(function(data) {{
                                    if (data && data.code === "Ok" && data.routes && data.routes.length > 0) {{
                                        var coords = data.routes[0].geometry.coordinates.map(function(c) {{ return [c[1], c[0]]; }});
                                        poly.setLatLngs(coords);
                                    }}
                                }})
                                .catch(function() {{}});
                        }}
                    }})(window[key]);
                }}
            }}
        }}, 120);
    }});
    </script>
    """
    m.get_root().html.add_child(folium.Element(leaflet_legend_and_snap_js))
    return m


def draw_grid_diagnostic(sim_data, title: str):
    env = sim_data["env"]
    n = env.n
    fig, ax = plt.subplots(figsize=(3.8, 3.8), dpi=110)

    for r in range(n):
        for c in range(n):
            is_hot = env.hotspots[r, c]
            face = "#FEE2E2" if is_hot else "#F8FAFC"
            edge = "#FCA5A5" if is_hot else "#E2E8F0"
            ax.add_patch(
                patches.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=face, edgecolor=edge, linewidth=0.8)
            )
            if is_hot:
                ax.text(c, r, "×", ha="center", va="center", color="#B91C1C", fontsize=9, alpha=0.65)

    path = sim_data["path"]
    if len(path) > 1:
        rows = [p[0] for p in path]
        cols = [p[1] for p in path]
        color = "#2563EB" if sim_data["delivered"] else "#DC2626"
        ax.plot(cols, rows, color=color, linewidth=2.2, marker="o", markersize=3.5, alpha=0.9)

    sr, sc = sim_data["start"]
    dr, dc = sim_data["dest"]
    ax.scatter([sc], [sr], c="#15803D", s=140, marker="s", zorder=5)
    ax.scatter([dc], [dr], c="#1D4ED8", s=150, marker="D", zorder=6)
    ax.text(sc, sr, "R", ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=7)
    ax.text(dc, dr, "C", ha="center", va="center", color="white", fontsize=7, fontweight="bold", zorder=7)

    ax.set_title(f"{title}\n{sim_data['minutes']} min | {sim_data['steps']} steps", fontsize=8.5, fontweight="bold")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    return fig


# ==============================================================================
# INITIALIZE DATA & MODELS
# ==============================================================================
try:
    with st.spinner("Loading delivery data and trained models..."):
        train_orders, test_orders, test_meta, catalog_df, all_policies = load_system_resources()
except Exception as exc:
    st.error(f"Failed to load dataset or model checkpoints: {exc}")
    st.stop()

WEATHER_ICONS = {0: "☀️", 1: "🌬️", 2: "🌫️", 3: "⛈️"}
TRAFFIC_ICONS = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}

# Restaurant (start) and customer (dest) cells on the 10x10 grid for custom scenarios.
TRIP_PRESETS = {
    "Short": {"start": (4, 3), "dest": (6, 6)},
    "Medium": {"start": (2, 1), "dest": (7, 6)},
    "Cross-town": {"start": (0, 0), "dest": (9, 9)},
}


# ==============================================================================
# SIDEBAR: two numbered choices (order, route planner)
# ==============================================================================
with st.sidebar:
    sidebar_header("app.py")

    # ---- Step 1: Order ----
    step_head(1, "Choose an order")
    order_source = st.segmented_control(
        "Where the order comes from",
        options=["From dataset", "Make my own"],
        default="From dataset",
        label_visibility="collapsed",
        help="From dataset: choose a recorded order. Make my own: set traffic, weather and distance yourself.",
    ) or "From dataset"
    use_custom = order_source == "Make my own"

    if not use_custom:
        order_box = st.container()  # the order list is drawn here, above its filters
        with st.expander("Filter by city or traffic"):
            city_list = sorted(catalog_df["city"].unique().tolist())
            selected_city = st.selectbox("City", options=["All cities"] + city_list, index=0)
            selected_traffic = st.segmented_control(
                "Traffic at order time",
                options=["Low", "Medium", "High", "Jam"],
                selection_mode="single",
                default=None,
                help="Leave empty to show all orders.",
            )

        filtered_cat = catalog_df.copy()
        if selected_city != "All cities":
            filtered_cat = filtered_cat[filtered_cat["city"] == selected_city]
        if selected_traffic:
            filtered_cat = filtered_cat[filtered_cat["traffic_label"] == selected_traffic]
        if filtered_cat.empty:
            st.caption("No orders match those filters, so all orders are shown.")
            filtered_cat = catalog_df.copy()

        order_options = filtered_cat["seed"].tolist()
        order_labels = {
            row["seed"]: f"#{row['order_id']} · {row['city']} · {row['distance_km']} km"
            for _, row in filtered_cat.iterrows()
        }
        selected_seed = order_box.selectbox(
            f"Order ({len(order_options)} available)",
            options=order_options,
            index=order_options.index(7) if 7 in order_options else 0,
            format_func=lambda s: order_labels[s],
        )
        custom_cfg = {"use_custom": False, "hotspot_frac": 0.15}
    else:
        selected_seed = 7
        t_level = st.segmented_control(
            "Traffic", options=[0, 1, 2, 3], default=3, format_func=lambda x: TRAFFIC_LABELS[x]
        )
        w_level = st.segmented_control(
            "Weather", options=[0, 1, 2, 3], default=0, format_func=lambda x: WEATHER_LABELS[x]
        )
        h_pct = st.slider(
            "Grid squares with traffic jams",
            5, 35, 15, 5,
            format="%d%%",
            help="The simulation has 100 grid squares. Each square has this chance of being congested; driving through one takes twice as long.",
        )
        st.caption(
            f"{h_pct}% means roughly {h_pct} of the 100 grid squares have jams. "
            "A jam doubles travel time through that square. The map marks only jams near this trip."
        )
        h_frac = h_pct / 100.0
        trip_len = st.segmented_control(
            "Trip length",
            options=list(TRIP_PRESETS.keys()),
            default="Medium",
            help="Short, Medium and Cross-town use fixed start and customer squares on the AI's 10×10 grid. Each move goes to a neighbouring square; these are not distances in kilometres.",
        ) or "Medium"
        (sr, sc), (dr, dc) = TRIP_PRESETS[trip_len]["start"], TRIP_PRESETS[trip_len]["dest"]
        custom_cfg = {
            "use_custom": True,
            "traffic": int(t_level if t_level is not None else 3),
            "weather": int(w_level if w_level is not None else 0),
            "hotspot_frac": float(h_frac),
            "start": (int(sr), int(sc)),
            "dest": (int(dr), int(dc)),
        }

    # ---- Step 2: Model ----
    step_head(2, "Choose a route planner")
    learned_models = ("Deep Q-Network (DQN)", "Double DQN", "Dueling DQN",
                      "Dueling Double DQN (D3QN)", "Tabular Q-Learning")
    policy_names = [name for name in all_policies if name in learned_models]
    if not policy_names:
        policy_names = ["Shortest-Time Planner (Dijkstra)"]
    primary_model = st.selectbox(
        "Route planner",
        options=policy_names,
        index=0,
        format_func=model_label,
    )
    st.markdown(f'<div class="model-hint">{model_desc(primary_model)}</div>', unsafe_allow_html=True)
    st.caption("This choice changes the route in **Try a route**. **Compare results** shows the five Part A algorithms and the two tuned Part B models.")
    if TORCH_AVAILABLE and "Dueling Double DQN (D3QN)" not in policy_names:
        st.caption(
            "Single-delivery D3QN is unavailable because its trained model is missing here. "
            "The several-delivery D3QN uses a separate model on its own page."
        )
    with st.expander("Map options"):
        show_baseline = st.toggle(
            "Show the direct route for comparison",
            value=False,
            help="Draw a purple dashed route that ignores traffic beside the chosen blue route.",
        )
        show_hotspots = st.toggle("Show traffic jam zones", value=True)

    # This page plans exactly one delivery. Several customers are handled by the
    # trained multi-order model on the "Several deliveries" page instead.
    n_choice, match_dataset, diff_restaurants, include_pickup_leg = 1, False, True, False
    st.caption("Have more than one customer? Choose **Several deliveries** in the sidebar.")

    if not TORCH_AVAILABLE:
        st.caption("PyTorch is not installed, so only Q-Learning and the baseline models are available.")

# ==============================================================================
# HEADER & TABS
# ==============================================================================
page_hero(
    "One delivery · Reinforcement learning",
    "Plan one delivery",
    "Choose an order and route planner, then see the map and compare results across test orders.",
    ["Choose an order", "Choose a route planner", "See the route and results"],
)
st.write("")

tab_map, tab_compare, tab_learning = st.tabs([
    "🗺️  1 · Try a route",
    "📊  2 · Compare results",
    "🧠  3 · How the AI learns",
])

# ------------------------------------------------------------------------------
# TAB 1: PLAN A ROUTE
# ------------------------------------------------------------------------------
with tab_map:
    order_meta = catalog_df.loc[catalog_df["seed"] == int(selected_seed)].iloc[0].to_dict()
    if use_custom:
        # Use the sample city's streets as a backdrop, but place the customer from
        # the chosen grid trip. No sample-order ID or rider metadata describes it.
        order_meta = dict(order_meta)
        sr, sc = custom_cfg["start"]
        dr, dc = custom_cfg["dest"]
        order_meta["cust_lat"] = order_meta["rest_lat"] - (dr - sr) * 0.002
        order_meta["cust_lon"] = order_meta["rest_lon"] + (dc - sc) * 0.002
        order_meta["distance_km"] = float(haversine_km(
            order_meta["rest_lat"], order_meta["rest_lon"],
            order_meta["cust_lat"], order_meta["cust_lon"],
        ))
        order_meta["order_id"] = "Custom A"
        order_meta["order_type"] = "Custom trip"

    if match_dataset:
        n_deliveries = int(np.clip(order_meta.get("multi_count", 1), 1, 3))
    else:
        n_deliveries = int(n_choice) if n_choice else 1

    active_models = [primary_model]
    if show_baseline and "Direct Route (Baseline)" in all_policies and primary_model != "Direct Route (Baseline)":
        active_models.append("Direct Route (Baseline)")
    with st.spinner("Planning the route..."):
        sims = {
            name: simulate_single_episode(all_policies[name], test_orders, int(selected_seed), custom_cfg)
            for name in active_models
        }
        baseline_sim = (
            sims["Direct Route (Baseline)"]
            if "Direct Route (Baseline)" in sims
            else simulate_single_episode(greedy_policy, test_orders, int(selected_seed), custom_cfg)
        )
        primary_sim = sims[primary_model]
        env_ref = primary_sim["env"]

        batch_orders, dropoff_sequence, sla_df, batch_summary = build_real_order_batch(
            order_meta,
            test_meta,
            n_deliveries,
            diff_restaurants,
            primary_sim,
            all_policies[primary_model],
            test_orders,
            include_pickup_leg=include_pickup_leg,
            custom_cfg=custom_cfg if use_custom else None,
        )

    time_saved = round(baseline_sim["minutes"] - primary_sim["minutes"], 1)
    zones_avoided = max(0, baseline_sim["hotspot_hits"] - primary_sim["hotspot_hits"])
    compliant_count = sum(1 for d in dropoff_sequence if d["sla_compliant"])
    traffic_lbl = TRAFFIC_LABELS[env_ref.traffic]
    weather_lbl = WEATHER_LABELS[env_ref.weather]

    if n_deliveries > 1:
        st.info(
            "Batch illustration: the selected model plans the first delivery. "
            "Travel times for additional stops are estimates, not predictions from a multi-order model."
        )
    elif primary_sim["delivered"]:
        arrival = "on time" if primary_sim["sla_compliant"] else "after the 45-minute target"
        message = (
            f"{model_label(primary_model)} reaches the customer {arrival} "
            f"in {primary_sim['minutes']:.1f} minutes. Its route is shown on the map below."
        )
        if primary_sim["sla_compliant"]:
            st.success(message)
        else:
            st.warning(message)
    else:
        st.warning(
            f"{model_label(primary_model)} did not reach the customer within the step limit "
            "on this example. Try another order or model."
        )

    # ---- Context chips ----
    place = "Custom scenario" if use_custom else f"{order_meta['city']} · {order_meta['area_type']}"
    chips = [
        f"📍 {place}",
        f"{TRAFFIC_ICONS[env_ref.traffic]} {traffic_lbl} traffic",
        f"{WEATHER_ICONS[env_ref.weather]} {weather_lbl}",
        f"🤖 {model_label(primary_model)}",
    ]
    if not use_custom:
        chips.insert(-1, f"🏍️ {order_meta['vehicle_type']}")
    st.markdown(
        '<div class="chips">' + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>",
        unsafe_allow_html=True,
    )

    # ---- KPI cards ----
    grid_blocks = abs(primary_sim["start"][0] - primary_sim["dest"][0]) + abs(primary_sim["start"][1] - primary_sim["dest"][1])
    if primary_model == "Direct Route (Baseline)":
        saved_label, saved_value, saved_sub, saved_tone = "Time difference", "—", "This is the direct route itself", ""
    elif time_saved > 0:
        saved_label = "Time saved"
        saved_value = f"{time_saved:.1f} min"
        saved_sub = f"faster than the direct route · {zones_avoided} jam{'s' if zones_avoided != 1 else ''} avoided"
        saved_tone = "good"
    elif time_saved == 0:
        saved_label = "Time difference"
        saved_value, saved_sub, saved_tone = "0 min", "Same time as the direct route", ""
    else:
        saved_label = "Extra time"
        saved_value = f"{abs(time_saved):.1f} min"
        saved_sub = "slower than the direct route"
        saved_tone = "bad"

    if batch_summary["all_compliant"]:
        ontime_value = f"{compliant_count}/{n_deliveries}"
        ontime_sub, ontime_tone = f"All delivered within {SLA_LIMIT_MIN:.0f} min", "good"
    else:
        ontime_value = f"{compliant_count}/{n_deliveries}"
        ontime_sub = f"Late — longest wait {batch_summary['max_wait_min']:.0f} min"
        ontime_tone = "bad"
    if n_deliveries == 1:
        ontime_value = "Yes" if primary_sim["sla_compliant"] else "No"
        ontime_sub = (
            f"Within the {SLA_LIMIT_MIN:.0f}-minute delivery target"
            if primary_sim["sla_compliant"] else
            "Destination not reached" if not primary_sim["delivered"] else
            f"Over the {SLA_LIMIT_MIN:.0f}-minute delivery target"
        )

    st.markdown(
        '<div class="kpi-grid">'
        + html_kpi("⏱️", "Total trip time", f"{batch_summary['total_duration_min']:.0f} min",
                   f"{n_deliveries} {'order' if n_deliveries == 1 else 'orders'} in this trip")
        + (
            html_kpi("📏", "Grid distance", f"{grid_blocks} blocks", "Shortest possible path on the AI's grid")
            if use_custom
            else html_kpi("📏", "Distance", f"{batch_summary['total_km']:.1f} km",
                          f"First delivery leg: {order_meta['distance_km']:.1f} km")
        )
        + html_kpi("⚡", saved_label, saved_value, saved_sub, saved_tone)
        + html_kpi("✅" if batch_summary["all_compliant"] else "⚠️", "On time", ontime_value, ontime_sub, ontime_tone)
        + "</div>",
        unsafe_allow_html=True,
    )

    # ---- Map + trip plan ----
    col_map, col_plan = st.columns([2.15, 1], gap="medium")

    with col_map:
        if use_custom:
            st.markdown(
                '<div class="note warm"><span class="note-icon">🧪</span><div><b>Custom scenario.</b> '
                "The route, times and on-time result come from your traffic, weather and trip settings. "
                "The restaurant is placed on a sample city street map; the customer pin moves "
                "with your selected grid trip. These map positions are illustrative, not dataset orders."
                "</div></div>",
                unsafe_allow_html=True,
            )
        fmap = build_route_map(
            order_meta,
            sims,
            primary_model,
            show_hotspots,
            include_pickup_leg=include_pickup_leg,
            batch_orders=batch_orders,
            dropoff_sequence=dropoff_sequence,
            diff_restaurants=diff_restaurants,
            rider_start=None if use_custom else pick_rider_start(order_meta, test_meta),
        )
        st.iframe(fmap.get_root().render(), height=500)
        st.markdown(
            '<div class="real-sim">'
            + ('<span><span class="tag sim">Illustrative</span>Custom restaurant and customer positions</span>'
               if use_custom else '<span><span class="tag real">Real</span>Sample restaurant and customer locations</span>')
            + '<span><span class="tag sim">Simulated</span>Grid route, traffic jams and travel time</span>'
            "<span>ℹ️ The AI plans on a 10×10 grid of city blocks, which is fitted onto the real roads to draw the route.</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    with col_plan:
        stops = []

        def add_stop(kind: str, icon: str, title: str, meta: str, t_min: float, pill: str = "") -> None:
            stops.append(
                f'<div class="stop"><div class="stop-icon {kind}">{icon}</div><div class="stop-body">'
                f'<div class="stop-row"><span class="stop-title">{title}{pill}</span>'
                f'<span class="stop-time">{t_min:.0f} min</span></div>'
                f'<div class="stop-meta">{meta}</div></div></div>'
            )

        if include_pickup_leg:
            add_stop("rider", "🛵", "Rider sets off",
                     "Custom trip" if use_custom else f"Starting in {order_meta['city']}", 0.0)

        if diff_restaurants or n_deliveries == 1:
            for bo in batch_orders:
                add_stop("store", "🏪", f"Pick up order {bo['tag']}",
                         "Custom order" if use_custom else f"#{bo['order_id']} · {bo['order_type']}",
                         bo["pickup_min"])
        else:
            ids = ", ".join(b["tag"] for b in batch_orders)
            add_stop("store", "🏪", f"Pick up orders {ids}", "All from the same restaurant", 0.0)

        if n_deliveries == 1 and not primary_sim["delivered"]:
            add_stop("home", "⚠️", "Delivery not completed",
                     f"Stopped after {primary_sim['steps']} moves", primary_sim["minutes"],
                     '<span class="pill bad">Not delivered</span>')
        else:
            for d_stop in dropoff_sequence:
                pill = (
                    '<span class="pill good">On time</span>'
                    if d_stop["sla_compliant"]
                    else '<span class="pill bad">Late</span>'
                )
                add_stop("home", "🏠", f"Deliver order {d_stop['tag']}",
                         f"Food in transit {d_stop['wait_min']:.0f} min", d_stop["dropoff_min"], pill)

        facts = [("Delivery promise", f"≤ {SLA_LIMIT_MIN:.0f} min after pickup")]
        if not use_custom:
            facts[:0] = [("Order", f"#{order_meta['order_id']}"),
                         ("Rider rating", f"⭐ {order_meta['rider_rating']:.1f}")]
        facts_html = "".join(f'<div class="fact"><span>{k}</span><span>{v}</span></div>' for k, v in facts)

        st.markdown(
            '<div class="panel"><div class="panel-title">Trip plan</div>'
            '<div class="panel-sub">Stops in order, with minutes since the trip started</div>'
            f'<div class="stops">{"".join(stops)}</div>'
            f'<div class="facts">{facts_html}</div></div>',
            unsafe_allow_html=True,
        )

    # ---- Optional details ----
    st.write("")
    if len(sims) > 1:
        with st.expander(f"How do the {len(sims)} routes on the map compare?", expanded=False):
            comp_rows = []
            for m_name, sim in sims.items():
                status_label = (
                    "On time" if sim["sla_compliant"] else ("Late" if sim["delivered"] else "Not delivered")
                )
                comp_rows.append({
                    "Model": model_label(m_name),
                    "Time (min)": round(sim["minutes"], 1),
                    "Traffic jams hit": sim["hotspot_hits"],
                    "Result": status_label,
                })
            st.dataframe(
                pd.DataFrame(comp_rows).style.map(
                    lambda v: style_sla_status("Compliant" if v == "On time" else ("Breached" if v else "")),
                    subset=["Result"],
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Live demo uses the saved single-seed demo checkpoints (e.g. D3QN 30.79). "
                "Official 5-seed Part A and Part B benchmarks are shown in Data & experiments."
            )


# ------------------------------------------------------------------------------
# SAVED PART A DATA, shared by tabs 2 and 3 (tab 3 must not depend on tab 2's code)
# ------------------------------------------------------------------------------
from compare.learning_view import (catalog as demo_catalog, fastest_time_policy,
                                   grid_svg, learning_history, load_policy, replay,
                                   shortest_distance_policy, validation_progress)
from compare.route_animation import animation_html

PART_A_ORDER = ("Q-Learning", "DQN", "Double DQN", "Dueling DQN", "D3QN")
record = demo_catalog()
_summary_path = BASE_DIR / "compare" / "part_a_summary.json"
part_a_summary = (json.loads(_summary_path.read_text(encoding="utf-8"))
                  if _summary_path.is_file() else {})
# Only trust the summary if it comes from the same training run as the saved checkpoints.
same_run = bool(record) and (part_a_summary.get("source_run") == record.get("source_run")
                             and part_a_summary.get("data_sha256") == record.get("data_sha256"))
comparison = part_a_summary.get("comparison", []) if same_run else []
winner = part_a_summary.get("validation_winner") if same_run else None
by_model = {row["model"]: row for row in comparison}
has_milestones = bool(record) and any(stage["kind"] == "milestone"
                                      for details in record["models"].values()
                                      for stage in details["stages"])


@st.cache_resource(show_spinner=False)
def demo_policy(model_name, filename, file_mtime_ns):
    return load_policy(model_name, {"file": filename})


def cached_demo_policy(model_name, stage):
    path = BASE_DIR / "compare" / "checkpoints" / stage["file"]
    return demo_policy(model_name, stage["file"], path.stat().st_mtime_ns)


def stage_options(model_name):
    """Saved stages in training order: before training -> milestones -> final (-> best if different)."""
    stages = [stage for stage in record["models"][model_name]["stages"]
              if (BASE_DIR / "compare" / "checkpoints" / stage["file"]).is_file()]
    final = next((s for s in stages if s["kind"] == "final"), None)
    best = next((s for s in stages if s["kind"] == "best"), None)
    ordered = sorted((s for s in stages if s["kind"] == "milestone"), key=lambda s: s["episode"])
    if final:
        ordered.append(final)
    if best and (not final or best["file"] != final["file"]):
        ordered.append(best)
    labels = []
    for stage in ordered:
        if stage["kind"] == "final":
            labels.append(("Best validated and final" if best and best["file"] == stage["file"]
                           else "Final") + f" · {stage['episode']:,} episodes")
        elif stage["kind"] == "best":
            labels.append(f"Best validated · {stage['episode']:,} episodes")
        else:
            labels.append(stage["label"])
    return ordered, labels


# ------------------------------------------------------------------------------
# TAB 2: COMPARE RESULTS  (answer first, then chart, then details on demand)
# ------------------------------------------------------------------------------
SINGLE_TUNE_DIR = BASE_DIR / "d3qn" / "result_single"
SINGLE_TUNE_MODELS = ("Dueling DQN", "D3QN")
SINGLE_TUNE_MAPS = {"seen_map_0": "Familiar traffic map",
                    "unseen_map_202": "Unfamiliar traffic map"}


def show_single_tuning_step():
    """Show Chloe's saved Part B shortlist test, without mixing it with Part A."""
    summary_path = SINGLE_TUNE_DIR / "final_test_summary.csv"
    runs_path = SINGLE_TUNE_DIR / "final_test.csv"
    validation_path = SINGLE_TUNE_DIR / "search_val.csv"
    paired_path = SINGLE_TUNE_DIR / "paired.csv"
    if not all(path.is_file() for path in (summary_path, runs_path, validation_path, paired_path)):
        st.info("The saved single-delivery tuning results are not available on this branch yet.")
        return

    summary = pd.read_csv(summary_path)
    runs = pd.read_csv(runs_path)
    validation = pd.read_csv(validation_path)
    paired = pd.read_csv(paired_path)
    required = {"map", "model", "success_rate_mean", "on_time_rate_mean",
                "avg_delivery_time_min_mean", "avg_steps_mean"}
    if not required <= set(summary.columns) or not all(
        {"Dueling DQN", "D3QN"} <= set(summary.loc[summary["map"] == map_id, "model"])
        for map_id in SINGLE_TUNE_MAPS
    ):
        st.info("The saved single-delivery tuned comparison is incomplete.")
        return

    seeds = runs["train_seed"].nunique()
    trips = int(paired.loc[paired["metric"] == "on_time", "n_trips"].iloc[0])
    st.caption("The two shortlisted designs were tuned separately. Their settings were chosen on "
               f"**validation** deliveries, then each was tested using {seeds} training seeds and "
               f"{trips} held-out deliveries per seed on each traffic map. These are single models, "
               "not voting teams.")
    rates = summary.set_index(["map", "model"])["on_time_rate_mean"]
    familiar_gap = 100 * (rates["seen_map_0", "Dueling DQN"] - rates["seen_map_0", "D3QN"])
    unfamiliar_gap = 100 * (rates["unseen_map_202", "Dueling DQN"] - rates["unseen_map_202", "D3QN"])
    st.success("Tuned **Dueling DQN** had a small on-time edge in these saved tests: "
               f"+{familiar_gap:.1f} percentage points on the familiar map and "
               f"+{unfamiliar_gap:.1f} on the unfamiliar map. "
               "Both completed all test deliveries; this does not prove Dueling DQN is always better.")

    chart = summary[summary["map"].isin(SINGLE_TUNE_MAPS)].copy()
    chart["Traffic map"] = chart["map"].map(SINGLE_TUNE_MAPS)
    chart["Orders on time (%)"] = chart["on_time_rate_mean"] * 100
    st.altair_chart(alt.Chart(chart).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", title=None, sort=list(SINGLE_TUNE_MODELS),
                axis=alt.Axis(labelLimit=180)),
        x=alt.X("Orders on time (%):Q", title="Orders on time (%)",
                scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("model:N", title=None, sort=list(SINGLE_TUNE_MODELS),
                        scale=alt.Scale(range=["#EA580C", "#CBD5E1"]), legend=None),
        row=alt.Row("Traffic map:N", title=None, sort=list(SINGLE_TUNE_MAPS.values()),
                    header=alt.Header(labelAngle=0, labelAlign="left")),
        tooltip=["Traffic map", "model", alt.Tooltip("Orders on time (%):Q", format=".1f")],
    ).properties(height=54), width="stretch")

    with st.expander("See the exact numbers and validation settings"):
        table = chart[["Traffic map", "model", "success_rate_mean", "Orders on time (%)",
                       "avg_delivery_time_min_mean", "avg_steps_mean"]].copy()
        table.columns = ["Traffic map", "Model", "Trips completed (%)", "Orders on time (%)",
                         "Avg completed trip (min)", "Avg delivery steps"]
        table["Trips completed (%)"] *= 100
        st.dataframe(table.style.format({
            "Trips completed (%)": "{:.1f}%", "Orders on time (%)": "{:.1f}%",
            "Avg completed trip (min)": "{:.1f}", "Avg delivery steps": "{:.2f}",
        }), hide_index=True, width="stretch")
        st.caption("Average trip time includes completed trips only. Both models used the same "
                   "orders and evaluation rules; the unfamiliar map tests new traffic locations.")
        if {"model", "config_id", "avg_reward", "on_time_rate"} <= set(validation.columns):
            selected = validation.loc[validation.groupby("model")["avg_reward"].idxmax(),
                                      ["model", "config_id", "avg_reward", "on_time_rate"]].copy()
            selected.columns = ["Model", "Selected setting", "Validation reward", "Validation on time (%)"]
            selected["Validation on time (%)"] *= 100
            st.markdown("**Settings selected on validation deliveries**")
            st.dataframe(selected.style.format({"Validation reward": "{:.2f}",
                                               "Validation on time (%)": "{:.1f}%"}),
                         hide_index=True, width="stretch")
        st.caption("The tuning search tried eight settings per design. The chart above reports "
                   "held-out test results, not the validation scores used to choose settings.")


with tab_compare:
    section("Which AI plans one delivery best?",
            "Saved results: every model drove the same simulated test deliveries. "
            "Changing your order in the sidebar does not change these numbers.")
    if record and all(name in by_model for name in PART_A_ORDER) and winner:
        dueling_test = by_model["Dueling DQN"]
        d3qn_test = by_model["D3QN"]
        answer_card(
            "Answer",
            f"{winner} · near tie with D3QN",
            f"Part A selected {winner} on validation deliveries. On separate test deliveries, "
            f"Dueling DQN and D3QN completed {dueling_test['delivered_pct']:.1f}% and "
            f"{d3qn_test['delivered_pct']:.1f}% of trips respectively, with {dueling_test['on_time_pct']:.1f}% "
            f"and {d3qn_test['on_time_pct']:.1f}% on time. The gap is small; this run does not "
            "prove one design is always better.",
        )
    learn_steps([
        ("Pick a design", "Five AI models are compared under the same Part A rules."),
        ("Tune", "Dueling DQN and D3QN get tuned settings and face the same held-out trips."),
    ])
    compare_steps = ("1 · Pick a design", "2 · Tune")
    compare_step = st.segmented_control("Show the evidence for", compare_steps,
                                        default=compare_steps[0], key="single_results_step") or compare_steps[0]
    if compare_step == compare_steps[1]:
        show_single_tuning_step()
    else:
        st.caption("Part A compares the five learned algorithms. Settings are shared; the shortlist "
                   "comes from validation deliveries and the results below come from test deliveries.")
        if not record:
            st.info("No saved Part A checkpoints are available for the five-model comparison.")
        elif not all(name in by_model for name in PART_A_ORDER):
            st.info("The five-model test summary is unavailable or does not match these saved checkpoints.")
        else:
            catalog_models = record.get("models", {})
            if winner and all(name in catalog_models for name in ("Dueling DQN", "D3QN")):
                duel_val = catalog_models["Dueling DQN"]["validation"]
                d3qn_val = catalog_models["D3QN"]["validation"]
                selection_note = (
                    "They tied on this measure, so the common validation reward selected Dueling DQN. "
                    if winner == "Dueling DQN" and duel_val["on_time"] == d3qn_val["on_time"]
                    else "The shortlist was selected using validation delivery, on-time rate and reward. "
                )
                st.success(
                    f"Most promising design on validation: **{winner}**. Dueling DQN and D3QN "
                    f"were very close ({duel_val['on_time'] * 100:.1f}% vs "
                    f"{d3qn_val['on_time'] * 100:.1f}% of deliveries on time). "
                    + selection_note + "Both go on to step 2."
                )
            q_learning = by_model["Q-Learning"]
            if winner in by_model:
                best = by_model[winner]
                st.markdown(
                    '<div class="kpi-grid">'
                    + html_kpi("✅", "Delivered", f"{best['delivered_pct']:.1f}%", f"{winner} · test trips", "good")
                    + html_kpi("⏱️", "On time", f"{best['on_time_pct']:.1f}%", "Compared with recorded delivery time")
                    + html_kpi("🛵", "Average delivery", f"{best['completed_trip_min']:.1f} min", "Completed trips only")
                    + html_kpi("📋", "Q-Learning delivered", f"{q_learning['delivered_pct']:.1f}%",
                               "Table-based model, for comparison", "bad")
                    + "</div>",
                    unsafe_allow_html=True,
                )

            results = pd.DataFrame([{
                "Model": name,
                "Delivered (%)": by_model[name]["delivered_pct"],
                "On time (%)": by_model[name]["on_time_pct"],
                "Avg completed delivery (min)": by_model[name]["completed_trip_min"],
            } for name in PART_A_ORDER])
            st.markdown("**All five models side by side**")
            for col, field in zip(st.columns(2, gap="medium"), ("Delivered (%)", "On time (%)")):
                with col:
                    st.caption(field)
                    base = alt.Chart(results).encode(
                        y=alt.Y("Model:N", sort=list(PART_A_ORDER), title=None,
                                axis=alt.Axis(labelLimit=170, labelFontSize=11)),
                        x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 120]),
                                axis=alt.Axis(values=list(range(0, 101, 20)))),
                        tooltip=["Model", alt.Tooltip(f"{field}:Q", format=".1f")])
                    # The chosen model is drawn in the brand colour; the others in grey.
                    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                        color=alt.condition(alt.datum.Model == (winner or ""),
                                            alt.value("#EA580C"), alt.value("#CBD5E1")))
                    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(
                        text=alt.Text(f"{field}:Q", format=".1f"))
                    st.altair_chart((bars + labels).properties(height=200), width="stretch")
            with st.expander("See the exact numbers"):
                st.dataframe(results.style.format({"Delivered (%)": "{:.1f}%", "On time (%)": "{:.1f}%",
                                                   "Avg completed delivery (min)": "{:.1f}"}),
                             hide_index=True, width="stretch")
                st.caption("**Delivered:** reached the customer within 60 moves. **On time:** simulated minutes "
                           "compared with the order's recorded delivery time (a benchmark, not a real-road "
                           "promise). **Average delivery:** completed trips only, so read it with Delivered.")

            # ---- The same five models on the order chosen in the sidebar ----
            section("Try all five on your order",
                    "Same restaurant, customer, traffic and jam cells for every model. "
                    "One trip does not decide the winner; the results above do.")
            with st.expander("Show the five routes", expanded=False):
                routes, unavailable = {}, []
                for model_name in PART_A_ORDER:
                    if model_name not in record["models"]:
                        continue
                    try:
                        stage = record["models"][model_name]["stages"][0]  # best validated checkpoint
                        routes[model_name] = replay(cached_demo_policy(model_name, stage), test_orders, primary_sim)
                    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
                        unavailable.append(f"{model_name}: {exc}")
                if unavailable:
                    st.info("Unavailable here: " + "; ".join(unavailable))
                cards = st.columns(min(3, max(1, len(routes))), gap="small")
                for index, (model_name, route) in enumerate(routes.items()):
                    is_winner = model_name == winner
                    status = "✅ Delivered" if route["delivered"] else "❌ Not delivered"
                    with cards[index % len(cards)]:
                        st.markdown(
                            f'<div style="border:2px solid {"#16a34a" if is_winner else "#e2e8f0"};border-radius:10px;'
                            'padding:10px;margin-bottom:10px">'
                            f'<div style="font-weight:700;font-size:14px;margin-bottom:4px">'
                            f'{model_name}{" · 🏆" if is_winner else ""}</div>'
                            + grid_svg(route)
                            + '<div style="font-size:12px;line-height:1.6;margin-top:8px">'
                            f'{status}<br>{route["steps"]} moves (shortest possible: {route["min_steps"]})<br>'
                            f'{route["minutes"]:.1f} simulated minutes</div></div>',
                            unsafe_allow_html=True)
                st.caption("Red cells are traffic jams: they slow the rider down but are not walls.")
                if st.toggle("Also show the two non-AI reference routes", value=False, key="show_ai_benchmarks"):
                    shortest = replay(shortest_distance_policy, test_orders, primary_sim)
                    fastest = replay(fastest_time_policy, test_orders, primary_sim)
                    for col, title, route in zip(
                        st.columns(2),
                        ("Greedy · shortest distance", "Dijkstra · fastest time (sees the whole map)"),
                        (shortest, fastest),
                    ):
                        with col:
                            st.markdown(
                                '<div style="border:1px solid #e2e8f0;border-radius:10px;padding:10px">'
                                f'<div style="font-weight:700;font-size:14px;margin-bottom:4px">{title}</div>'
                                + grid_svg(route)
                                + f'<div style="font-size:12px;margin-top:8px">{route["steps"]} moves · '
                                  f'{route["minutes"]:.1f} simulated min</div></div>',
                                unsafe_allow_html=True,
                            )

            # ---- Trust and limitations, kept together and closed by default ----
            with st.expander("How reliable is this result?"):
                seeds = len(part_a_summary.get("seeds", []))
                trips = int(part_a_summary.get("eval_episodes", 0))
                steps = int(part_a_summary.get("train_steps", 0))
                st.markdown(
                    f"- Each model was trained {seeds} times (different random seeds) for {steps:,} steps, then "
                    f"tested on {trips} deliveries per run under the same rules.\n"
                    "- The winner is picked on **validation** trips; the numbers above come from separate "
                    "**test** trips, so the pick is not graded on the data used to choose it.\n"
                    "- The test uses a different traffic-jam map from training, so it checks that the models "
                    "generalise rather than memorise one map.\n"
                    "- Data split: 64% training, 16% validation, 20% test orders. All five models get the same "
                    "training budget. Q-Learning uses a table; the other four use neural networks.\n"
                    "- Limits: times are simulated, not real roads. The team had looked at this test split "
                    "before, so it is not a completely untouched dataset.")
            st.page_link("pages/3_Data_and_Experiments.py",
                         label="See data preparation, difficult cases and detailed Part A results", icon="🔬")

# ------------------------------------------------------------------------------
# TAB 3: HOW THE AI LEARNS  (concept -> watch it -> progress charts -> details)
# ------------------------------------------------------------------------------
with tab_learning:
    section("How the AI learns",
            "Watch a saved model drive the order or custom trip you selected in the sidebar.")
    st.markdown("### How learning works")
    learn_steps([
        ("Explore", "Before training, the rider picks mostly random moves, so routes wander."),
        ("Get feedback", "Every move costs time, jams and walls cost extra, and reaching the customer earns a reward."),
        ("Improve", "After thousands of practice deliveries, it prefers the moves that paid off."),
    ])
    st.markdown("### Watch a saved model")
    st.caption("The model and training stage change the rider's decisions. Your selected order, traffic and "
               "destination set the trip. Changing the trip does not retrain the model.")
    if not record:
        st.info("No saved learning checkpoints are available for this demo.")
    else:
        # Offer only models whose saved weights load here (the neural models need PyTorch).
        model_names, unavailable = [], []
        for name in PART_A_ORDER:
            if name not in record["models"]:
                continue
            try:
                cached_demo_policy(name, record["models"][name]["stages"][0])
                model_names.append(name)
            except ImportError:
                unavailable.append(name)  # PyTorch missing: say so once, in plain words
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                st.caption(f"{name} could not be loaded: {exc}")
        if unavailable:
            st.caption(f"{', '.join(unavailable)} need PyTorch, which is missing or blocked on this computer, "
                       "so only the other models can be replayed here.")
        if not model_names:
            st.info("No saved model could be loaded here, so the learning replay is unavailable.")
            st.stop()
        col_model, col_stage = st.columns([1, 2], gap="medium")
        with col_model:
            chosen_model = st.selectbox("Model", model_names, key="learning_algorithm",
                                        index=model_names.index(winner) if winner in model_names else 0)
        stages, stage_labels = stage_options(chosen_model)
        if not stages:
            st.info("No saved checkpoint files were found for this model.")
        else:
            with col_stage:
                chosen_label = st.select_slider("Training stage", options=stage_labels,
                                                value=stage_labels[-1], key=f"learning_stage_{chosen_model}")
            chosen_stage = stages[stage_labels.index(chosen_label)]
            try:
                selected_route = replay(cached_demo_policy(chosen_model, chosen_stage), test_orders, primary_sim)
                st.iframe(animation_html(chosen_model, chosen_stage, selected_route), height=480)
            except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
                st.warning(f"This training stage could not be replayed: {exc}")

        details = record["models"][chosen_model]
        best_episode = next((s["episode"] for s in details["stages"] if s["kind"] == "best"),
                            details["stages"][0]["episode"])
        history = learning_history()
        if not history.empty:
            history = history[(history["model"] == chosen_model) &
                              (history["training_seed"] == details["selected_seed"])]
        st.markdown("### Training progress")
        if not history.empty:
            st.caption("Rolling averages over recent practice deliveries. "
                       "The orange line marks the checkpoint used in the comparison.")
            marker = alt.Chart(pd.DataFrame({"episodes": [best_episode]})).mark_rule(
                color="#ea580c", strokeDash=[4, 3]).encode(x="episodes:Q")
            ch_reward, ch_success = st.columns(2)
            with ch_reward:
                reward_plot = alt.Chart(history).mark_line(color="#2563eb").encode(
                    x=alt.X("episodes:Q", title="Practice deliveries (episodes)"),
                    y=alt.Y("mean_recent_reward:Q", title="Average reward"))
                st.altair_chart(reward_plot + marker, width="stretch")
            with ch_success:
                success_plot = alt.Chart(history).mark_line(color="#15803d").encode(
                    x=alt.X("episodes:Q", title="Practice deliveries (episodes)"),
                    y=alt.Y("recent_success:Q", title="Delivery success", axis=alt.Axis(format="%")))
                st.altair_chart(success_plot + marker, width="stretch")
        else:
            st.info("No recorded training history is available for this model.")

        measured = validation_progress()
        if not measured.empty:
            measured = measured[(measured["model"] == chosen_model) &
                                (measured["training_seed"] == details["selected_seed"])].sort_values("episode")
        if len(measured) > 1:
            with st.expander("Validation score at each saved stage"):
                st.caption("Each point replays the same validation deliveries. Delivery time counts "
                           "successful trips only, so read it together with delivery success.")
                best_line = alt.Chart(pd.DataFrame({"episode": [best_episode]})).mark_rule(
                    color="#ea580c", strokeDash=[4, 3]).encode(x="episode:Q")
                metric_specs = (
                    ("reward", "Average reward", "#2563eb"),
                    ("delivered", "Delivery success", "#15803d"),
                    ("delivery_min", "Completed-delivery time (min)", "#7c3aed"),
                    ("steps", "Average moves", "#d97706"),
                )
                for pair in (metric_specs[:2], metric_specs[2:]):
                    for col, (field, title, color) in zip(st.columns(2), pair):
                        with col:
                            line = alt.Chart(measured).mark_line(point=True, color=color).encode(
                                x=alt.X("episode:Q", title="Practice deliveries (episodes)"),
                                y=alt.Y(f"{field}:Q", title=title))
                            st.altair_chart(line + best_line, width="stretch")

        st.markdown("### What was saved")
        final_stage = next((s for s in details["stages"] if s["kind"] == "final"), None)
        best_stage = next((s for s in details["stages"] if s["kind"] == "best"), None)
        if best_stage and final_stage:
            same_file = best_stage["file"] == final_stage["file"]
            st.caption(f"Best validated: episode {best_stage['episode']:,}. Final: episode "
                       f"{final_stage['episode']:,}. "
                       + ("They are the same saved weights in this run."
                          if same_file else "They are different saved weights."))
        with st.expander("About these checkpoints"):
            validation = details["validation"]
            st.markdown(
                f"- **Final validation result for {chosen_model}:** {validation['delivered']:.1%} delivered, "
                f"{validation['elapsed_min']:.1f} simulated minutes and {validation['steps']:.1f} moves on average.\n"
                "- The checkpoint used in the comparison is the one with the best validation delivery rate, "
                "then on-time rate, then reward.\n"
                "- Training curves come from practice deliveries; validation uses separate trips. More practice "
                "does not always mean a better route, which is why validation picks the checkpoint.\n"
                + ("- Only real saved stages can be replayed. "
                   if has_milestones else
                   "- This run saved final weights only, so earlier stages cannot be replayed. ")
                + "SARSA is not offered because this project has no SARSA model or checkpoint.")
        st.markdown("### More details")
        st.page_link("pages/3_Data_and_Experiments.py",
                     label="See tuning, test results and difficult cases", icon="🔬")
