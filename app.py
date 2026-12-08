"""
Food Delivery Route AI — Page 1 (One delivery)

Minimalist, low-button layout: clean underline tabs, 2 dropdowns on Try a Route,
all-model visual comparison with popover filter, and Live Race + AI Brain playback.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import urllib.request

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st

from compare.learning_view import (
    catalog as demo_catalog,
    fastest_time_policy,
    grid_svg,
    learning_history,
    load_policy,
    random_baseline_policy,
    replay,
    shortest_distance_policy,
    validation_progress,
)
from compare.route_animation import animation_html, race_animation_html
from env import DeliveryEnv, TRAFFIC_MAP, WEATHER_MAP, haversine_km
from evaluate import greedy_policy
from shared import split_orders, split_orders_single_3way
from ui_cache import app_versions, fetch_osrm_road_cached, read_csv, route_result
from ui_shared import (
    answer_card,
    apply_theme,
    html_kpi,
    leaflet_rider_js,
    learn_steps,
    page_hero,
    section_title,
    sidebar_header,
    split_trip_label,
    step_nav_footer,
    step_progress_bar,
    trip_chip_html,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset_clean.csv"
QL_RESULT_DIR = BASE_DIR / "q_learning" / "result"
DQN_RESULT_DIR = BASE_DIR / "dqn" / "result"
D3QN_RESULT_DIR = BASE_DIR / "d3qn" / "result"
SINGLE_TUNE_DIR = BASE_DIR / "d3qn" / "result_single"

RESOURCE_VERSIONS = app_versions(
    BASE_DIR,
    ("q_learning/result", "dqn/result", "d3qn/result", "compare/checkpoints"),
)

CUSTOM_TARGET_MIN = 45.0
PART_A_ORDER = ("Q-Learning", "DQN", "Double DQN", "D3QN", "Dueling DQN")  # fixed display order
SINGLE_TUNE_MODELS = ("Dueling DQN", "D3QN")
SINGLE_TUNE_MAPS = {
    "seen_map_0": "Familiar traffic map",
    "unseen_map_202": "Unfamiliar traffic map",
}
SCENARIO_PRESETS = {
    # "Test trip #N" is the seed of one of the 500 held-out test trips (not the dataset's order ID,
    # which the Trip details panel shows).
    "🔥 Rush Hour Storm (Test trip #17 · 12 moves)": 17,
    "🌫️ Cross-Town Jam (Test trip #340 · 16 moves)": 340,
    "☀️ Long City Trip (Test trip #330 · 17 moves)": 330,
    "🎛️ Browse 500 orders / Custom…": None,
}

CITY_PREFIX_MAP = {
    "MUM": "Mumbai", "BANG": "Bangalore", "PUNE": "Pune", "HYD": "Hyderabad",
    "KOL": "Kolkata", "CHEN": "Chennai", "JAP": "Jaipur", "COIMB": "Coimbatore",
    "INDO": "Indore", "KOC": "Kochi", "LUDH": "Ludhiana", "DEH": "Dehradun",
    "MYS": "Mysore", "AGR": "Agra", "ALH": "Allahabad", "AURG": "Aurangabad",
    "BHP": "Bhopal", "GOA": "Goa", "KNPR": "Kanpur", "KNP": "Kanpur",
    "RANCHI": "Ranchi", "SUR": "Surat", "VAD": "Vadodara",
}

TRAFFIC_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER_LABELS = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
WEATHER_ICONS = {0: "☀️", 1: "🌬️", 2: "🌫️", 3: "⛈️"}
TRAFFIC_ICONS = {0: "🟢", 1: "🟡", 2: "🟠", 3: "🔴"}

TRIP_PRESETS = {
    "Short": {"start": (4, 3), "dest": (6, 6)},
    "Medium": {"start": (2, 1), "dest": (7, 6)},
    "Cross-town": {"start": (0, 0), "dest": (9, 9)},
}

ROUTE_STYLES = {
    "Direct Route (Baseline)": {"color": "#A21CAF", "weight": 5.5, "dash": "10, 7"},
    "Fastest-Time Planner": {"color": "#475569", "weight": 3.5, "dash": "4, 4"},
}

MODEL_INFO = {
    "Dueling DQN": ("Dueling DQN", "Separates how busy an area is from which turn is best, dodging jams cleanly."),
    "D3QN": ("D3QN", "Adds a double-check rule to Dueling DQN for steadier route choices."),
    "Double DQN": ("Double DQN", "Double-checks its own turn estimates to avoid over-optimistic shortcuts."),
    "DQN": ("DQN", "Standard neural network that learns turns from nearby traffic."),
    "Q-Learning": ("Q-Learning", "Simple memory table — fast, but struggles on unfamiliar traffic maps."),
    "Direct Route (Baseline)": ("Greedy (Straight)", "Walks straight row-first then column-first, ignoring traffic jams."),
    "Fastest-Time Planner": ("Dijkstra (Oracle)", "Fastest possible route in minutes — sees the entire traffic map ahead of time."),
}


def model_label(name: str) -> str:
    return MODEL_INFO.get(name, (name, ""))[0]


st.set_page_config(page_title="Delivery Route RL · One delivery", page_icon="🛵", layout="wide")
apply_theme()


def style_status(val: str) -> str:
    if val == "On time":
        return "color: #15803D; background-color: #DCFCE7; font-weight: 600;"
    if val in ("Late", "Not reached"):
        return "color: #B91C1C; background-color: #FEE2E2; font-weight: 600;"
    return "color: #334155;"


def load_orders_with_metadata(csv_path: Path) -> pd.DataFrame:
    df = read_csv(csv_path).copy()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()

    df["traffic"] = df["Road_traffic_density"].map(TRAFFIC_MAP)
    df["weather"] = df["Weather_conditions"].str.split().str[-1].map(WEATHER_MAP)
    df["multi"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce")
    tt_col = next(c for c in df.columns if c.lower().replace(" ", "").startswith("time_taken"))
    df["time_taken"] = pd.to_numeric(df[tt_col].astype(str).str.extract(r"(\d+)")[0])
    coords = [
        "Restaurant_latitude", "Restaurant_longitude",
        "Delivery_location_latitude", "Delivery_location_longitude",
    ]
    for c in coords:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["distance_km"] = haversine_km(df[coords[0]], df[coords[1]], df[coords[2]], df[coords[3]])
    df = df.dropna(subset=["traffic", "weather", "multi", "time_taken", "distance_km"])
    df = df[(df[coords].abs() > 1).all(axis=1)]
    df = df[df["distance_km"] < 50]
    prefixes = df["Delivery_person_ID"].astype(str).str.extract(r"^([A-Z]+?)RES")[0]
    df["city_name"] = prefixes.map(CITY_PREFIX_MAP).fillna(prefixes.str.title()).fillna("Urban")
    return df.reset_index(drop=True)


@st.cache_resource(max_entries=2)
def load_system_resources(versions):
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset missing at {DATA_PATH}. Run `python clean_data.py` first.")

    full_df = load_orders_with_metadata(DATA_PATH)
    orders = full_df[["distance_km", "traffic", "weather", "multi", "time_taken"]].copy()
    orders["traffic"] = orders["traffic"].astype(int)
    orders["weather"] = orders["weather"].astype(int)
    orders["multi"] = orders["multi"].astype(int)
    train_orders, _, test_orders, _ = split_orders_single_3way(orders)
    _, test_meta = split_orders(full_df)

    catalog_rows = []
    for seed in range(500):
        rng = np.random.default_rng(seed)
        row = test_meta.iloc[int(rng.integers(len(test_meta)))]
        catalog_rows.append({
            "seed": seed,
            "order_id": str(row.get("ID", f"ORD-{seed:03d}")),
            "city": str(row.get("city_name", "Urban")),
            "area_type": str(row.get("City", "Metropolitan")),
            "traffic_code": int(row["traffic"]),
            "traffic_label": TRAFFIC_LABELS.get(int(row["traffic"]), "Medium"),
            "weather_code": int(row["weather"]),
            "weather_label": WEATHER_LABELS.get(int(row["weather"]), "Clear"),
            "order_type": str(row.get("Type_of_order", "Meal")).strip(),
            "vehicle_type": str(row.get("Type_of_vehicle", "motorcycle")).strip().title(),
            "rider_rating": float(row.get("Delivery_person_Ratings", 4.6)),
            "distance_km": round(float(row["distance_km"]), 2),
            "target_min": float(row["time_taken"]),
            "rest_lat": float(row["Restaurant_latitude"]),
            "rest_lon": float(row["Restaurant_longitude"]),
            "cust_lat": float(row["Delivery_location_latitude"]),
            "cust_lon": float(row["Delivery_location_longitude"]),
        })
    catalog_df = pd.DataFrame(catalog_rows)

    # Record available checkpoint specs only — actual weights load lazily on first use.
    policy_specs = {}
    comparison = demo_catalog() or {}
    models_meta = comparison.get("models", {})
    for name in ("Dueling DQN", "D3QN", "Double DQN", "DQN", "Q-Learning"):
        stages = models_meta.get(name, {}).get("stages", [])
        best_stage = next((s for s in stages if s.get("kind") == "best"), stages[0] if stages else None)
        if best_stage and (BASE_DIR / "compare" / "checkpoints" / best_stage["file"]).is_file():
            policy_specs[name] = ("demo", best_stage["file"])
    if "D3QN" not in policy_specs and (D3QN_RESULT_DIR / "d3qn_model_best.pt").is_file():
        policy_specs["D3QN"] = ("legacy_d3qn", str(D3QN_RESULT_DIR / "d3qn_model_best.pt"))
    if "DQN" not in policy_specs and (DQN_RESULT_DIR / "dqn_model_v3.pt").is_file():
        policy_specs["DQN"] = ("legacy_dqn", str(DQN_RESULT_DIR / "dqn_model_v3.pt"))
    if "Q-Learning" not in policy_specs and (QL_RESULT_DIR / "ql_model_best.pkl").is_file():
        policy_specs["Q-Learning"] = ("legacy_ql", str(QL_RESULT_DIR / "ql_model_best.pkl"))
    policy_specs["Direct Route (Baseline)"] = ("builtin", "greedy")
    policy_specs["Fastest-Time Planner"] = ("builtin", "planner")
    return train_orders, test_orders, catalog_df, policy_specs


@st.cache_resource(show_spinner=False, max_entries=16)
def _load_single_policy(name: str, kind: str, target: str, versions):
    if kind == "builtin":
        # Same fastest-time Dijkstra as the "Dijkstra (Oracle)" grid card, so the label means one thing.
        return greedy_policy if target == "greedy" else fastest_time_policy
    if kind == "demo":
        return load_policy(name, {"file": target})
    if kind == "legacy_d3qn":
        from d3qn.d3qn_pipeline import load_best_d3qn, make_d3qn_policy
        return make_d3qn_policy(load_best_d3qn(Path(target)))
    if kind == "legacy_dqn":
        import torch
        from dqn.dqn_v2 import QNetwork as QNetV2
        from dqn.dqn_v3 import OBS_DIM_V3, dqn_policy_v3
        net = QNetV2(obs_dim=OBS_DIM_V3)
        net.load_state_dict(torch.load(Path(target), map_location="cpu", weights_only=True))
        net.eval()
        return dqn_policy_v3(net)
    from q_learning.q_learning_pipeline import TabularQLearningAgent, make_ql_policy
    return make_ql_policy(TabularQLearningAgent.load(Path(target)))


def get_policy(name: str):
    kind, target = policy_specs[name]
    return _load_single_policy(name, kind, target, RESOURCE_VERSIONS)


def simulate_single_episode(model_name: str, test_orders, seed: int, custom_cfg=None, train_max_km=None):
    if train_max_km is None and "train_orders" in globals():
        train_max_km = float(train_orders["distance_km"].quantile(0.95))
    request = dict(model=model_name, seed=seed, custom=custom_cfg, scale=train_max_km)
    return route_result(
        "single-trip", RESOURCE_VERSIONS, request,
        lambda: _simulate_single_episode(get_policy(model_name), test_orders, seed, custom_cfg, train_max_km),
    )


def _simulate_single_episode(policy_fn, test_orders, seed: int, custom_cfg=None, train_max_km=None):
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
        env.benchmark_min = CUSTOM_TARGET_MIN
        env.steps = 0
        env.elapsed_min = 0.0

    start_pos, dest_pos = env.pos, env.dest
    manhattan_dist = abs(start_pos[0] - dest_pos[0]) + abs(start_pos[1] - dest_pos[1])
    path = [env.pos]
    total_reward, hotspot_hits, done = 0.0, 0, False
    info = {"delivered": False, "steps": 0, "elapsed_min": 0.0}

    while not done:
        a = int(policy_fn(env))
        _, r, term, trunc, info = env.step(a)
        total_reward += r
        path.append(env.pos)
        if env.hotspots[env.pos]:
            hotspot_hits += 1
        done = term or trunc

    target_min = round(float(env.benchmark_min), 1)
    delivered = bool(info["delivered"])
    return {
        "env": env,
        "start": start_pos,
        "dest": dest_pos,
        "path": path,
        "reward": round(total_reward, 2),
        "steps": int(info["steps"]),
        "min_steps": int(manhattan_dist),
        "minutes": round(float(info["elapsed_min"]), 1),
        "target_min": target_min,
        "delivered": delivered,
        "on_time": delivered and (float(info["elapsed_min"]) <= target_min),
        "hotspot_hits": hotspot_hits,
    }


def grid_to_gps_mapper(start_rc, dest_rc, rest_lat, rest_lon, cust_lat, cust_lon):
    sr, sc = start_rc
    dr, dc = dest_rc
    z_g = complex(dc - sc, -(dr - sr))
    if abs(z_g) < 1e-6:
        z_g = complex(3.0, 0.0)
    z_gps = complex(cust_lon - rest_lon, cust_lat - rest_lat)
    scale_rot = z_gps / z_g

    def to_latlon(r: float, c: float):
        offset = complex(c - sc, -(r - sr)) * scale_rot
        return float(rest_lat + offset.imag), float(rest_lon + offset.real)

    return to_latlon


def extract_route_waypoints(path, to_latlon, rest_lat, rest_lon, cust_lat, cust_lon, delivered: bool = True):
    end_pt = [cust_lat, cust_lon] if delivered else list(to_latlon(*path[-1]))
    if len(path) <= 2:
        return [[rest_lat, rest_lon], end_pt]

    corners = [
        path[i] for i in range(1, len(path) - 1)
        if (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        != (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    ]
    if not corners:
        chosen = [path[len(path) // 2]]
    elif len(corners) <= 4:
        chosen = corners
    else:
        idxs = np.linspace(0, len(corners) - 1, 4, dtype=int)
        chosen = [corners[int(i)] for i in dict.fromkeys(idxs)]

    waypoints = [[rest_lat, rest_lon]]
    for r, c in chosen:
        lat, lon = to_latlon(r, c)
        waypoints.append([lat, lon])
    waypoints.append(end_pt)
    return waypoints


def _fetch_osrm_http(waypoints_tuple):
    return fetch_osrm_road_cached(waypoints_tuple, timeout=8.0)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_osrm_road_geometry(waypoints_tuple):
    return _fetch_osrm_http(waypoints_tuple)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_osrm_batch(waypoints_list):
    if len(waypoints_list) <= 1:
        return [_fetch_osrm_http(w) for w in waypoints_list]
    with ThreadPoolExecutor(max_workers=len(waypoints_list)) as pool:
        return list(pool.map(_fetch_osrm_http, waypoints_list))


def make_pin_icon(symbol: str, label: str, bg_color: str, border_color: str) -> folium.DivIcon:
    html = f"""
    <div style="
        display: inline-flex; align-items: center; gap: 4px;
        background: {bg_color}; color: #FFFFFF; border: 2px solid {border_color};
        border-radius: 16px; padding: 3px 9px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        font-size: 11.5px; font-weight: 700; white-space: nowrap;
        box-shadow: 0 2px 5px rgba(15,23,42,0.28); transform: translate(-50%, -50%);
    ">
        <span style="font-size: 13px;">{symbol}</span><span>{label}</span>
    </div>
    """
    return folium.DivIcon(html=html, icon_size=(120, 28), icon_anchor=(60, 14))


def build_route_map(order_meta: dict, sims: dict, primary_model: str, show_baseline: bool = True):
    if not show_baseline:
        sims = {primary_model: sims[primary_model]}
    first_sim = sims[primary_model]
    env = first_sim["env"]
    custom_map = order_meta["order_id"] == "Custom"
    order_label = "Custom trip" if custom_map else f"Order #{order_meta['order_id']}"
    sr, sc = first_sim["start"]
    dr, dc = first_sim["dest"]

    rest_lat, rest_lon = order_meta["rest_lat"], order_meta["rest_lon"]
    cust_lat, cust_lon = order_meta["cust_lat"], order_meta["cust_lon"]
    to_latlon = grid_to_gps_mapper((sr, sc), (dr, dc), rest_lat, rest_lon, cust_lat, cust_lon)

    m = folium.Map(
        location=[(rest_lat + cust_lat) / 2.0, (rest_lon + cust_lon) / 2.0],
        zoom_start=13, tiles="OpenStreetMap", control_scale=True, scrollWheelZoom=False,
    )

    min_r, max_r = max(0, min(sr, dr) - 1), min(env.n - 1, max(sr, dr) + 1)
    min_c, max_c = max(0, min(sc, dc) - 1), min(env.n - 1, max(sc, dc) + 1)
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            if env.hotspots[r, c] and (r, c) != (sr, sc) and (r, c) != (dr, dc):
                h_lat, h_lon = to_latlon(r, c)
                folium.Marker(
                    location=[h_lat, h_lon],
                    tooltip="Traffic jam zone (2× slower)",
                    icon=folium.DivIcon(
                        html="""
                        <div style="
                            width: 22px; height: 22px; background: rgba(245, 158, 11, 0.92);
                            color: #FFFFFF; border: 2px solid #B45309; border-radius: 50%;
                            display: flex; align-items: center; justify-content: center;
                            font-size: 11px; font-weight: 700; box-shadow: 0 1px 4px rgba(0,0,0,0.25);
                            transform: translate(-50%, -50%);
                        ">!</div>
                        """,
                        icon_size=(22, 22), icon_anchor=(11, 11),
                    ),
                ).add_to(m)

    all_lats, all_lons = [rest_lat, cust_lat], [rest_lon, cust_lon]
    ordered_names = [primary_model] + [k for k in sims if k != primary_model]
    waypoints_by_model = {
        m_name: tuple(
            tuple(pt)
            for pt in extract_route_waypoints(
                sims[m_name]["path"], to_latlon, rest_lat, rest_lon, cust_lat, cust_lon,
                delivered=sims[m_name]["delivered"],
            )
        )
        for m_name in ordered_names
    }
    road_by_model = dict(
        zip(ordered_names, fetch_osrm_batch(tuple(waypoints_by_model[m] for m in ordered_names)))
    )

    for model_name in ordered_names:
        sim = sims[model_name]
        is_primary = model_name == primary_model
        style = ROUTE_STYLES.get(model_name, {"color": "#2563EB", "weight": 4.6, "dash": None})
        color = "#2563EB" if is_primary else style["color"]
        weight = 4.6 if is_primary else style["weight"]
        dash = None if is_primary else style["dash"]

        road_coords = road_by_model[model_name]
        for lat, lon in road_coords:
            all_lats.append(lat)
            all_lons.append(lon)

        if not is_primary:
            folium.PolyLine(
                locations=road_coords, color="#FFFFFF", weight=weight + 3,
                opacity=0.98, dash_array=dash, interactive=False,
            ).add_to(m)

        route_tip = (
            f"{model_label(model_name)} · {sim['minutes']:.1f} min"
            if sim["delivered"] else f"{model_label(model_name)} · did not arrive"
        )
        folium.PolyLine(
            locations=road_coords, color=color, weight=weight,
            opacity=0.92 if is_primary else 1.0, dash_array=dash, tooltip=route_tip,
        ).add_to(m)

    folium.Marker(
        location=[rest_lat, rest_lon], tooltip=f"Restaurant · {order_label}",
        icon=make_pin_icon("🏪", "Restaurant", "#15803D", "#14532D"),
    ).add_to(m)

    if not first_sim["delivered"]:
        stop_lat, stop_lon = to_latlon(*first_sim["path"][-1])
        all_lats.append(stop_lat)
        all_lons.append(stop_lon)
        folium.Marker(
            location=[stop_lat, stop_lon],
            tooltip=f"Rider stopped here after {first_sim['steps']} moves",
            icon=make_pin_icon("🛑", "Stopped here", "#EA580C", "#9A3412"),
        ).add_to(m)
        folium.Marker(
            location=[cust_lat, cust_lon],
            tooltip=f"Customer ({order_label}) · not reached",
            icon=make_pin_icon("🏠", "Customer · not reached", "#DC2626", "#7F1D1D"),
        ).add_to(m)
    else:
        bg_c = "#1D4ED8" if first_sim["on_time"] else "#DC2626"
        bd_c = "#1E3A8A" if first_sim["on_time"] else "#7F1D1D"
        folium.Marker(
            location=[cust_lat, cust_lon],
            tooltip=f"Customer ({order_label}) · {first_sim['minutes']:.1f} min",
            icon=make_pin_icon("🏠", f"Customer · {first_sim['minutes']:.0f} min", bg_c, bd_c),
        ).add_to(m)

    pad_lat = max((max(all_lats) - min(all_lats)) * 0.16, 0.003)
    pad_lon = max((max(all_lons) - min(all_lons)) * 0.16, 0.003)
    fit_box = [
        [min(all_lats) - pad_lat, min(all_lons) - pad_lon],
        [max(all_lats) + pad_lat, max(all_lons) + pad_lon],
    ]
    m.fit_bounds(fit_box)

    map_var = m.get_name()
    greedy_legend = (
        "'<div style=\"display:flex;align-items:center;gap:7px;\">' +"
        "'<span style=\"display:inline-block;width:18px;height:0;border-top:4px dashed #A21CAF;\"></span>' +"
        "'<span>Greedy baseline (ignores jams)</span>' +"
        "'</div>' +"
    ) if "Direct Route (Baseline)" in sims and primary_model != "Direct Route (Baseline)" else ""
    leaflet_js = f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = window["{map_var}"];
        if (mapObj && typeof L !== "undefined") {{
            var fitBox = {json.dumps(fit_box)};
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
            legend.onAdd = function() {{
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
                    '<div style="font-weight:700;margin-bottom:3px;color:#1E293B;font-size:12px;">Map key</div>' +
                    '<div style="display:flex;align-items:center;gap:7px;">' +
                        '<span style="display:inline-block;width:18px;height:3.5px;background:#2563EB;border-radius:2px;"></span>' +
                        '<span>RL agent route</span>' +
                    '</div>' +
                    {greedy_legend}
                    '<div style="display:flex;align-items:center;gap:6px;margin-top:3px;">' +
                        '<span>🏪 Restaurant</span><span>&middot;</span><span>🏠 Customer</span><span>&middot;</span>' +
                        '<span style="display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;background:#F59E0B;color:#fff;border-radius:50%;font-size:9px;font-weight:700;">!</span>' +
                        '<span>Jam</span>' +
                    '</div>';
                return div;
            }};
            legend.addTo(mapObj);
        }}
    }});
    </script>
    """
    m.get_root().html.add_child(folium.Element(leaflet_js))
    primary_anim = {
        "name": model_label(primary_model),
        "coords": road_by_model[primary_model],
        "minutes": float(first_sim["minutes"]),
        "color": "#2563EB",
    }
    baseline_anim = None
    if "Direct Route (Baseline)" in road_by_model and primary_model != "Direct Route (Baseline)":
        baseline_anim = {
            "name": "Greedy",
            "coords": road_by_model["Direct Route (Baseline)"],
            "minutes": float(sims["Direct Route (Baseline)"]["minutes"]),
            "color": "#A21CAF",
        }
    m.get_root().html.add_child(folium.Element(leaflet_rider_js(map_var, primary_anim, baseline_anim)))
    return m


@st.cache_data(show_spinner=False, max_entries=32, ttl=3600)
def cached_map_html(versions, cache_key, _order_meta, _sims, primary_model: str, show_baseline: bool = True) -> str:
    return build_route_map(_order_meta, _sims, primary_model, show_baseline).get_root().render()


@st.cache_data(show_spinner=False, max_entries=4)
def cached_part_a_summary(versions):
    p = BASE_DIR / "compare" / "part_a_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


@st.cache_data(show_spinner=False, max_entries=4)
def cached_learning_history(versions):
    return learning_history()


# ==============================================================================
# PURE NAVIGATION SIDEBAR + LOAD RESOURCES
# ==============================================================================
with st.sidebar:
    sidebar_header("app.py")

try:
    with st.spinner("Loading delivery data..."):
        train_orders, test_orders, catalog_df, policy_specs = load_system_resources(RESOURCE_VERSIONS)
except Exception as exc:
    st.error(f"Failed to load dataset or model checkpoints: {exc}")
    st.stop()

record = demo_catalog()
part_a_summary = cached_part_a_summary(RESOURCE_VERSIONS)
same_run = bool(record) and (
    part_a_summary.get("source_run") == record.get("source_run")
    and part_a_summary.get("data_sha256") == record.get("data_sha256")
)
comparison = part_a_summary.get("comparison", []) if same_run else []
winner = part_a_summary.get("validation_winner") if same_run else None
by_model = {row["model"]: row for row in comparison}
# Neural agents whose test on-time rates sit within this many points are treated as tied
# (no single "winner" is highlighted then).
TIE_POINTS = 2.0
_neural_on_time = [by_model[n]["on_time_pct"] for n in PART_A_ORDER if n != "Q-Learning" and n in by_model]
neural_tied = len(_neural_on_time) > 1 and max(_neural_on_time) - min(_neural_on_time) <= TIE_POINTS
# Best neural agent on the test on-time rate: the Bottom-line headline and the orange bar both use it.
test_leader = max(
    (n for n in PART_A_ORDER if n != "Q-Learning" and n in by_model),
    key=lambda n: by_model[n]["on_time_pct"], default=None,
)

policy_names = [name for name in PART_A_ORDER if name in policy_specs] or ["Fastest-Time Planner"]
default_model = winner if winner in policy_names else policy_names[0]

P1_STEPS = ("Try a Route", "Compare Agents", "How Agents Work")
P1_BENCH_VIEWS = (
    "Part A · All 5 RL agents (unseen map)",
    "Part B · Top 2 after tuning (Dueling DQN vs. D3QN)",
)

st.session_state.setdefault("p1_step", 0)
st.session_state.setdefault("p1_preset_name", list(SCENARIO_PRESETS)[0])
st.session_state.setdefault("p1_selected_seed", 17)
if st.session_state["p1_preset_name"] not in SCENARIO_PRESETS:
    # A session saved under an older preset label: re-attach it to the preset with the same seed.
    _seed = st.session_state["p1_selected_seed"]
    st.session_state["p1_preset_name"] = next(
        (k for k, v in SCENARIO_PRESETS.items() if v == _seed and not st.session_state.get("p1_custom_cfg", {}).get("use_custom")),
        list(SCENARIO_PRESETS)[-1],
    )
st.session_state.setdefault("p1_custom_cfg", {"use_custom": False, "hotspot_frac": 0.15})
st.session_state.setdefault("p1_primary_model", default_model)
st.session_state.setdefault("p1_view_mode", "🗺️ Street map")
st.session_state.setdefault("p1_show_greedy", True)
st.session_state.setdefault("p1_trip_ui", {
    "mode": "Browse 500 real Zomato orders", "city": "All cities", "traffic_filter": "All",
    "traffic": 3, "weather": 0, "jam_pct": 15, "distance": list(TRIP_PRESETS)[1],
})
st.session_state.setdefault("p1_bench_view", P1_BENCH_VIEWS[0])
# One fixed display order for every agent list on this page (picker chips and grid cards).
ALL_VISUAL_OPTIONS = [
    "Q-Learning", "DQN", "Double DQN", "D3QN", "Dueling DQN",
    "Dijkstra (Oracle)", "Greedy (Straight)", "Random",
]


def in_display_order(names) -> list:
    """Return the chosen agents sorted into ALL_VISUAL_OPTIONS order (unknown names dropped)."""
    chosen = set(names)
    return [n for n in ALL_VISUAL_OPTIONS if n in chosen]


st.session_state.setdefault("p1_visual_models", list(ALL_VISUAL_OPTIONS))
st.session_state.setdefault("p1_learn_mode_val", "⚔️ Race any 2 agents")
st.session_state.setdefault("p1_race_left_val", "Greedy (Straight)")
st.session_state.setdefault("p1_race_right_val", "Dueling DQN")
st.session_state.setdefault("p1_slider_model_val", default_model)


@st.cache_resource(show_spinner=False, max_entries=32)
def demo_policy(model_name, filename, versions):
    return load_policy(model_name, {"file": filename})


def cached_demo_policy(model_name, stage):
    return demo_policy(model_name, stage["file"], RESOURCE_VERSIONS)


def stage_options(model_name):
    stages = [
        stage for stage in record["models"][model_name]["stages"]
        if (BASE_DIR / "compare" / "checkpoints" / stage["file"]).is_file()
    ]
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
            labels.append(f"Fully trained · {stage['episode']:,} trips")
        elif stage["kind"] == "best":
            labels.append(f"Best saved · {stage['episode']:,} trips")
        else:
            labels.append(stage["label"].replace("episodes", "trips"))
    return ordered, labels




def _active_scenario_sim():
    return simulate_single_episode(
        st.session_state["p1_primary_model"],
        test_orders,
        int(st.session_state["p1_selected_seed"]),
        st.session_state["p1_custom_cfg"],
    )


def cached_replay(model_name, stage=None, include_brain: bool = False):
    ref_map = {
        "shortest": shortest_distance_policy,
        "fastest": fastest_time_policy,
        "random": random_baseline_policy,
    }
    request = dict(
        model=model_name, stage=stage, include_brain=include_brain,
        seed=int(st.session_state["p1_selected_seed"]),
        custom=st.session_state["p1_custom_cfg"],
        primary_model=st.session_state["p1_primary_model"],
    )

    def compute():
        policy = cached_demo_policy(model_name, stage) if stage is not None else ref_map[model_name]
        return replay(policy, test_orders, _active_scenario_sim(), include_brain=include_brain)

    return route_result("single-replay", RESOURCE_VERSIONS, request, compute)


def _get_visual_route(name: str, include_brain: bool = False):
    if name == "Greedy (Straight)":
        return cached_replay("shortest", include_brain=include_brain)
    if name == "Dijkstra (Oracle)":
        return cached_replay("fastest", include_brain=include_brain)
    if name == "Random":
        return cached_replay("random", include_brain=include_brain)
    if record and name in record["models"]:
        stages = record["models"][name]["stages"]
        stage = next((s for s in stages if s.get("kind") == "best"), stages[0])
        return cached_replay(name, stage, include_brain=include_brain)
    return None


# ==============================================================================
# POP-UP DIALOGS (KEEP THE MAIN SCREEN COMPLETELY CLUTTER-FREE)
# ==============================================================================
@st.dialog("Customize delivery trip", width="medium", icon="⚙️")
def p1_trip_dialog():
    cur_preset = st.session_state["p1_preset_name"]
    preset_opts = list(SCENARIO_PRESETS)
    preset_pick = st.selectbox(
        "Delivery scenario",
        preset_opts,
        index=preset_opts.index(cur_preset) if cur_preset in preset_opts else 0,
    )
    c_a, c_v = st.columns(2)
    cur_model = st.session_state["p1_primary_model"]
    chosen_model = c_a.selectbox(
        "RL agent",
        policy_names,
        index=policy_names.index(cur_model) if cur_model in policy_names else 0,
        format_func=model_label,
    )
    view_opts = ["🗺️ Street map", "🎮 Live moving grid"]
    cur_view = st.session_state["p1_view_mode"]
    chosen_view = c_v.selectbox(
        "Display view",
        view_opts,
        index=view_opts.index(cur_view) if cur_view in view_opts else 0,
    )
    show_greedy = st.checkbox(
        "Show Greedy route on street map",
        value=bool(st.session_state["p1_show_greedy"]),
        help="The dashed purple line. The Greedy comparison numbers stay either way.",
    )

    # Custom-trip widgets reopen with whatever was last applied (not hard-coded defaults), so
    # changing only the view or agent doesn't wipe a custom scenario.
    ui = st.session_state["p1_trip_ui"]
    if SCENARIO_PRESETS[preset_pick] is not None:
        sel_seed = SCENARIO_PRESETS[preset_pick]
        new_cfg = {"use_custom": False, "hotspot_frac": 0.15}
    else:
        st.divider()
        mode_opts = ["Browse 500 real Zomato orders", "Make my own traffic & weather"]
        cust_mode = st.radio(
            "Build custom trip",
            mode_opts,
            index=mode_opts.index(ui["mode"]) if ui["mode"] in mode_opts else 0,
            horizontal=True,
            label_visibility="collapsed",
        )
        ui_new = {"mode": cust_mode}
        if cust_mode == "Browse 500 real Zomato orders":
            fc1, fc2 = st.columns(2)
            city_opts = ["All cities"] + sorted(catalog_df["city"].unique().tolist())
            traf_opts = ["All", "Low", "Medium", "High", "Jam"]
            sel_city = fc1.selectbox("City", city_opts, index=city_opts.index(ui["city"]) if ui["city"] in city_opts else 0)
            sel_traf = fc2.selectbox("Traffic", traf_opts, index=traf_opts.index(ui["traffic_filter"]) if ui["traffic_filter"] in traf_opts else 0)
            filtered = catalog_df.copy()
            if sel_city != "All cities":
                filtered = filtered[filtered["city"] == sel_city]
            if sel_traf != "All":
                filtered = filtered[filtered["traffic_label"] == sel_traf]
            if filtered.empty:
                filtered = catalog_df.copy()
            opts = filtered["seed"].tolist()
            lbls = {
                r["seed"]: f"#{r['order_id']} · {r['city']} · {r['distance_km']} km ({r['traffic_label']})"
                for _, r in filtered.iterrows()
            }
            cur_seed = int(st.session_state["p1_selected_seed"])
            sel_seed = int(st.selectbox(
                f"Order ({len(opts)})", opts,
                index=opts.index(cur_seed) if cur_seed in opts else 0,
                format_func=lambda s: lbls[s],
            ))
            new_cfg = {"use_custom": False, "hotspot_frac": 0.15}
            ui_new.update(city=sel_city, traffic_filter=sel_traf)
        else:
            dist_opts = list(TRIP_PRESETS)
            mc1, mc2 = st.columns(2)
            t_lvl = mc1.selectbox("Traffic", [0, 1, 2, 3], index=int(ui["traffic"]), format_func=lambda x: TRAFFIC_LABELS[x])
            w_lvl = mc2.selectbox("Weather", [0, 1, 2, 3], index=int(ui["weather"]), format_func=lambda x: WEATHER_LABELS[x])
            mc3, mc4 = st.columns(2)
            h_pct = mc3.slider("Jam blocks", 5, 35, int(ui["jam_pct"]), 5, format="%d%%")
            t_len = mc4.selectbox("Distance", dist_opts, index=dist_opts.index(ui["distance"]) if ui["distance"] in dist_opts else 1)
            ui_new.update(traffic=int(t_lvl), weather=int(w_lvl), jam_pct=int(h_pct), distance=t_len)
            (sr, sc), (dr, dc) = TRIP_PRESETS[t_len]["start"], TRIP_PRESETS[t_len]["dest"]
            sel_seed = 7
            new_cfg = {
                "use_custom": True,
                "traffic": int(t_lvl),
                "weather": int(w_lvl),
                "hotspot_frac": float(h_pct / 100.0),
                "start": (int(sr), int(sc)),
                "dest": (int(dr), int(dc)),
            }

    if st.button("Apply changes", type="primary", width="stretch"):
        st.session_state["p1_preset_name"] = preset_pick
        st.session_state["p1_primary_model"] = chosen_model
        st.session_state["p1_view_mode"] = chosen_view
        st.session_state["p1_show_greedy"] = bool(show_greedy)
        st.session_state["p1_selected_seed"] = int(sel_seed)
        st.session_state["p1_custom_cfg"] = new_cfg
        if SCENARIO_PRESETS[preset_pick] is None:
            st.session_state["p1_trip_ui"] = {**ui, **ui_new}
        st.rerun()


@st.dialog("Compare options", width="small", icon="⚙️")
def p1_compare_dialog():
    cur_b = st.session_state["p1_bench_view"]
    new_b = st.selectbox(
        "Benchmark table",
        P1_BENCH_VIEWS,
        index=P1_BENCH_VIEWS.index(cur_b) if cur_b in P1_BENCH_VIEWS else 0,
    )
    # Keyed so the chips can be re-sorted after every add/remove (Streamlit appends new picks at the end).
    pick_key = "p1_dlg_visual_models"
    if pick_key not in st.session_state:
        st.session_state[pick_key] = in_display_order(st.session_state["p1_visual_models"])

    def _keep_order():
        st.session_state[pick_key] = in_display_order(st.session_state[pick_key])

    new_models = st.multiselect(
        "Agents shown on 10×10 grids",
        options=ALL_VISUAL_OPTIONS,
        key=pick_key,
        on_change=_keep_order,
    )
    if st.button("Apply", type="primary", width="stretch"):
        st.session_state["p1_bench_view"] = new_b
        st.session_state["p1_visual_models"] = in_display_order(new_models) or list(ALL_VISUAL_OPTIONS)
        st.rerun()


@st.dialog("Playback options", width="small", icon="⚙️")
def p1_playback_dialog(model_names):
    modes = ["⚔️ Race any 2 agents", "📈 Learning Progression Slider"]
    cur_m = st.session_state["p1_learn_mode_val"]
    new_m = st.radio("Mode", modes, index=modes.index(cur_m) if cur_m in modes else 0)
    if new_m == modes[0]:
        cur_l = st.session_state["p1_race_left_val"]
        cur_r = st.session_state["p1_race_right_val"]
        new_l = st.selectbox("Left rider", ALL_VISUAL_OPTIONS, index=ALL_VISUAL_OPTIONS.index(cur_l if cur_l in ALL_VISUAL_OPTIONS else "Greedy (Straight)"))
        new_r = st.selectbox("Right rider", ALL_VISUAL_OPTIONS, index=ALL_VISUAL_OPTIONS.index(cur_r if cur_r in ALL_VISUAL_OPTIONS else "Dueling DQN"))
        new_sm = st.session_state["p1_slider_model_val"]
    else:
        cur_sm = st.session_state["p1_slider_model_val"]
        new_sm = st.selectbox("RL agent", model_names, index=model_names.index(cur_sm) if cur_sm in model_names else 0)
        new_l, new_r = st.session_state["p1_race_left_val"], st.session_state["p1_race_right_val"]
    if st.button("Apply", type="primary", width="stretch"):
        st.session_state["p1_learn_mode_val"] = new_m
        st.session_state["p1_race_left_val"] = new_l
        st.session_state["p1_race_right_val"] = new_r
        st.session_state["p1_slider_model_val"] = new_sm
        st.rerun()


# ==============================================================================
# HERO + CLEAN 3-STEP PROGRESS BAR
# ==============================================================================
page_hero(
    "One delivery · Interactive demo",
    "Food Delivery Route Optimization",
    "Watch reinforcement learning agents dodge traffic jams across the city and beat standard straight-line routing.",
)

step_idx = int(st.session_state["p1_step"])
step_progress_bar(step_idx, P1_STEPS)


# ==============================================================================
# STEP 1 · TRY A ROUTE (ZERO CLUTTER — ONE POP-UP BUTTON + NEXT STEP)
# ==============================================================================
if step_idx == 0:
    selected_seed = int(st.session_state["p1_selected_seed"])
    custom_cfg = st.session_state["p1_custom_cfg"]
    primary_model = st.session_state["p1_primary_model"]
    view_mode = st.session_state["p1_view_mode"]
    preset_name = st.session_state["p1_preset_name"]

    use_custom = bool(custom_cfg.get("use_custom"))
    order_meta = catalog_df.loc[catalog_df["seed"] == selected_seed].iloc[0].to_dict()
    if use_custom:
        order_meta = dict(order_meta)
        sr, sc = custom_cfg["start"]
        dr, dc = custom_cfg["dest"]
        order_meta["cust_lat"] = order_meta["rest_lat"] - (dr - sr) * 0.002
        order_meta["cust_lon"] = order_meta["rest_lon"] + (dc - sc) * 0.002
        order_meta["distance_km"] = float(haversine_km(
            order_meta["rest_lat"], order_meta["rest_lon"],
            order_meta["cust_lat"], order_meta["cust_lon"],
        ))
        order_meta["order_id"] = "Custom"
        order_meta["order_type"] = "Custom trip"
        order_meta["target_min"] = CUSTOM_TARGET_MIN

    trip_label = (
        f"Custom trip ({TRAFFIC_LABELS[custom_cfg['traffic']]} traffic)"
        if use_custom else (preset_name if SCENARIO_PRESETS.get(preset_name) is not None else f"Order #{order_meta['order_id']} · {order_meta['city']}")
    )
    bar_l, bar_r = st.columns([3.5, 1.1], gap="small")
    with bar_l:
        trip_main, trip_detail = split_trip_label(trip_label)
        st.markdown(
            trip_chip_html([
                ("Trip", trip_main, trip_detail),
                ("Agent", model_label(primary_model), ""),
                ("View", view_mode, ""),
            ]),
            unsafe_allow_html=True,
        )
    with bar_r:
        if st.button("⚙️ Change trip", width="stretch", key="p1_open_trip_dlg"):
            p1_trip_dialog()

    active_models = [primary_model]
    if primary_model != "Direct Route (Baseline)":
        active_models.append("Direct Route (Baseline)")

    with st.spinner("Planning route..."):
        sims = {
            name: simulate_single_episode(name, test_orders, selected_seed, custom_cfg)
            for name in active_models
        }
        baseline_sim = sims["Direct Route (Baseline)"]
        primary_sim = sims[primary_model]
        env_ref = primary_sim["env"]

    time_saved = round(baseline_sim["minutes"] - primary_sim["minutes"], 1)
    zones_avoided = max(0, baseline_sim["hotspot_hits"] - primary_sim["hotspot_hits"])
    target_min = primary_sim["target_min"]

    # Green whenever the customer was reached (late arrivals say so in the text); amber only if it timed out.
    agent_md = f"**{model_label(primary_model)}**"
    faster_md = (
        f"**{time_saved:.1f} min faster** than Greedy baseline "
        f"({zones_avoided} jam{'s' if zones_avoided != 1 else ''} avoided)"
    )
    # Suggest the other neural agents (never the one already chosen, never tabular Q-Learning).
    other_agents = [model_label(n) for n in policy_names if n not in (primary_model, "Q-Learning")]
    if len(other_agents) > 1:
        try_hint = "Try " + ", ".join(f"**{n}**" for n in other_agents[:-1]) + f" or **{other_agents[-1]}**."
    elif other_agents:
        try_hint = f"Try **{other_agents[0]}**."
    else:
        try_hint = "Try another agent."
    if not primary_sim["delivered"]:
        st.warning(f"{agent_md} ran out of moves before reaching the customer. {try_hint}")
    elif primary_sim["on_time"]:
        extra = f" — {faster_md}." if time_saved > 0 else "."
        st.success(f"{agent_md} arrived on time in **{primary_sim['minutes']:.1f} min**{extra}")
    else:
        late_by = primary_sim["minutes"] - target_min
        extra = f" It was still {faster_md}." if time_saved > 0 else ""
        st.success(
            f"{agent_md} arrived in **{primary_sim['minutes']:.1f} min** — **{late_by:.1f} min late** "
            f"(target ≤ {target_min:.0f} min).{extra}"
        )

    if not primary_sim["delivered"]:
        kpi_time = html_kpi("⏱️", "Delivery time", "Not reached", f"Stopped after {primary_sim['steps']} moves", "bad")
        kpi_saved = html_kpi("⚡", "vs. Greedy baseline", "Did not arrive", "Try another agent in ⚙️ Change trip", "bad")
    else:
        kpi_time = html_kpi(
            "⏱️", "Delivery time", f"{primary_sim['minutes']:.1f} min",
            f"{'On time' if primary_sim['on_time'] else 'Late'} · target ≤ {target_min:.0f} min",
            "good" if primary_sim["on_time"] else "bad",
        )
        if time_saved > 0:
            kpi_saved = html_kpi("⚡", "Time saved", f"{time_saved:.1f} min", "Faster than Greedy baseline", "good")
        elif time_saved == 0:
            kpi_saved = html_kpi("⚡", "vs. Greedy baseline", "Same time", "No jams blocked Greedy")
        else:
            kpi_saved = html_kpi("⚡", "vs. Greedy baseline", f"+{abs(time_saved):.1f} min", "Slower than Greedy", "bad")

    kpi_jams = html_kpi(
        "🚦", "Traffic jams hit", str(primary_sim["hotspot_hits"]),
        f"Greedy hit {baseline_sim['hotspot_hits']} · {order_meta['distance_km']:.1f} km",
        "good" if primary_sim["hotspot_hits"] < baseline_sim["hotspot_hits"] else "",
    )
    st.markdown(f'<div class="kpi-grid">{kpi_time}{kpi_saved}{kpi_jams}</div>', unsafe_allow_html=True)

    if view_mode == "🗺️ Street map":
        col_map, col_plan = st.columns([2.2, 1], gap="medium")
        with col_map:
            map_key = (selected_seed, primary_model, json.dumps(custom_cfg, sort_keys=True))
            map_html = cached_map_html(
                RESOURCE_VERSIONS, map_key, order_meta, sims, primary_model,
                bool(st.session_state["p1_show_greedy"]),
            )
            st.iframe(map_html, height=480)
            st.markdown(
                '<div class="real-sim">'
                + (
                    '<span><span class="tag sim">Custom</span>Illustrative street locations</span>'
                    if use_custom else '<span><span class="tag real">Real</span>Street map & order locations</span>'
                )
                + '<span><span class="tag sim">Simulated</span>Agent route, traffic jams & travel time</span>'
                + "</div>",
                unsafe_allow_html=True,
            )
        with col_plan:
            pickup_meta = "Custom trip" if use_custom else f"Order #{order_meta['order_id']} · {order_meta['city']}"
            stops = [
                '<div class="stop"><div class="stop-icon store">🏪</div><div class="stop-body">'
                '<div class="stop-row"><span class="stop-title">Pick up at restaurant</span>'
                '<span class="stop-time">0 min</span></div>'
                f'<div class="stop-meta">{pickup_meta}</div></div></div>'
            ]
            if primary_sim["delivered"]:
                pill = '<span class="pill good">On time</span>' if primary_sim["on_time"] else '<span class="pill bad">Late</span>'
                stops.append(
                    '<div class="stop"><div class="stop-icon home">🏠</div><div class="stop-body">'
                    f'<div class="stop-row"><span class="stop-title">Deliver to customer{pill}</span>'
                    f'<span class="stop-time">{primary_sim["minutes"]:.1f} min</span></div>'
                    f'<div class="stop-meta">{primary_sim["steps"]} moves · {primary_sim["hotspot_hits"]} jam{"s" if primary_sim["hotspot_hits"] != 1 else ""} hit</div>'
                    '</div></div>'
                )
            else:
                stops.append(
                    '<div class="stop"><div class="stop-icon home">⚠️</div><div class="stop-body">'
                    '<div class="stop-row"><span class="stop-title">Not delivered<span class="pill bad">Timed out</span></span>'
                    f'<span class="stop-time">{primary_sim["minutes"]:.1f} min</span></div>'
                    f'<div class="stop-meta">Hit the {primary_sim["steps"]}-move limit</div></div></div>'
                )

            facts = [
                ("Traffic", f"{TRAFFIC_ICONS[env_ref.traffic]} {TRAFFIC_LABELS[env_ref.traffic]}"),
                ("Weather", f"{WEATHER_ICONS[env_ref.weather]} {WEATHER_LABELS[env_ref.weather]}"),
                ("Target time", f"≤ {target_min:.0f} min"),
            ]
            if not use_custom:
                facts.append(("Rider rating", f"⭐ {order_meta['rider_rating']:.1f}"))
            facts_html = "".join(f'<div class="fact"><span>{k}</span><span>{v}</span></div>' for k, v in facts)
            st.markdown(
                '<div class="panel"><div class="panel-title">Trip details</div>'
                '<div class="panel-sub">Click ▶ Watch ride on the map to race live</div>'
                f'<div class="stops">{"".join(stops)}</div>'
                f'<div class="facts">{facts_html}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        if record and primary_model in record["models"]:
            stages_all = record["models"][primary_model]["stages"]
            best_stage = next((s for s in stages_all if s.get("kind") == "best"), stages_all[0])
            trace = cached_replay(primary_model, best_stage, include_brain=True)
            stage_meta = {"label": "Trained agent", "episode": best_stage["episode"]}
        else:
            trace = replay(get_policy(primary_model), test_orders, primary_sim, include_brain=True)
            stage_meta = {"label": "Trained agent", "episode": 4000}
        st.iframe(animation_html(model_label(primary_model), stage_meta, trace), height=500)

    step_nav_footer("p1_step", step_idx, P1_STEPS)


# ==============================================================================
# STEP 2 · COMPARE AGENTS (BENCHMARKS + ALL-8 VISUAL GRIDS + POP-UP OPTIONS)
# ==============================================================================
elif step_idx == 1:
    h_l, h_r = st.columns([3.5, 1.1])
    with h_l:
        section_title("Which RL agent performs best?", "Every agent drove the exact same held-out test deliveries.")
    with h_r:
        st.write("")
        if st.button("⚙️ Options", width="stretch", key="p1_open_cmp_dlg"):
            # Drop any draft left by a cancelled (✕) dialog so it reopens with the applied picks.
            st.session_state.pop("p1_dlg_visual_models", None)
            p1_compare_dialog()

    if record and all(name in by_model for name in PART_A_ORDER) and winner:
        # Built from the saved Part A numbers so the wording stays true if the models are retrained.
        neural = [n for n in PART_A_ORDER if n != "Q-Learning"]
        by_on_time = sorted(neural, key=lambda n: by_model[n]["on_time_pct"], reverse=True)
        top, bottom = by_model[by_on_time[0]]["on_time_pct"], by_model[by_on_time[-1]]["on_time_pct"]
        spread = top - bottom
        min_delivered = min(by_model[n]["delivered_pct"] for n in neural)
        ql_delivered = by_model["Q-Learning"]["delivered_pct"]
        delivered_txt = "~100%" if min_delivered >= 99.5 else f"at least {min_delivered:.1f}%"
        if spread <= TIE_POINTS:
            headline = "The four neural RL agents are effectively tied on single-order delivery"
            detail = (
                f"Their on-time rates sit within {spread:.1f} points of each other ({bottom:.1f}–{top:.1f}%), "
                f"so no single neural agent clearly wins. {winner} was picked as the default because it scored best on validation."
            )
        else:
            headline = f"{by_on_time[0]} leads on single-order delivery"
            detail = (
                f"{by_on_time[0]} was on time for {top:.1f}% of orders, ahead of "
                + ", ".join(f"{n} ({by_model[n]['on_time_pct']:.1f}%)" for n in by_on_time[1:]) + "."
            )
        answer_card(
            "Bottom line",
            headline,
            f"All four neural RL agents delivered {delivered_txt} of orders on unseen traffic maps, compared with "
            f"{ql_delivered:.1f}% for tabular Q-Learning. {detail}",
        )

    bench_view = st.session_state["p1_bench_view"]
    if bench_view.startswith("Part B"):
        summary_path = SINGLE_TUNE_DIR / "final_test_summary.csv"
        runs_path = SINGLE_TUNE_DIR / "final_test.csv"
        paired_path = SINGLE_TUNE_DIR / "paired.csv"
        if not all(p.is_file() for p in (summary_path, runs_path, paired_path)):
            st.info("Saved tuning results are not available yet.")
        else:
            summary = read_csv(summary_path)
            chart = summary[summary["map"].isin(SINGLE_TUNE_MAPS)].copy()
            chart["Traffic map"] = chart["map"].map(SINGLE_TUNE_MAPS)
            chart["Orders on time (%)"] = chart["on_time_rate_mean"] * 100
            base = alt.Chart(chart).encode(
                y=alt.Y("model:N", title=None, sort=list(SINGLE_TUNE_MODELS), axis=alt.Axis(labelLimit=180)),
                x=alt.X("Orders on time (%):Q", title="Orders on time (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Traffic map", "model", alt.Tooltip("Orders on time (%):Q", format=".1f")],
            )
            bars = base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("model:N", title=None, sort=list(SINGLE_TUNE_MODELS),
                                scale=alt.Scale(range=["#EA580C", "#CBD5E1"]), legend=None),
            )
            labels = base.mark_text(align="left", dx=5, fontSize=11, color="#374151").encode(
                text=alt.Text("Orders on time (%):Q", format=".1f")
            )
            st.altair_chart(
                (bars + labels).properties(height=58).facet(
                    row=alt.Row("Traffic map:N", title=None, sort=list(SINGLE_TUNE_MAPS.values()),
                                header=alt.Header(labelAngle=0, labelAlign="left"))
                ),
                width="stretch",
            )
            with st.expander("See exact numbers & validation-selected settings"):
                table = chart[["Traffic map", "model", "success_rate_mean", "Orders on time (%)",
                               "avg_delivery_time_min_mean", "avg_steps_mean"]].copy()
                table.columns = ["Traffic map", "Agent", "Delivered (%)", "On time (%)", "Avg trip (min)", "Avg moves"]
                table["Delivered (%)"] *= 100
                st.dataframe(table.style.format({
                    "Delivered (%)": "{:.1f}%", "On time (%)": "{:.1f}%",
                    "Avg trip (min)": "{:.1f}", "Avg moves": "{:.2f}",
                }), hide_index=True, width="stretch")
                val_path = SINGLE_TUNE_DIR / "search_val.csv"
                if val_path.is_file():
                    validation = read_csv(val_path)
                    if {"model", "config_id", "avg_reward", "on_time_rate"} <= set(validation.columns):
                        sel = validation.loc[validation.groupby("model")["avg_reward"].idxmax(),
                                             ["model", "config_id", "avg_reward", "on_time_rate"]].copy()
                        sel.columns = ["Agent", "Selected config", "Validation reward", "Validation on time (%)"]
                        sel["Validation on time (%)"] *= 100
                        st.markdown("**Best settings chosen on validation deliveries**")
                        st.dataframe(sel.style.format({
                            "Validation reward": "{:.2f}", "Validation on time (%)": "{:.1f}%",
                        }), hide_index=True, width="stretch")
    elif record and all(name in by_model for name in PART_A_ORDER):
        results = pd.DataFrame([{
            "Agent": name,
            "Delivered (%)": by_model[name]["delivered_pct"],
            "On time (%)": by_model[name]["on_time_pct"],
            "Avg trip (min)": by_model[name]["completed_trip_min"],
        } for name in PART_A_ORDER])

        for col, field in zip(st.columns(2, gap="medium"), ("Delivered (%)", "On time (%)")):
            with col:
                st.markdown(f"**{field}**")
                base = alt.Chart(results).encode(
                    y=alt.Y("Agent:N", sort=list(PART_A_ORDER), title=None,
                            axis=alt.Axis(labelLimit=170, labelFontSize=11)),
                    x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 118]),
                            axis=alt.Axis(values=list(range(0, 101, 20)))),
                    tooltip=["Agent", alt.Tooltip(f"{field}:Q", format=".1f")],
                )
                # Tied -> all four neural agents share the accent; otherwise only the leader named in the headline.
                highlight = (alt.datum.Agent != "Q-Learning") if neural_tied else (alt.datum.Agent == (test_leader or ""))
                bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                    color=alt.condition(highlight, alt.value("#EA580C"), alt.value("#CBD5E1"))
                )
                labels = base.mark_text(align="left", dx=4, fontSize=11, color="#374151").encode(
                    text=alt.Text(f"{field}:Q", format=".1f")
                )
                st.altair_chart((bars + labels).properties(height=190), width="stretch")

        with st.expander("See exact numbers"):
            st.dataframe(
                results.style.format({
                    "Delivered (%)": "{:.1f}%", "On time (%)": "{:.1f}%", "Avg trip (min)": "{:.1f}",
                }),
                hide_index=True, width="stretch",
            )

    st.divider()
    section_title(
        "Visual grid comparison on your Step 1 trip",
        "RL agents beside Dijkstra (Oracle, the fastest route in minutes), Greedy (Straight), and Random.",
    )
    picked_models = in_display_order(st.session_state["p1_visual_models"])
    routes = {}
    for m_name in picked_models:
        try:
            rt = _get_visual_route(m_name)
            if rt is not None:
                routes[m_name] = rt
        except (ImportError, FileNotFoundError, ValueError, RuntimeError):
            pass

    if routes:
        ref_names = ("Greedy (Straight)", "Dijkstra (Oracle)", "Random")
        # Mark the RL agent(s) that were fastest on THIS trip; ties all get the mark.
        rl_times = [r["minutes"] for n, r in routes.items() if n not in ref_names and r["delivered"]]
        best_rl_min = min(rl_times) if rl_times else None
        cols_per_row = min(4, len(routes))
        cards = st.columns(cols_per_row, gap="small")
        for idx, (m_name, route) in enumerate(routes.items()):
            is_ref = m_name in ref_names
            is_win = (not is_ref and route["delivered"] and best_rl_min is not None
                      and abs(route["minutes"] - best_rl_min) < 0.05)
            border_col = "#16a34a" if is_win else ("#94a3b8" if is_ref else "#e2e8f0")
            tag = " · ⚡ fastest" if is_win else (" · ref" if is_ref else "")
            status = "✅ Delivered" if route["delivered"] else "❌ Timed out"
            with cards[idx % cols_per_row]:
                st.markdown(
                    f'<div style="border:2px solid {border_col};border-radius:10px;padding:10px;margin-bottom:10px;background:#fff">'
                    f'<div style="font-weight:700;font-size:13.5px;margin-bottom:4px">{m_name}{tag}</div>'
                    + grid_svg(route)
                    + f'<div style="font-size:12px;line-height:1.55;margin-top:8px">'
                    f'{status}<br>{route["minutes"]:.1f} min · {route["steps"]} moves<br>'
                    f'Jams: {route["hotspot_hits"]} · Score: {route["reward"]:.1f}</div></div>',
                    unsafe_allow_html=True,
                )

        score_rows = [
            {
                "Agent / Baseline": m_name,
                "Type": "Baseline / Oracle" if m_name in ("Greedy (Straight)", "Dijkstra (Oracle)", "Random") else "RL Agent",
                "Delivered": "Yes" if r["delivered"] else "No",
                "Time (min)": r["minutes"],
                "Moves": r["steps"],
                "Jams hit": r["hotspot_hits"],
                "Score": r["reward"],
            }
            for m_name, r in routes.items()
        ]
        st.dataframe(pd.DataFrame(score_rows), hide_index=True, width="stretch")

    step_nav_footer("p1_step", step_idx, P1_STEPS)


# ==============================================================================
# STEP 3 · HOW AGENTS WORK (LIVE RACE / LEARNING PROGRESSION + POP-UP OPTIONS)
# ==============================================================================
else:
    if not record:
        st.info("No saved learning checkpoints are available.")
    else:
        model_names = [
            name for name in PART_A_ORDER
            if name in record["models"]
            and (BASE_DIR / "compare" / "checkpoints" / record["models"][name]["stages"][0]["file"]).is_file()
        ]
        race_mode = st.session_state["p1_learn_mode_val"]

        h_l, h_r = st.columns([3.5, 1.1])
        with h_l:
            section_title(
                "Watch how RL agents race & learn",
                "Compare agents live on the same grid, or scrub training checkpoints alongside the learning curve.",
            )
        with h_r:
            st.write("")
            if st.button("⚙️ Switch mode", width="stretch", key="p1_open_play_dlg"):
                p1_playback_dialog(model_names)

        learn_steps([
            ("Explore", "Early on, the agent tests different turns to discover where traffic jams slow it down."),
            ("Get feedback", "Entering a jam loses reward; reaching the customer fast earns +50 points."),
            ("Improve", "Over thousands of trips, Q-values sharpen and policy arrows flow cleanly around jams."),
        ])

        if race_mode == "⚔️ Race any 2 agents":
            left_m = st.session_state["p1_race_left_val"]
            right_m = st.session_state["p1_race_right_val"]
            lt = _get_visual_route(left_m, include_brain=True)
            rt = _get_visual_route(right_m, include_brain=True)
            if lt and rt:
                st.iframe(
                    race_animation_html(
                        left_m, f"{lt['minutes']:.1f} min · {lt['hotspot_hits']} jams", lt,
                        right_m, f"{rt['minutes']:.1f} min · {rt['hotspot_hits']} jams", rt,
                    ),
                    height=540,
                )
            curve_model = right_m if right_m in record["models"] else (winner if winner in model_names else model_names[0])
            expand_curves = False
        else:
            chosen_model = st.session_state["p1_slider_model_val"]
            if chosen_model not in model_names:
                chosen_model = model_names[0]
            stages, stage_labels = stage_options(chosen_model)
            if stages:
                chosen_label = st.select_slider(
                    f"{chosen_model} · Training checkpoint", options=stage_labels, value=stage_labels[-1],
                    key=f"learning_stage_{chosen_model}",
                )
                chosen_stage = stages[stage_labels.index(chosen_label)]
                selected_route = cached_replay(chosen_model, chosen_stage, include_brain=True)
                st.iframe(animation_html(chosen_model, chosen_stage, selected_route), height=500)
            curve_model = chosen_model
            expand_curves = True

        details = record["models"][curve_model]
        best_ep = next((s["episode"] for s in details["stages"] if s["kind"] == "best"), details["stages"][0]["episode"])
        history = cached_learning_history(RESOURCE_VERSIONS)
        if not history.empty:
            history = history[(history["model"] == curve_model) & (history["training_seed"] == details["selected_seed"])]
        if not history.empty:
            with st.expander(f"📈 Training curves ({curve_model} · orange dashed line = best validation checkpoint)", expanded=expand_curves):
                marker = alt.Chart(pd.DataFrame({"episodes": [best_ep]})).mark_rule(
                    color="#ea580c", strokeDash=[4, 3]
                ).encode(x="episodes:Q")
                ch1, ch2 = st.columns(2)
                ch1.altair_chart(
                    alt.Chart(history).mark_line(color="#2563eb").encode(
                        x=alt.X("episodes:Q", title="Practice trips"),
                        y=alt.Y("mean_recent_reward:Q", title="Average episode reward"),
                    ) + marker,
                    width="stretch",
                )
                ch2.altair_chart(
                    alt.Chart(history).mark_line(color="#15803d").encode(
                        x=alt.X("episodes:Q", title="Practice trips"),
                        y=alt.Y("recent_success:Q", title="Delivery success rate", axis=alt.Axis(format="%")),
                    ) + marker,
                    width="stretch",
                )

    step_nav_footer("p1_step", step_idx, P1_STEPS, next_page=("pages/2_Multi_Order_D3QN.py", "Several deliveries"))
