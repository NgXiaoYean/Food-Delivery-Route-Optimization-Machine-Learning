"""
Food Delivery Route AI — Page 1 (One delivery)

Guided 4-step walkthrough on the main page; pure section navigation in the sidebar.
Run from project root:
    streamlit run app.py
"""
from pathlib import Path
import json
import re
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
    replay,
    shortest_distance_policy,
    validation_progress,
)
from compare.route_animation import animation_html, race_animation_html
from env import DeliveryEnv, TRAFFIC_MAP, WEATHER_MAP, haversine_km, load_orders
from evaluate import greedy_policy, planner_policy
from shared import split_orders, split_orders_single_3way
from ui_cache import app_versions, read_csv, route_result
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

try:
    import torch
    from dqn.dqn_v2 import QNetwork as QNetV2
    from dqn.dqn_v3 import OBS_DIM_V3, dqn_policy_v3
    TORCH_AVAILABLE = True
except ImportError:
    torch = QNetV2 = OBS_DIM_V3 = dqn_policy_v3 = None
    TORCH_AVAILABLE = False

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
STEPS = ("1 · Start Here", "2 · Try a Route", "3 · Compare AI", "4 · Watch It Learn")
PART_A_ORDER = ("Q-Learning", "DQN", "Double DQN", "Dueling DQN", "D3QN")
SINGLE_TUNE_MODELS = ("Dueling DQN", "D3QN")
SINGLE_TUNE_MAPS = {
    "seen_map_0": "Familiar traffic map",
    "unseen_map_202": "Unfamiliar traffic map",
}
# Verified dataset test seeds where Dueling DQN dodges real traffic jams and saves 5-7+ min.
QUICK_PRESETS = {
    "🔥 Rush Hour Jam": 75,
    "🌧️ Bad Weather": 81,
    "☀️ Normal Trip": 7,
}

CITY_PREFIX_MAP = {
    "MUM": "Mumbai", "BANG": "Bangalore", "PUNE": "Pune", "HYD": "Hyderabad",
    "KOL": "Kolkata", "CHEN": "Chennai", "JAI": "Jaipur", "COIMB": "Coimbatore",
    "IND": "Indore", "KOC": "Kochi", "LUDH": "Ludhiana", "DEH": "Dehradun",
    "MYS": "Mysore", "AGR": "Agra", "ALH": "Allahabad", "AURG": "Aurangabad",
    "BHP": "Bhopal", "GOA": "Goa", "KNPR": "Kanpur", "KNP": "Kanpur",
    "RANCHI": "Ranchi", "SUR": "Surat", "VAD": "Vadodara",
}

TRAFFIC_LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Jam"}
WEATHER_LABELS = {0: "Clear", 1: "Windy", 2: "Fog", 3: "Stormy"}
ACTION_LABELS = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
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
    "Dueling DQN": ("Dueling DQN", "Separates how busy an area is from which turn is best, dodging traffic jams cleanly."),
    "D3QN": ("D3QN", "Adds a double-check rule to Dueling DQN for steadier route choices."),
    "Double DQN": ("Double DQN", "Neural network that double-checks its own turn estimates to avoid over-optimistic shortcuts."),
    "DQN": ("DQN", "Standard neural network that learns turns from nearby traffic and destination direction."),
    "Q-Learning": ("Q-Learning", "Simple lookup-table memory — fast, but struggles when jams move to new streets."),
    "Direct Route (Baseline)": ("Straight route", "Drives straight toward the customer and ignores traffic jams."),
    "Fastest-Time Planner": ("Perfect-knowledge planner", "Best-case reference that sees the entire traffic map ahead of time."),
}


def model_label(name: str) -> str:
    return MODEL_INFO.get(name, (name, ""))[0]


st.set_page_config(page_title="Delivery Route AI · One delivery", page_icon="🛵", layout="wide")
apply_theme()


def style_status(val: str) -> str:
    if val == "On time":
        return "color: #15803D; background-color: #DCFCE7; font-weight: 600;"
    if val in ("Late", "Not reached"):
        return "color: #B91C1C; background-color: #FEE2E2; font-weight: 600;"
    return "color: #334155;"


def extract_city_name(delivery_person_id: str) -> str:
    m = re.match(r"^([A-Z]+?)RES", str(delivery_person_id).strip())
    if m:
        prefix = m.group(1)
        return CITY_PREFIX_MAP.get(prefix, prefix.title())
    return "Urban"


def load_orders_with_metadata(csv_path: Path) -> pd.DataFrame:
    df = read_csv(csv_path)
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
    df["city_name"] = df["Delivery_person_ID"].apply(extract_city_name)
    return df.reset_index(drop=True)


@st.cache_resource(max_entries=2)
def load_system_resources(versions):
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset missing at {DATA_PATH}. Run `python clean_data.py` first.")

    orders = load_orders(DATA_PATH)
    train_orders, _, test_orders, _ = split_orders_single_3way(orders)

    full_df = load_orders_with_metadata(DATA_PATH)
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

    policies = {}
    comparison = demo_catalog() or {}
    models_meta = comparison.get("models", {})
    for name in ("Dueling DQN", "D3QN", "Double DQN", "DQN", "Q-Learning"):
        stages = models_meta.get(name, {}).get("stages", [])
        best_stage = next((s for s in stages if s.get("kind") == "best"), stages[0] if stages else None)
        if best_stage and (BASE_DIR / "compare" / "checkpoints" / best_stage["file"]).is_file():
            try:
                policies[name] = load_policy(name, best_stage)
            except (ImportError, OSError, RuntimeError, ValueError):
                pass

    if TORCH_AVAILABLE and torch is not None:
        if "D3QN" not in policies and (D3QN_RESULT_DIR / "d3qn_model_best.pt").is_file():
            try:
                from d3qn.d3qn_pipeline import load_best_d3qn, make_d3qn_policy
                policies["D3QN"] = make_d3qn_policy(load_best_d3qn(D3QN_RESULT_DIR / "d3qn_model_best.pt"))
            except Exception:
                pass
        if "DQN" not in policies and (DQN_RESULT_DIR / "dqn_model_v3.pt").is_file() and QNetV2 is not None:
            try:
                net = QNetV2(obs_dim=OBS_DIM_V3)
                net.load_state_dict(torch.load(DQN_RESULT_DIR / "dqn_model_v3.pt", map_location="cpu", weights_only=True))
                net.eval()
                policies["DQN"] = dqn_policy_v3(net)
            except Exception:
                pass
    if "Q-Learning" not in policies and (QL_RESULT_DIR / "ql_model_best.pkl").is_file():
        try:
            from q_learning.q_learning_pipeline import TabularQLearningAgent, make_ql_policy
            policies["Q-Learning"] = make_ql_policy(TabularQLearningAgent.load(QL_RESULT_DIR / "ql_model_best.pkl"))
        except Exception:
            pass

    policies["Direct Route (Baseline)"] = greedy_policy
    policies["Fastest-Time Planner"] = planner_policy
    return train_orders, test_orders, catalog_df, policies


def simulate_single_episode(
    policy_fn, test_orders, seed: int, custom_cfg=None, train_max_km=None, custom_hotspots=None
):
    if train_max_km is None and "train_orders" in globals():
        train_max_km = float(train_orders["distance_km"].quantile(0.95))
    name = next((n for n, p in all_policies.items() if p is policy_fn), None)
    if name is None or custom_hotspots is not None:
        return _simulate_single_episode(
            policy_fn, test_orders, seed, custom_cfg, train_max_km, custom_hotspots=custom_hotspots
        )
    request = dict(model=name, seed=seed, custom=custom_cfg, scale=train_max_km)
    return route_result(
        "single-trip", RESOURCE_VERSIONS, request,
        lambda: _simulate_single_episode(policy_fn, test_orders, seed, custom_cfg, train_max_km),
    )


def _simulate_single_episode(
    policy_fn, test_orders, seed: int, custom_cfg=None, train_max_km=None, custom_hotspots=None
):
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

    if custom_hotspots is not None:
        env.hotspots = np.asarray(custom_hotspots, dtype=bool).copy()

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


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_osrm_road_geometry(waypoints_tuple):
    coord_str = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in waypoints_tuple)
    url = f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=full&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FoodDeliveryRouteApp/1.0"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("code") == "Ok" and data.get("routes"):
                return [[float(c[1]), float(c[0])] for c in data["routes"][0]["geometry"]["coordinates"]]
    except Exception:
        pass
    return [list(pt) for pt in waypoints_tuple]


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


def build_route_map(order_meta: dict, sims: dict, primary_model: str, show_hotspots: bool):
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

    if show_hotspots:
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
    for model_name in [primary_model] + [k for k in sims if k != primary_model]:
        sim = sims[model_name]
        is_primary = model_name == primary_model
        style = ROUTE_STYLES.get(model_name, {"color": "#2563EB", "weight": 4.6, "dash": None})
        color = "#2563EB" if is_primary else style["color"]
        weight = 4.6 if is_primary else style["weight"]
        dash = None if is_primary else style["dash"]

        waypoints = extract_route_waypoints(
            sim["path"], to_latlon, rest_lat, rest_lon, cust_lat, cust_lon,
            delivered=sim["delivered"],
        )
        road_coords = fetch_osrm_road_geometry(tuple(tuple(pt) for pt in waypoints))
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
    show_direct = "Direct Route (Baseline)" in sims and primary_model != "Direct Route (Baseline)"
    leaflet_js = f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = window["{map_var}"];
        if (mapObj && typeof L !== "undefined") {{
            var fitBox = {json.dumps(fit_box)};
            var showDirect = {json.dumps(show_direct)};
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
                        '<span>AI route</span>' +
                    '</div>' +
                    (showDirect ? '<div style="display:flex;align-items:center;gap:7px;">' +
                        '<span style="display:inline-block;width:18px;height:0;border-top:4px dashed #A21CAF;"></span>' +
                        '<span>Straight route (ignores jams)</span>' +
                    '</div>' : '') +
                    '<div style="display:flex;align-items:center;gap:6px;margin-top:3px;">' +
                        '<span>🏪 Restaurant</span><span>&middot;</span><span>🏠 Customer</span>' +
                        (showTraffic ? '<span>&middot;</span>' +
                        '<span style="display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;background:#F59E0B;color:#fff;border-radius:50%;font-size:9px;font-weight:700;">!</span>' +
                        '<span>Jam</span>' : '') +
                    '</div>';
                return div;
            }};
            legend.addTo(mapObj);
        }}
    }});
    </script>
    """
    m.get_root().html.add_child(folium.Element(leaflet_js))
    return m


# ==============================================================================
# PURE NAVIGATION SIDEBAR + LOAD RESOURCES
# ==============================================================================
with st.sidebar:
    sidebar_header("app.py")

try:
    with st.spinner("Loading delivery data and AI models..."):
        train_orders, test_orders, catalog_df, all_policies = load_system_resources(RESOURCE_VERSIONS)
except Exception as exc:
    st.error(f"Failed to load dataset or model checkpoints: {exc}")
    st.stop()

record = demo_catalog()
_summary_path = BASE_DIR / "compare" / "part_a_summary.json"
part_a_summary = json.loads(_summary_path.read_text(encoding="utf-8")) if _summary_path.is_file() else {}
same_run = bool(record) and (
    part_a_summary.get("source_run") == record.get("source_run")
    and part_a_summary.get("data_sha256") == record.get("data_sha256")
)
comparison = part_a_summary.get("comparison", []) if same_run else []
winner = part_a_summary.get("validation_winner") if same_run else None
by_model = {row["model"]: row for row in comparison}

learned_order = ("Dueling DQN", "D3QN", "Double DQN", "DQN", "Q-Learning")
policy_names = [name for name in learned_order if name in all_policies] or ["Fastest-Time Planner"]
default_model = winner if winner in policy_names else policy_names[0]

# Shared trip state across Steps 2, 3, and 4
st.session_state.setdefault("p1_seed", QUICK_PRESETS["🔥 Rush Hour Jam"])
st.session_state.setdefault("p1_custom_cfg", {"use_custom": False, "hotspot_frac": 0.15})
st.session_state.setdefault("p1_model", default_model)
st.session_state.setdefault("p1_show_direct", True)
st.session_state.setdefault("p1_show_hotspots", True)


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


def cached_replay(model_name, primary_sim, stage=None, include_brain: bool = False):
    custom_jams = st.session_state.get("p1_custom_jams")
    if custom_jams is not None:
        policy = (
            cached_demo_policy(model_name, stage)
            if stage is not None
            else {"shortest": shortest_distance_policy, "fastest": fastest_time_policy}[model_name]
        )
        return replay(policy, test_orders, primary_sim, include_brain=include_brain)

    request = dict(
        model=model_name, stage=stage, include_brain=include_brain,
        seed=int(st.session_state["p1_seed"]),
        custom=st.session_state["p1_custom_cfg"],
        primary_model=st.session_state["p1_model"],
    )

    def compute():
        policy = (
            cached_demo_policy(model_name, stage)
            if stage is not None
            else {"shortest": shortest_distance_policy, "fastest": fastest_time_policy}[model_name]
        )
        return replay(policy, test_orders, primary_sim, include_brain=include_brain)

    return route_result("single-replay", RESOURCE_VERSIONS, request, compute)


# ==============================================================================
# PAGE HEADER + 4-STEP WALKTHROUGH BAR
# ==============================================================================
page_hero(
    "One delivery · Guided tour",
    "Smart Food Delivery Route AI",
    "See how an AI rider learns to dodge traffic jams and deliver food faster — no technical background needed.",
)
st.write("")
step_idx = guided_stepper("p1_step", STEPS)


# ==============================================================================
# STEP 1 · START HERE
# ==============================================================================
if step_idx == 0:
    story_cards([
        ("🚦", "1. The problem",
         "Delivery riders often follow the shortest straight path — and get stuck in heavy traffic jams along the way."),
        ("🤖", "2. How AI helps",
         "We trained AI riders on thousands of simulated city deliveries. They learn to spot nearby jams and steer around them."),
        ("🗺️", "3. Try it yourself",
         "Pick a delivery on the next screen to compare the AI's route against a normal straight route side by side."),
    ])

    section_title("Quick guide to the AI names", "You'll see these 5 names in the demo — here's what they mean in plain English.")
    beginner_model_guide([
        ("Dueling DQN", "Weighs how busy an area is separately from which turn is best, making jam detours smooth.", "Top pick"),
        ("D3QN", "Dueling DQN plus a double-check rule for steadier decisions on tricky routes.", None),
        ("Double DQN", "A neural network that double-checks its own guesses before picking a turn.", None),
        ("DQN", "The standard neural network baseline that learns turns from nearby traffic.", None),
        ("Q-Learning", "A simple memory table. Fast, but struggles when traffic jams appear on unfamiliar streets.", None),
    ])

    st.write("")
    col_cta, _ = st.columns([1.6, 2.4])
    with col_cta:
        if st.button("Start: Try a Route →", type="primary", width="stretch", key="p1_hero_start"):
            st.session_state["p1_step"] = 1
            st.rerun()


# ==============================================================================
# STEP 2 · TRY A ROUTE (ALL CONTROLS CLEANLY ON THE MAIN PAGE)
# ==============================================================================
elif step_idx == 1:
    # ---- Simple top control bar ----
    c_preset, c_model, c_direct = st.columns([2.1, 1.3, 1.1], gap="medium")
    with c_preset:
        preset_names = list(QUICK_PRESETS)
        current_seed = st.session_state["p1_seed"]
        current_custom = st.session_state["p1_custom_cfg"].get("use_custom", False)
        default_preset = next((k for k, v in QUICK_PRESETS.items() if v == current_seed and not current_custom), None)
        chosen_preset = st.segmented_control(
            "Try a sample delivery",
            options=preset_names,
            default=default_preset,
            key="p1_quick_preset",
            help="Click any sample to see the AI dodge real traffic jams.",
        )
        if chosen_preset and (QUICK_PRESETS[chosen_preset] != current_seed or current_custom):
            st.session_state["p1_seed"] = QUICK_PRESETS[chosen_preset]
            st.session_state["p1_custom_cfg"] = {"use_custom": False, "hotspot_frac": 0.15}

    with c_model:
        chosen_model = st.selectbox(
            "AI planner",
            options=policy_names,
            index=policy_names.index(st.session_state["p1_model"]) if st.session_state["p1_model"] in policy_names else 0,
            format_func=model_label,
            help=MODEL_INFO.get(st.session_state["p1_model"], ("", ""))[1],
        )
        st.session_state["p1_model"] = chosen_model

    with c_direct:
        st.write("")
        st.session_state["p1_show_direct"] = st.toggle(
            "Show straight route",
            value=st.session_state["p1_show_direct"],
            help="Overlay a purple dashed route that drives straight through traffic jams.",
        )

    # ---- Optional advanced customization, tucked neatly away ----
    with st.expander("Customize order, city, or weather"):
        mode = st.segmented_control(
            "Order mode", ["Browse 500 real orders", "Make my own trip"],
            default="Make my own trip" if st.session_state["p1_custom_cfg"].get("use_custom") else "Browse 500 real orders",
            required=True, label_visibility="collapsed", key="p1_custom_mode",
        ) or "Browse 500 real orders"

        if mode == "Browse 500 real orders":
            fc1, fc2, fc3 = st.columns([1.2, 1.4, 2.2])
            city_list = sorted(catalog_df["city"].unique().tolist())
            selected_city = fc1.selectbox("City", ["All cities"] + city_list, index=0)
            selected_traffic = fc2.segmented_control("Traffic filter", ["Low", "Medium", "High", "Jam"], default=None)
            filtered = catalog_df.copy()
            if selected_city != "All cities":
                filtered = filtered[filtered["city"] == selected_city]
            if selected_traffic:
                filtered = filtered[filtered["traffic_label"] == selected_traffic]
            if filtered.empty:
                filtered = catalog_df.copy()
            opts = filtered["seed"].tolist()
            lbls = {r["seed"]: f"#{r['order_id']} · {r['city']} · {r['distance_km']} km ({r['traffic_label']})"
                    for _, r in filtered.iterrows()}
            pick_seed = fc3.selectbox(
                f"Order ({len(opts)} available)", opts,
                index=opts.index(st.session_state["p1_seed"]) if st.session_state["p1_seed"] in opts else 0,
                format_func=lambda s: lbls[s],
            )
            st.session_state["p1_seed"] = int(pick_seed)
            st.session_state["p1_custom_cfg"] = {"use_custom": False, "hotspot_frac": 0.15}
        else:
            mc1, mc2, mc3, mc4 = st.columns([1.2, 1.2, 1.1, 1.2])
            t_lvl = mc1.segmented_control("Traffic", [0, 1, 2, 3], default=3, required=True, format_func=lambda x: TRAFFIC_LABELS[x])
            w_lvl = mc2.segmented_control("Weather", [0, 1, 2, 3], default=0, required=True, format_func=lambda x: WEATHER_LABELS[x])
            h_pct = mc3.slider("Jam blocks", 5, 35, 15, 5, format="%d%%")
            t_len = mc4.segmented_control("Distance", list(TRIP_PRESETS), default="Medium", required=True) or "Medium"
            (sr, sc), (dr, dc) = TRIP_PRESETS[t_len]["start"], TRIP_PRESETS[t_len]["dest"]
            st.session_state["p1_custom_cfg"] = {
                "use_custom": True,
                "traffic": int(t_lvl if t_lvl is not None else 3),
                "weather": int(w_lvl if w_lvl is not None else 0),
                "hotspot_frac": float(h_pct / 100.0),
                "start": (int(sr), int(sc)),
                "dest": (int(dr), int(dc)),
            }
        st.session_state["p1_show_hotspots"] = st.toggle(
            "Show yellow jam zones on map", value=st.session_state["p1_show_hotspots"],
        )

    # ---- Run simulation (respecting any custom jams placed in Jam Playground) ----
    selected_seed = int(st.session_state["p1_seed"])
    custom_cfg = st.session_state["p1_custom_cfg"]
    use_custom = bool(custom_cfg.get("use_custom"))
    primary_model = st.session_state["p1_model"]

    jam_context_key = (selected_seed, json.dumps(custom_cfg, sort_keys=True))
    if st.session_state.get("p1_jam_context_key") != jam_context_key:
        st.session_state["p1_jam_context_key"] = jam_context_key
        st.session_state["p1_custom_jams"] = None
    custom_jams = st.session_state.get("p1_custom_jams")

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

    active_models = [primary_model]
    if st.session_state["p1_show_direct"] and primary_model != "Direct Route (Baseline)":
        active_models.append("Direct Route (Baseline)")

    with st.spinner("Planning route..."):
        sims = {
            name: simulate_single_episode(
                all_policies[name], test_orders, selected_seed, custom_cfg,
                custom_hotspots=custom_jams,
            )
            for name in active_models
        }
        baseline_sim = (
            sims["Direct Route (Baseline)"]
            if "Direct Route (Baseline)" in sims
            else simulate_single_episode(
                greedy_policy, test_orders, selected_seed, custom_cfg,
                custom_hotspots=custom_jams,
            )
        )
        primary_sim = sims[primary_model]
        env_ref = primary_sim["env"]

    time_saved = round(baseline_sim["minutes"] - primary_sim["minutes"], 1)
    zones_avoided = max(0, baseline_sim["hotspot_hits"] - primary_sim["hotspot_hits"])
    target_min = primary_sim["target_min"]

    # ---- Clear 1-line verdict ----
    if not primary_sim["delivered"]:
        st.warning(f"**{model_label(primary_model)}** ran out of moves before reaching the customer. Try **Dueling DQN** or **D3QN**.")
    elif time_saved > 0:
        st.success(
            f"**{model_label(primary_model)}** arrived in **{primary_sim['minutes']:.1f} min** — "
            f"**{time_saved:.1f} min faster** than driving straight ({zones_avoided} jam{'s' if zones_avoided != 1 else ''} avoided)."
        )
    elif primary_sim["on_time"]:
        st.success(f"**{model_label(primary_model)}** arrived on time in **{primary_sim['minutes']:.1f} min**.")
    else:
        st.warning(f"**{model_label(primary_model)}** arrived in **{primary_sim['minutes']:.1f} min** (target ≤ {target_min:.0f} min).")

    # ---- 3 clean KPI cards ----
    if not primary_sim["delivered"]:
        kpi_time = html_kpi("⏱️", "Delivery time", "Not reached", f"Stopped after {primary_sim['steps']} moves", "bad")
        kpi_saved = html_kpi("⚡", "vs. Straight route", "Did not arrive", "Try Dueling DQN or D3QN", "bad")
    else:
        kpi_time = html_kpi(
            "⏱️", "Delivery time", f"{primary_sim['minutes']:.1f} min",
            f"{'On time' if primary_sim['on_time'] else 'Late'} · target ≤ {target_min:.0f} min",
            "good" if primary_sim["on_time"] else "bad",
        )
        if time_saved > 0:
            kpi_saved = html_kpi("⚡", "Time saved", f"{time_saved:.1f} min", "Faster than straight route", "good")
        elif time_saved == 0:
            kpi_saved = html_kpi("⚡", "vs. Straight route", "Same time", "No jams blocked the straight path")
        else:
            kpi_saved = html_kpi("⚡", "vs. Straight route", f"+{abs(time_saved):.1f} min", "Slower than straight route", "bad")

    kpi_jams = html_kpi(
        "🚦", "Traffic jams hit", str(primary_sim["hotspot_hits"]),
        f"Straight route hit {baseline_sim['hotspot_hits']} · {order_meta['distance_km']:.1f} km",
        "good" if primary_sim["hotspot_hits"] < baseline_sim["hotspot_hits"] else "",
    )
    st.markdown(f'<div class="kpi-grid">{kpi_time}{kpi_saved}{kpi_jams}</div>', unsafe_allow_html=True)

    # ---- View mode: Street map | Live moving grid | Interactive jam playground ----
    view_modes = ("🗺️ Street map", "🎮 Live moving grid", "🚧 Jam playground")
    view_mode = st.segmented_control(
        "Display mode", view_modes, default=view_modes[0],
        required=True, label_visibility="collapsed", key="p1_view_mode",
    ) or view_modes[0]

    def _live_brain_trace():
        if record and primary_model in record["models"]:
            stages_all = record["models"][primary_model]["stages"]
            best_stage = next((s for s in stages_all if s.get("kind") == "best"), stages_all[0])
            trace = cached_replay(primary_model, primary_sim, best_stage, include_brain=True)
            stage_meta = {"label": "Trained model", "episode": best_stage["episode"]}
        else:
            trace = replay(all_policies[primary_model], test_orders, primary_sim, include_brain=True)
            stage_meta = {"label": "Trained model", "episode": 4000}
        return trace, stage_meta

    if view_mode == view_modes[0]:
        col_map, col_plan = st.columns([2.2, 1], gap="medium")
        with col_map:
            fmap = build_route_map(order_meta, sims, primary_model, st.session_state["p1_show_hotspots"])
            st.iframe(fmap.get_root().render(), height=480)
            st.markdown(
                '<div class="real-sim">'
                + (
                    '<span><span class="tag sim">Custom</span>Illustrative street locations</span>'
                    if use_custom else '<span><span class="tag real">Real</span>Street map & order locations</span>'
                )
                + '<span><span class="tag sim">Simulated</span>AI route, traffic jams & travel time</span>'
                + "</div>",
                unsafe_allow_html=True,
            )

        with col_plan:
            pickup_meta = (
                "Custom trip" if use_custom
                else f"Order #{order_meta['order_id']} · {order_meta['city']}"
            )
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
                '<div class="panel-sub">Start to drop-off</div>'
                f'<div class="stops">{"".join(stops)}</div>'
                f'<div class="facts">{facts_html}</div></div>',
                unsafe_allow_html=True,
            )

    elif view_mode == view_modes[1]:
        trace, stage_meta = _live_brain_trace()
        st.iframe(animation_html(model_label(primary_model), stage_meta, trace), height=500)

    else:
        # ---- Interactive Jam Playground: click any block to drop/remove traffic jams! ----
        b1, b2, b3, _ = st.columns([1.4, 1.0, 1.0, 1.6])
        if b1.button("🚧 Drop jam on AI's path", type="primary", width="stretch", key="jam_block_path"):
            updated = env_ref.hotspots.copy()
            mid_cells = [c for c in primary_sim["path"][1:-1] if not updated[c]]
            if mid_cells:
                updated[mid_cells[len(mid_cells) // 2]] = True
                st.session_state["p1_custom_jams"] = updated
                st.rerun()
        if b2.button("🧹 Clear jams", width="stretch", key="jam_clear"):
            st.session_state["p1_custom_jams"] = np.zeros_like(env_ref.hotspots, dtype=bool)
            st.rerun()
        if b3.button("↺ Reset jams", width="stretch", key="jam_reset"):
            st.session_state["p1_custom_jams"] = None
            st.rerun()

        col_edit, col_live = st.columns([1.05, 1.45], gap="medium")
        with col_edit:
            st.markdown("**Click any square to add or remove a jam** (🏪 start · 🏠 goal · 🔵 path · 🔴 jam)")
            st.markdown(
                "<style>"
                "div[data-testid='stHorizontalBlock'] button[kind='secondary'] { padding: 2px 0 !important; min-height: 32px !important; font-size: 13px !important; }"
                "</style>",
                unsafe_allow_html=True,
            )
            path_set = set(primary_sim["path"])
            start_cell, dest_cell = primary_sim["start"], primary_sim["dest"]
            for r in range(env_ref.n):
                row_cols = st.columns(env_ref.n, gap="small")
                for c in range(env_ref.n):
                    cell = (r, c)
                    is_jam = bool(env_ref.hotspots[r, c])
                    if cell == start_cell:
                        row_cols[c].button("🏪", key=f"pg_{r}_{c}", disabled=True, width="stretch")
                    elif cell == dest_cell:
                        row_cols[c].button("🏠", key=f"pg_{r}_{c}", disabled=True, width="stretch")
                    else:
                        icon = "🔴" if is_jam else ("🔵" if cell in path_set else "⬜")
                        if row_cols[c].button(icon, key=f"pg_{r}_{c}", width="stretch"):
                            updated = env_ref.hotspots.copy()
                            updated[r, c] = not is_jam
                            st.session_state["p1_custom_jams"] = updated
                            st.rerun()
        with col_live:
            trace, stage_meta = _live_brain_trace()
            st.iframe(animation_html(model_label(primary_model), stage_meta, trace), height=500)

    step_footer("p1_step", step_idx, STEPS)


# ==============================================================================
# STEP 3 · COMPARE AI
# ==============================================================================
elif step_idx == 2:
    section_title("Which AI performs best?", "Every model drove the exact same held-out test deliveries.")

    if record and all(name in by_model for name in PART_A_ORDER) and winner:
        dueling_test, d3qn_test = by_model["Dueling DQN"], by_model["D3QN"]
        answer_card(
            "Bottom line",
            f"{winner} & D3QN lead the pack",
            f"All four neural networks delivered ~100% of orders on unfamiliar traffic maps, far ahead of "
            f"table-based Q-Learning ({by_model['Q-Learning']['delivered_pct']:.1f}%). "
            f"Dueling DQN ({dueling_test['on_time_pct']:.1f}% on time) and D3QN ({d3qn_test['on_time_pct']:.1f}%) "
            "were virtually tied.",
        )

    compare_steps = ("All 5 AI models", "Top 2 after tuning")
    compare_step = st.segmented_control(
        "Comparison view", compare_steps, default=compare_steps[0],
        required=True, key="single_results_step", label_visibility="collapsed",
    ) or compare_steps[0]

    if compare_step == compare_steps[1]:
        summary_path = SINGLE_TUNE_DIR / "final_test_summary.csv"
        runs_path = SINGLE_TUNE_DIR / "final_test.csv"
        paired_path = SINGLE_TUNE_DIR / "paired.csv"
        if not all(p.is_file() for p in (summary_path, runs_path, paired_path)):
            st.info("Saved tuning results are not available yet.")
        else:
            summary = read_csv(summary_path)
            runs = read_csv(runs_path)
            paired = read_csv(paired_path)
            rates = summary.set_index(["map", "model"])["on_time_rate_mean"]
            familiar_gap = 100 * (rates["seen_map_0", "Dueling DQN"] - rates["seen_map_0", "D3QN"])
            unfamiliar_gap = 100 * (rates["unseen_map_202", "Dueling DQN"] - rates["unseen_map_202", "D3QN"])
            leader = "Dueling DQN" if (familiar_gap + unfamiliar_gap) >= 0 else "D3QN"
            f_edge = familiar_gap if leader == "Dueling DQN" else -familiar_gap
            u_edge = unfamiliar_gap if leader == "Dueling DQN" else -unfamiliar_gap
            seeds = runs["train_seed"].nunique()
            trips = int(paired.loc[paired["metric"] == "on_time", "n_trips"].iloc[0])
            st.success(
                f"After fine-tuning ({seeds} runs × {trips} deliveries), **{leader}** edged ahead by "
                f"{f_edge:+.1f}% on familiar streets and {u_edge:+.1f}% on unfamiliar streets. Both delivered 100% of orders."
            )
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
            with st.expander("See exact numbers"):
                table = chart[["Traffic map", "model", "success_rate_mean", "Orders on time (%)",
                               "avg_delivery_time_min_mean", "avg_steps_mean"]].copy()
                table.columns = ["Traffic map", "Model", "Delivered (%)", "On time (%)", "Avg trip (min)", "Avg moves"]
                table["Delivered (%)"] *= 100
                st.dataframe(table.style.format({
                    "Delivered (%)": "{:.1f}%", "On time (%)": "{:.1f}%",
                    "Avg trip (min)": "{:.1f}", "Avg moves": "{:.2f}",
                }), hide_index=True, width="stretch")
    elif not record or not all(name in by_model for name in PART_A_ORDER):
        st.info("Saved five-model comparison results are not available yet.")
    else:
        results = pd.DataFrame([{
            "Model": name,
            "Delivered (%)": by_model[name]["delivered_pct"],
            "On time (%)": by_model[name]["on_time_pct"],
            "Avg trip (min)": by_model[name]["completed_trip_min"],
        } for name in PART_A_ORDER])

        for col, field in zip(st.columns(2, gap="medium"), ("Delivered (%)", "On time (%)")):
            with col:
                st.markdown(f"**{field}**")
                base = alt.Chart(results).encode(
                    y=alt.Y("Model:N", sort=list(PART_A_ORDER), title=None,
                            axis=alt.Axis(labelLimit=170, labelFontSize=11)),
                    x=alt.X(f"{field}:Q", title=None, scale=alt.Scale(domain=[0, 118]),
                            axis=alt.Axis(values=list(range(0, 101, 20)))),
                    tooltip=["Model", alt.Tooltip(f"{field}:Q", format=".1f")],
                )
                bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
                    color=alt.condition(
                        alt.datum.Model == (winner or ""),
                        alt.value("#EA580C"), alt.value("#CBD5E1"),
                    )
                )
                labels = base.mark_text(align="left", dx=4, fontSize=11, color="#374151").encode(
                    text=alt.Text(f"{field}:Q", format=".1f")
                )
                st.altair_chart((bars + labels).properties(height=195), width="stretch")

        with st.expander("See exact numbers & test details"):
            st.dataframe(
                results.style.format({
                    "Delivered (%)": "{:.1f}%", "On time (%)": "{:.1f}%", "Avg trip (min)": "{:.1f}",
                }),
                hide_index=True, width="stretch",
            )
            seeds = len(part_a_summary.get("seeds", []))
            trips = int(part_a_summary.get("eval_episodes", 0))
            st.markdown(
                f"Tested across **{seeds} training runs × {trips} deliveries** on an unseen traffic-jam map "
                "(64% train / 16% validation / 20% test split)."
            )

        with st.expander("Compare all 5 AI paths on your Step 2 order"):
            p_sim = simulate_single_episode(
                all_policies[st.session_state["p1_model"]],
                test_orders, int(st.session_state["p1_seed"]), st.session_state["p1_custom_cfg"],
            )
            routes = {}
            for model_name in PART_A_ORDER:
                if model_name not in record["models"]:
                    continue
                try:
                    stages = record["models"][model_name]["stages"]
                    stage = next((s for s in stages if s.get("kind") == "best"), stages[0])
                    routes[model_name] = cached_replay(model_name, p_sim, stage)
                except (ImportError, FileNotFoundError, ValueError, RuntimeError):
                    pass
            cards = st.columns(min(3, max(1, len(routes))), gap="small")
            for idx, (m_name, route) in enumerate(routes.items()):
                is_win = m_name == winner
                status = "✅ Delivered" if route["delivered"] else "❌ Timed out"
                with cards[idx % len(cards)]:
                    st.markdown(
                        f'<div style="border:2px solid {"#16a34a" if is_win else "#e2e8f0"};border-radius:10px;'
                        'padding:10px;margin-bottom:10px">'
                        f'<div style="font-weight:700;font-size:14px;margin-bottom:4px">'
                        f'{m_name}{" · 🏆" if is_win else ""}</div>'
                        + grid_svg(route)
                        + f'<div style="font-size:12px;line-height:1.6;margin-top:8px">'
                        f'{status}<br>{route["steps"]} moves · {route["minutes"]:.1f} min</div></div>',
                        unsafe_allow_html=True,
                    )

    step_footer("p1_step", step_idx, STEPS)


# ==============================================================================
# STEP 4 · WATCH IT LEARN (LIVE RACE + AI BRAIN SLIDER)
# ==============================================================================
else:
    section_title("Watch the AI learn", "See how random guessing turns into smart jam-dodging routes.")
    learn_steps([
        ("Explore", "At 0 practice trips, the rider guesses randomly and gets lost."),
        ("Get feedback", "Traffic jams lose points; delivering quickly earns +50 points."),
        ("Improve", "After thousands of practice trips, every grid arrow guides the rider cleanly around jams."),
    ])

    if not record:
        st.info("No saved learning checkpoints are available.")
    else:
        model_names = []
        for name in PART_A_ORDER:
            if name not in record["models"]:
                continue
            try:
                stages_all = record["models"][name]["stages"]
                first_stage = next((s for s in stages_all if s.get("kind") == "best"), stages_all[0])
                cached_demo_policy(name, first_stage)
                model_names.append(name)
            except (ImportError, FileNotFoundError, ValueError, RuntimeError):
                pass

        if not model_names:
            st.info("No saved models could be loaded for replay.")
        else:
            p_sim = simulate_single_episode(
                all_policies[st.session_state["p1_model"]],
                test_orders, int(st.session_state["p1_seed"]), st.session_state["p1_custom_cfg"],
                custom_hotspots=st.session_state.get("p1_custom_jams"),
            )
            c_mode, c_mod = st.columns([1.8, 1.2], gap="medium")
            learn_modes = ("🏁 Live Race: Untrained vs. Trained", "🎚️ Training Slider + AI Brain")
            with c_mode:
                learn_mode = st.segmented_control(
                    "Watch mode", learn_modes, default=learn_modes[0],
                    required=True, key="p1_learn_mode",
                ) or learn_modes[0]
            with c_mod:
                chosen_model = st.selectbox(
                    "AI model", model_names, key="learning_algorithm",
                    index=model_names.index(winner) if winner in model_names else 0,
                )

            stages, stage_labels = stage_options(chosen_model)
            if stages:
                if learn_mode == learn_modes[0] and len(stages) >= 2:
                    early_stage = stages[0]
                    trained_stage = stages[-1]
                    try:
                        early_trace = cached_replay(chosen_model, p_sim, early_stage, include_brain=True)
                        trained_trace = cached_replay(chosen_model, p_sim, trained_stage, include_brain=True)
                        st.iframe(
                            race_animation_html(
                                f"{chosen_model} · Untrained",
                                f"{early_stage['episode']:,} practice trips",
                                early_trace,
                                f"{chosen_model} · Fully Trained",
                                f"{trained_stage['episode']:,} practice trips",
                                trained_trace,
                            ),
                            height=540,
                        )
                    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
                        st.warning(f"Could not build live race: {exc}")
                else:
                    chosen_label = st.select_slider(
                        "Training stage (drag left for untrained, right for fully trained)",
                        options=stage_labels, value=stage_labels[-1],
                        key=f"learning_stage_{chosen_model}",
                    )
                    chosen_stage = stages[stage_labels.index(chosen_label)]
                    try:
                        selected_route = cached_replay(chosen_model, p_sim, chosen_stage, include_brain=True)
                        st.iframe(animation_html(chosen_model, chosen_stage, selected_route), height=500)
                    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
                        st.warning(f"Could not replay this stage: {exc}")

            details = record["models"][chosen_model]
            best_episode = next(
                (s["episode"] for s in details["stages"] if s["kind"] == "best"),
                details["stages"][0]["episode"],
            )
            history = learning_history()
            if not history.empty:
                history = history[
                    (history["model"] == chosen_model)
                    & (history["training_seed"] == details["selected_seed"])
                ]
            if not history.empty:
                with st.expander("See training progress charts"):
                    marker = alt.Chart(pd.DataFrame({"episodes": [best_episode]})).mark_rule(
                        color="#ea580c", strokeDash=[4, 3]
                    ).encode(x="episodes:Q")
                    c_rew, c_suc = st.columns(2)
                    with c_rew:
                        st.altair_chart(
                            alt.Chart(history).mark_line(color="#2563eb").encode(
                                x=alt.X("episodes:Q", title="Practice trips"),
                                y=alt.Y("mean_recent_reward:Q", title="Average score"),
                            ) + marker,
                            width="stretch",
                        )
                    with c_suc:
                        st.altair_chart(
                            alt.Chart(history).mark_line(color="#15803d").encode(
                                x=alt.X("episodes:Q", title="Practice trips"),
                                y=alt.Y("recent_success:Q", title="Delivery success", axis=alt.Axis(format="%")),
                            ) + marker,
                            width="stretch",
                        )
                    measured = validation_progress()
                    if not measured.empty:
                        measured = measured[
                            (measured["model"] == chosen_model)
                            & (measured["training_seed"] == details["selected_seed"])
                        ].sort_values("episode")
                    if len(measured) > 1:
                        st.markdown("**Milestone checks**")
                        best_line = alt.Chart(pd.DataFrame({"episode": [best_episode]})).mark_rule(
                            color="#ea580c", strokeDash=[4, 3]
                        ).encode(x="episode:Q")
                        m1, m2 = st.columns(2)
                        m1.altair_chart(
                            alt.Chart(measured).mark_line(point=True, color="#15803d").encode(
                                x=alt.X("episode:Q", title="Practice trips"),
                                y=alt.Y("delivered:Q", title="Delivery success", axis=alt.Axis(format="%")),
                            ) + best_line,
                            width="stretch",
                        )
                        m2.altair_chart(
                            alt.Chart(measured).mark_line(point=True, color="#7c3aed").encode(
                                x=alt.X("episode:Q", title="Practice trips"),
                                y=alt.Y("delivery_min:Q", title="Avg delivery time (min)"),
                            ) + best_line,
                            width="stretch",
                        )

    step_footer("p1_step", step_idx, STEPS, next_page=("pages/2_Multi_Order_D3QN.py", "Try Several Deliveries"))
