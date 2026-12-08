"""Show simulated multi-order routes snapped to real streets over an illustrative basemap.

The environment operates on a 10x10 grid with no GPS observations for combined trips.
Dataset mode anchors the projection at the first selected order's restaurant, keeps
the delivery zone inside urban streets, and snaps key stop/turn waypoints to real
roads via OSRM (falling back cleanly to projected segments when offline).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from html import escape
from pathlib import Path

import folium
import numpy as np
import pandas as pd

from env import TRAFFIC_MAP, WEATHER_MAP, haversine_km
from ui_cache import fetch_osrm_road_cached
from ui_shared import leaflet_rider_js

FALLBACK_CENTER = (23.2599, 77.4126)  # Illustrative Bhopal centre for custom trips.
COORDS = (
    "Restaurant_latitude", "Restaurant_longitude",
    "Delivery_location_latitude", "Delivery_location_longitude",
)
COLORS = {
    "DQN": "#2563eb",
    "Double DQN": "#7c3aed",
    "Dueling DQN": "#0891b2",
    "D3QN": "#ea580c",
    "Greedy (nearest first)": "#7c3aed",
    "Planner (oracle)": "#334155",
    "D3QN ensemble": "#dc2626",
}
FRIENDLY_NAMES = {
    "DQN": "DQN",
    "Double DQN": "Double DQN",
    "Dueling DQN": "Dueling DQN",
    "D3QN": "D3QN",
    "D3QN ensemble": "D3QN Ensemble",
    "Greedy (nearest first)": "Greedy (Nearest-first)",
    "Planner (oracle)": "Dijkstra (Oracle)",
}


def test_order_locations(csv_path: Path) -> pd.DataFrame:
    """Recreate the environment's filtering and test split to align GPS anchors."""
    frame = pd.read_csv(csv_path)
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        frame[column] = frame[column].astype(str).str.strip()
    frame["traffic"] = frame["Road_traffic_density"].map(TRAFFIC_MAP)
    frame["weather"] = frame["Weather_conditions"].str.split().str[-1].map(WEATHER_MAP)
    frame["multi"] = pd.to_numeric(frame["multiple_deliveries"], errors="coerce")
    time_column = next(column for column in frame if column.lower().replace(" ", "").startswith("time_taken"))
    frame["time_taken"] = pd.to_numeric(frame[time_column].astype(str).str.extract(r"(\d+)")[0])
    for column in COORDS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["distance_km"] = haversine_km(
        frame[COORDS[0]], frame[COORDS[1]], frame[COORDS[2]], frame[COORDS[3]]
    )
    frame = frame.dropna(subset=["traffic", "weather", "multi", "time_taken", "distance_km"])
    frame = frame[(frame[list(COORDS)].abs() > 1).all(axis=1)]
    frame = frame[frame["distance_km"] < 50].reset_index(drop=True)
    # Matches split_orders_3way(..., seed=42): test is sampled first.
    return frame.sample(frac=0.15, random_state=42).reset_index(drop=True)


def _projection(run: dict, setup: dict, locations: pd.DataFrame):
    start_r, start_c = run["pickup"]["restaurants"][0] if run.get("pickup") else run["start"]
    if setup["mode"] == "dataset" and setup.get("order_indices"):
        row = locations.iloc[int(setup["order_indices"][0])]
        lat0, lon0 = float(row[COORDS[0]]), float(row[COORDS[1]])
        first_lat, first_lon = float(row[COORDS[2]]), float(row[COORDS[3]])
        first_r, first_c = run["dests"][0]
        grid_vector = complex(first_c - start_c, start_r - first_r)
        lat_scale = 111.0
        lon_scale = 111.0 * max(0.2, math.cos(math.radians(lat0)))
        geo_vector = complex((first_lon - lon0) * lon_scale, (first_lat - lat0) * lat_scale)
        rotation = (geo_vector / abs(geo_vector)) / (grid_vector / abs(grid_vector)) if (
            abs(geo_vector) > 1e-9 and abs(grid_vector) > 0
        ) else 1
        # Keep cell scale inside the urban road grid (0.30 - 0.55 km/cell) so routes stay on city streets.
        km_per_cell = max(0.30, min(0.55, float(row["distance_km"]) / max(1, abs(first_c - start_c) + abs(first_r - start_r))))
        anchor_text = "centred near the first selected dataset restaurant"
    else:
        lat0, lon0 = FALLBACK_CENTER
        rotation, km_per_cell = 1, 0.42
        anchor_text = "centred on an illustrative city location"

    lon_scale = 111.0 * max(0.2, math.cos(math.radians(lat0)))

    def project(cell):
        row, col = cell
        displacement = complex(col - start_c, start_r - row) * rotation * km_per_cell
        return [lat0 + displacement.imag / 111.0, lon0 + displacement.real / lon_scale]

    return project, anchor_text


def _extract_multi_waypoints(trail, dests, project, max_points: int = 10):
    """Preserve start, customer stops, and key turning corners so OSRM snaps cleanly to roads."""
    if len(trail) <= 2:
        return [project(cell) for cell in trail]
    dest_set = {tuple(d) for d in dests}
    keep_idx = {0, len(trail) - 1}
    corners = []
    for i in range(1, len(trail) - 1):
        cell = tuple(trail[i])
        if cell in dest_set:
            keep_idx.add(i)
        else:
            d1 = (trail[i][0] - trail[i - 1][0], trail[i][1] - trail[i - 1][1])
            d2 = (trail[i + 1][0] - trail[i][0], trail[i + 1][1] - trail[i][1])
            if d1 != d2:
                corners.append(i)
    budget = max(0, max_points - len(keep_idx))
    if corners and budget > 0:
        if len(corners) <= budget:
            keep_idx.update(corners)
        else:
            picks = np.linspace(0, len(corners) - 1, budget, dtype=int)
            keep_idx.update(corners[int(p)] for p in dict.fromkeys(picks))
    return [project(trail[i]) for i in sorted(keep_idx)]


def _fetch_osrm_road(waypoints):
    """Snap multi-stop waypoints to real driving streets via cached OSRM."""
    return fetch_osrm_road_cached(waypoints, timeout=8.0)


def build_map(runs: dict, primary: str, setup: dict, locations: pd.DataFrame) -> tuple[str, str]:
    """Draw road-snapped multi-order routes, jams, and stops centred cleanly over real map tiles."""
    selected = runs[primary]
    project, anchor_text = _projection(selected, setup, locations)
    pickup = selected.get("pickup")
    map_start = pickup["restaurants"][0] if pickup else selected["start"]
    map_view = folium.Map(
        location=project(map_start),
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,
    )
    bounds = [project(map_start)]

    # Only show traffic jam markers near the active route area so the viewport stays crisp.
    active_cells = list(selected["trail"]) + list(selected["dests"])
    if pickup and pickup.get("path"):
        active_cells.extend(pickup["path"])
    min_r = max(0, min(r for r, _ in active_cells) - 1)
    max_r = min(selected["hotspots"].shape[0] - 1, max(r for r, _ in active_cells) + 1)
    min_c = max(0, min(c for _, c in active_cells) - 1)
    max_c = min(selected["hotspots"].shape[1] - 1, max(c for _, c in active_cells) + 1)

    has_hotspots = False
    for row, col in zip(*selected["hotspots"].nonzero()):
        r, c = int(row), int(col)
        if min_r <= r <= max_r and min_c <= c <= max_c:
            has_hotspots = True
            point = project((r, c))
            folium.CircleMarker(
                point, radius=6, color="#b45309", weight=1.5, fill=True,
                fill_color="#f59e0b", fill_opacity=0.82,
                tooltip="Traffic jam zone (2× slower)",
            ).add_to(map_view)

    # Fetch OSRM street geometries in parallel for pickup leg + all compared routes.
    draw_order = [*filter(lambda item: item != primary, runs), primary]
    jobs = {}
    has_pickup_leg = bool(pickup and pickup["steps"])
    if has_pickup_leg:
        jobs["__pickup__"] = [project(cell) for cell in pickup["restaurants"]]
    for name in draw_order:
        jobs[name] = _extract_multi_waypoints(runs[name]["trail"], runs[name]["dests"], project)

    job_keys = list(jobs.keys())
    if len(job_keys) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(job_keys))) as pool:
            snapped = dict(zip(job_keys, pool.map(_fetch_osrm_road, [jobs[k] for k in job_keys])))
    else:
        snapped = {k: _fetch_osrm_road(jobs[k]) for k in job_keys}

    if has_pickup_leg:
        pickup_points = snapped["__pickup__"]
        bounds.extend(pickup_points)
        folium.PolyLine(
            pickup_points, color="#15803d", weight=4.5, opacity=0.95,
            dash_array="9, 6", tooltip=f"Restaurant pickup · {pickup['minutes']:.1f} min",
        ).add_to(map_view)

    legend_routes = []
    for name in draw_order:
        points = snapped[name]
        bounds.extend(points)
        color = COLORS.get(name, "#2563eb")
        display_name = FRIENDLY_NAMES.get(name, name)
        is_primary = name == primary
        dash = None if is_primary else "8, 6"
        if not is_primary:
            folium.PolyLine(
                points, color="#ffffff", weight=6.5, opacity=0.92,
                dash_array=dash, interactive=False,
            ).add_to(map_view)
        folium.PolyLine(
            points, color=color,
            weight=4.8 if is_primary else 3.8,
            opacity=0.94 if is_primary else 0.9,
            dash_array=dash,
            tooltip=f"{display_name}{' (selected)' if is_primary else ''}",
        ).add_to(map_view)
        legend_routes.append((display_name + (" (selected)" if is_primary and len(runs) > 1 else ""), color, is_primary, dash))

    if pickup:
        for index, cell in enumerate(pickup["restaurants"]):
            pt = project(cell)
            bounds.append(pt)
            letter = chr(65 + index)
            description = "Rider starts and collects orders" if index == 0 else "Collects orders"
            if index == len(pickup["restaurants"]) - 1:
                description += "; RL agent route starts"
            folium.Marker(
                pt, tooltip=f"Restaurant {letter} · {description}",
                icon=folium.DivIcon(
                    html=(f'<div style="background:#15803d;color:white;border:2px solid white;'
                          'border-radius:7px;width:28px;height:28px;text-align:center;'
                          f'line-height:24px;font-weight:700;box-shadow:0 1px 5px #555">{letter}</div>'),
                    icon_size=(28, 28), icon_anchor=(14, 14),
                ),
            ).add_to(map_view)
    else:
        start_pt = project(selected["start"])
        bounds.append(start_pt)
        folium.Marker(
            start_pt,
            tooltip="Rider starts here (orders already picked up)",
            icon=folium.DivIcon(
                html=(
                    '<div style="display:inline-flex;align-items:center;gap:4px;background:#15803d;color:#fff;'
                    'border:2px solid #14532d;border-radius:16px;padding:3px 9px;font-family:system-ui;'
                    'font-size:11.5px;font-weight:700;white-space:nowrap;box-shadow:0 2px 5px rgba(15,23,42,.28);'
                    'transform:translate(-50%,-50%)">🛵 Start</div>'
                ),
                icon_size=(76, 26), icon_anchor=(38, 13),
            ),
        ).add_to(map_view)

    delivered_at = {index: step for step, index in selected["events"]}
    has_new_order = False
    for index, cell in enumerate(selected["dests"]):
        point = project(cell)
        bounds.append(point)
        is_new = index >= selected["n_initial"]
        has_new_order = has_new_order or is_new
        colour = "#ea580c" if is_new else "#1d4ed8"
        deadline = selected["deadlines"][index]
        reached = delivered_at.get(index)
        tooltip = (
            f"Customer {index + 1} · target {deadline:.0f} min · "
            + (f"reached at move {reached}" if reached is not None else "not reached")
            + (" · arrived mid-trip" if is_new else "")
        )
        folium.Marker(
            point, tooltip=tooltip,
            icon=folium.DivIcon(
                html=(
                    f'<div style="background:{colour};color:white;border:2px solid white;'
                    'border-radius:50%;width:26px;height:26px;text-align:center;'
                    f'line-height:22px;font-weight:700;box-shadow:0 1px 5px #334155">{index + 1}</div>'
                ),
                icon_size=(26, 26), icon_anchor=(13, 13),
            ),
        ).add_to(map_view)

    lats = [pt[0] for pt in bounds]
    lons = [pt[1] for pt in bounds]
    pad_lat = max((max(lats) - min(lats)) * 0.22, 0.004)
    pad_lon = max((max(lons) - min(lons)) * 0.22, 0.004)
    fit_box = [
        [min(lats) - pad_lat, min(lons) - pad_lon],
        [max(lats) + pad_lat, max(lons) + pad_lon],
    ]
    map_view.fit_bounds(fit_box)

    legend_rows = []
    for label_text, color, is_primary, dash in reversed(legend_routes):
        weight_css = "font-weight:700;" if is_primary else ""
        if dash:
            swatch = f'<span style="display:inline-block;width:18px;height:0;border-top:3.5px dashed {color};"></span>'
        else:
            swatch = f'<span style="display:inline-block;width:18px;height:4px;background:{color};border-radius:2px;"></span>'
        legend_rows.append(
            f'<div style="display:flex;align-items:center;gap:7px;{weight_css}">{swatch}<span>{escape(label_text)}</span></div>'
        )
    if has_pickup_leg:
        legend_rows.append(
            '<div style="display:flex;align-items:center;gap:7px;">'
            '<span style="display:inline-block;width:18px;height:0;border-top:3px dashed #15803d;"></span>'
            '<span>Restaurant pickups</span></div>'
        )
    pin_items = [
        '<span style="display:inline-flex;align-items:center;gap:4px;">'
        '<span style="display:inline-block;width:11px;height:11px;background:#15803d;border-radius:3px;"></span>Start</span>',
        '<span style="display:inline-flex;align-items:center;gap:4px;">'
        '<span style="display:inline-block;width:11px;height:11px;background:#1d4ed8;border-radius:50%;"></span>Customer</span>',
    ]
    if has_new_order:
        pin_items.append(
            '<span style="display:inline-flex;align-items:center;gap:4px;">'
            '<span style="display:inline-block;width:11px;height:11px;background:#ea580c;border-radius:50%;"></span>New order</span>'
        )
    if has_hotspots:
        pin_items.append(
            '<span style="display:inline-flex;align-items:center;gap:4px;">'
            '<span style="display:inline-block;width:10px;height:10px;background:#f59e0b;border:1px solid #b45309;border-radius:50%;"></span>Jam</span>'
        )
    legend_html = (
        '<div style="font-weight:700;margin-bottom:3px;color:#1E293B;font-size:12px;">Map key</div>'
        + "".join(legend_rows)
        + '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:4px;padding-top:4px;border-top:1px solid #E2E8F0;">'
        + "".join(pin_items)
        + "</div>"
    )
    map_var = map_view.get_name()
    leaflet_js = f"""
    <script>
    window.addEventListener("load", function() {{
        var mapObj = window["{map_var}"];
        if (mapObj && typeof L !== "undefined") {{
            var fitBox = {json.dumps(fit_box)};
            var refit = function() {{
                mapObj.invalidateSize();
                mapObj.fitBounds(fitBox, {{paddingTopLeft: [36, 36], paddingBottomRight: [48, 96]}});
            }};
            refit();
            setTimeout(refit, 180);
            if (window.ResizeObserver) {{
                var lastW = 0;
                new ResizeObserver(function(entries) {{
                    var w = entries[0].contentRect.width;
                    if (w > 0 && Math.abs(w - lastW) > 30) {{ lastW = w; refit(); }}
                }}).observe(mapObj.getContainer());
            }}
            var legend = L.control({{position: "bottomright"}});
            legend.onAdd = function() {{
                var div = L.DomUtil.create("div", "info legend");
                div.style.background = "rgba(255, 255, 255, 0.96)";
                div.style.border = "1px solid #CBD5E1";
                div.style.borderRadius = "10px";
                div.style.padding = "8px 11px";
                div.style.fontFamily = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
                div.style.fontSize = "11.5px";
                div.style.color = "#0F172A";
                div.style.boxShadow = "0 2px 8px rgba(15, 23, 42, 0.16)";
                div.style.lineHeight = "1.55";
                div.innerHTML = {json.dumps(legend_html)};
                return div;
            }};
            legend.addTo(mapObj);
        }}
    }});
    </script>
    """
    map_view.get_root().html.add_child(folium.Element(leaflet_js))
    p_coords = (snapped["__pickup__"] + snapped[primary]) if has_pickup_leg else snapped[primary]
    primary_anim = {
        "name": FRIENDLY_NAMES.get(primary, primary),
        "coords": p_coords,
        "minutes": float(selected["info"].get("elapsed_min", 15.0)),
        "color": COLORS.get(primary, "#dc2626"),
    }
    baseline_anim = None
    if "Greedy (nearest first)" in snapped and primary != "Greedy (nearest first)":
        b_coords = (snapped["__pickup__"] + snapped["Greedy (nearest first)"]) if has_pickup_leg else snapped["Greedy (nearest first)"]
        baseline_anim = {
            "name": "Greedy",
            "coords": b_coords,
            "minutes": float(runs["Greedy (nearest first)"]["info"].get("elapsed_min", 15.0)),
            "color": COLORS.get("Greedy (nearest first)", "#7c3aed"),
        }
    map_view.get_root().html.add_child(folium.Element(leaflet_rider_js(map_var, primary_anim, baseline_anim)))

    caption = f"Road-snapped simulated route over a real street map ({anchor_text})."
    return map_view.get_root().render(), caption
