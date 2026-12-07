"""Show simulated multi-order grid routes on an illustrative street basemap.

The environment has no GPS observations for the combined trip. Dataset mode
anchors the drawing at the first selected order's restaurant; all routes and
customer pins remain projected grid coordinates, not recorded road journeys.
"""
from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

import folium
import pandas as pd

from env import TRAFFIC_MAP, WEATHER_MAP, haversine_km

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
    "Greedy (nearest first)": "#94a3b8",
    "Planner (oracle)": "#334155",
    "D3QN ensemble": "#dc2626",
}
FRIENDLY_NAMES = {
    "DQN": "DQN",
    "Double DQN": "Double DQN",
    "Dueling DQN": "Dueling DQN",
    "D3QN": "D3QN",
    "D3QN ensemble": "D3QN voting team",
    "Greedy (nearest first)": "Nearest customer first",
    "Planner (oracle)": "Perfect-knowledge planner",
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
        km_per_cell = max(0.35, min(1.2, float(row["distance_km"]) / max(1, abs(first_c - start_c) + abs(first_r - start_r))))
        anchor_text = "centred near the first selected dataset restaurant"
    else:
        lat0, lon0 = FALLBACK_CENTER
        rotation, km_per_cell = 1, 0.6
        anchor_text = "centred on an illustrative city location"

    lon_scale = 111.0 * max(0.2, math.cos(math.radians(lat0)))

    def project(cell):
        row, col = cell
        displacement = complex(col - start_c, start_r - row) * rotation * km_per_cell
        return [lat0 + displacement.imag / 111.0, lon0 + displacement.real / lon_scale]

    return project, anchor_text


def build_map(runs: dict, primary: str, setup: dict, locations: pd.DataFrame) -> tuple[str, str]:
    """Draw the exact simulated cell paths and stop order over real map tiles."""
    selected = runs[primary]
    project, anchor_text = _projection(selected, setup, locations)
    pickup = selected.get("pickup")
    map_start = pickup["restaurants"][0] if pickup else selected["start"]
    map_view = folium.Map(
        location=project(map_start),
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,
    )
    bounds = [project(map_start)]

    has_hotspots = False
    for row, col in zip(*selected["hotspots"].nonzero()):
        has_hotspots = True
        point = project((int(row), int(col)))
        folium.CircleMarker(
            point, radius=4, color="#d97706", weight=1, fill=True,
            fill_color="#fbbf24", fill_opacity=0.65,
            tooltip="Traffic jam block (2× slower)",
        ).add_to(map_view)

    has_pickup_leg = bool(pickup and pickup["steps"])
    if has_pickup_leg:
        pickup_points = [project(cell) for cell in pickup["path"]]
        bounds.extend(pickup_points)
        folium.PolyLine(
            pickup_points, color="#15803d", weight=5, opacity=0.95,
            dash_array="9, 6", tooltip=f"Restaurant pickup · {pickup['minutes']:.1f} min",
        ).add_to(map_view)

    # Draw other policies first so the selected route remains visible on top.
    draw_order = [*filter(lambda item: item != primary, runs), primary]
    legend_routes = []
    for name in draw_order:
        points = [project(cell) for cell in runs[name]["trail"]]
        bounds.extend(points)
        color = COLORS.get(name, "#2563eb")
        display_name = FRIENDLY_NAMES.get(name, name)
        is_primary = name == primary
        folium.PolyLine(
            points, color=color,
            weight=5 if is_primary else 3,
            opacity=0.92 if is_primary else 0.6,
            tooltip=f"{display_name}{' (selected)' if is_primary else ''}",
        ).add_to(map_view)
        legend_routes.append((display_name + (" (selected)" if is_primary and len(runs) > 1 else ""), color, is_primary))

    if pickup:
        for index, cell in enumerate(pickup["restaurants"]):
            letter = chr(65 + index)
            description = "Rider starts and collects orders" if index == 0 else "Collects orders"
            if index == len(pickup["restaurants"]) - 1:
                description += "; AI route starts"
            folium.Marker(
                project(cell), tooltip=f"Restaurant {letter} · {description}",
                icon=folium.DivIcon(
                    html=(f'<div style="background:#15803d;color:white;border:2px solid white;'
                          'border-radius:7px;width:28px;height:28px;text-align:center;'
                          f'line-height:24px;font-weight:700;box-shadow:0 1px 5px #555">{letter}</div>'),
                    icon_size=(28, 28), icon_anchor=(14, 14),
                ),
            ).add_to(map_view)
    else:
        folium.Marker(
            project(selected["start"]),
            tooltip="Rider starts here (orders already picked up)",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(map_view)

    delivered_at = {index: step for step, index in selected["events"]}
    has_new_order = False
    for index, cell in enumerate(selected["dests"]):
        point = project(cell)
        bounds.append(point)
        is_new = index >= selected["n_initial"]
        has_new_order = has_new_order or is_new
        colour = "#ea580c" if is_new else "#2563eb"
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
                    'border-radius:50%;width:25px;height:25px;text-align:center;'
                    f'line-height:21px;font-weight:700;box-shadow:0 1px 5px #555">{index + 1}</div>'
                ),
                icon_size=(25, 25), icon_anchor=(12, 12),
            ),
        ).add_to(map_view)

    lats = [pt[0] for pt in bounds]
    lons = [pt[1] for pt in bounds]
    pad_lat = max((max(lats) - min(lats)) * 0.16, 0.003)
    pad_lon = max((max(lons) - min(lons)) * 0.16, 0.003)
    fit_box = [
        [min(lats) - pad_lat, min(lons) - pad_lon],
        [max(lats) + pad_lat, max(lons) + pad_lon],
    ]
    map_view.fit_bounds(fit_box)

    # Native Leaflet legend + iframe ResizeObserver refit (matches Page 1).
    legend_rows = []
    # Put primary route first in legend for easy scanning.
    for label_text, color, is_primary in reversed(legend_routes):
        thickness = "4px" if is_primary else "2.5px"
        weight_css = "font-weight:700;" if is_primary else ""
        legend_rows.append(
            f'<div style="display:flex;align-items:center;gap:7px;{weight_css}">'
            f'<span style="display:inline-block;width:18px;height:{thickness};background:{color};border-radius:2px;"></span>'
            f'<span>{escape(label_text)}</span></div>'
        )
    if has_pickup_leg:
        legend_rows.append(
            '<div style="display:flex;align-items:center;gap:7px;">'
            '<span style="display:inline-block;width:18px;height:0;border-top:3px dashed #15803d;"></span>'
            '<span>Restaurant pickups</span></div>'
        )
    pin_items = [
        '<span style="display:inline-flex;align-items:center;gap:4px;">'
        '<span style="display:inline-block;width:12px;height:12px;background:#15803d;border-radius:3px;"></span>Start</span>',
        '<span style="display:inline-flex;align-items:center;gap:4px;">'
        '<span style="display:inline-block;width:12px;height:12px;background:#2563eb;border-radius:50%;"></span>Customer</span>',
    ]
    if has_new_order:
        pin_items.append(
            '<span style="display:inline-flex;align-items:center;gap:4px;">'
            '<span style="display:inline-block;width:12px;height:12px;background:#ea580c;border-radius:50%;"></span>New order</span>'
        )
    if has_hotspots:
        pin_items.append(
            '<span style="display:inline-flex;align-items:center;gap:4px;">'
            '<span style="display:inline-block;width:10px;height:10px;background:#fbbf24;border:1px solid #d97706;border-radius:50%;"></span>Jam</span>'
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

    caption = f"Projected 10×10 grid route over a real street map ({anchor_text})."
    return map_view.get_root().render(), caption
