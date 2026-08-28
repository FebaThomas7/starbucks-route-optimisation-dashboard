import json
import math
import os
import urllib.parse
import urllib.request

import folium
import pandas as pd
from folium.plugins import PolyLineTextPath

from .metrics import RouteEvaluator, haversine_distance


ROUTE_COLORS = {
    "Minimise Distance": "#00754A",
    "Minimise Cost": "#B45309",
    "Warehouse": "#101828",
}

DEPOT_ROUTE_COLORS = [
    "#00754A",
    "#2563EB",
    "#B45309",
    "#7C3AED",
    "#DC2626",
    "#15803D",
]


def stores_to_dataframe(stores):
    """Convert store objects into the table format used by Streamlit."""
    return pd.DataFrame([
        {
            "Name": store.name,
            "Emirate": store.emirate,
            "Area": store.area,
            "Latitude": store.lat,
            "Longitude": store.lon,
            "Store Count": store.store_count,
        }
        for store in stores
    ])


def valid_route_indices(route, stores):
    """Keep only route indexes that can safely be used with the store list."""
    if not route:
        return []

    valid = []
    for index in route:
        if isinstance(index, int) and 0 <= index < len(stores):
            valid.append(index)
    return valid


def safe_store_at(stores, index):
    """Return a store by index, or None when the route contains bad data."""
    if isinstance(index, int) and 0 <= index < len(stores):
        return stores[index]
    return None


def route_sequence_dataframe(stores, route):
    """Build a readable delivery sequence table for one route."""
    valid_route = valid_route_indices(route, stores)
    if not valid_route:
        return pd.DataFrame(columns=["Stop", "Location", "Emirate", "Area", "Stores Represented"])

    rows = []
    delivery_stop = 0
    for store_index in valid_route:
        store = safe_store_at(stores, store_index)
        if store is None:
            continue
        is_hub = store.store_count == 0 and store_index == valid_route[0]
        if is_hub:
            rows.append({
                "Stop": "Hub",
                "Location": store.name,
                "Emirate": store.emirate,
                "Area": store.area,
                "Stores Represented": "-",
            })
            continue
        delivery_stop += 1
        rows.append({
            "Stop": str(delivery_stop),
            "Location": store.name,
            "Emirate": store.emirate,
            "Area": store.area,
            "Stores Represented": str(store.store_count),
        })

    first_store = safe_store_at(stores, valid_route[0])
    if first_store is not None:
        rows.append({
            "Stop": "Return",
            "Location": first_store.name,
            "Emirate": first_store.emirate,
            "Area": first_store.area,
            "Stores Represented": "-" if first_store.store_count == 0 else str(first_store.store_count),
        })
    return pd.DataFrame(rows)


def warehouse_route_sequence_dataframe(plan):
    """Build a readable delivery sequence table for a warehouse plan."""
    rows = []
    warehouse = plan["warehouse"]
    route_stores = plan.get("route_stores", [])
    valid_route = valid_route_indices(plan.get("route", []), route_stores)
    stop_number = 0
    for store_index in valid_route:
        store = safe_store_at(route_stores, store_index)
        if store is None or store.store_count == 0:
            continue
        stop_number += 1
        rows.append({
            "Stop": str(stop_number),
            "Location": store.name,
            "Emirate": store.emirate,
            "Area": store.area,
            "Stores Represented": str(store.store_count),
        })
    rows.append({
        "Stop": "Return",
        "Location": warehouse.name,
        "Emirate": warehouse.emirate,
        "Area": warehouse.area,
        "Stores Represented": "-",
    })
    return pd.DataFrame(rows)


def nearest_warehouses(stores, warehouses, limit=3):
    """Rank warehouses by distance from the centre of the selected stores."""
    if not stores:
        return pd.DataFrame()

    centre_lat = sum(store.lat for store in stores) / len(stores)
    centre_lon = sum(store.lon for store in stores) / len(stores)
    rows = []

    for warehouse in warehouses:
        distance = haversine_distance(centre_lat, centre_lon, warehouse.lat, warehouse.lon)
        rows.append({
            "Warehouse": warehouse.name,
            "Emirate": warehouse.emirate,
            "Area": warehouse.area,
            "Distance from dataset centre km": distance,
        })

    return pd.DataFrame(rows).sort_values("Distance from dataset centre km").head(limit)


def assign_stores_to_nearest_warehouse(stores, warehouses):
    """Group each store under the closest available warehouse."""
    if not warehouses:
        return []

    clusters = {warehouse.name: {"warehouse": warehouse, "stores": []} for warehouse in warehouses}

    for store in stores:
        nearest = min(
            warehouses,
            key=lambda warehouse: haversine_distance(
                store.lat,
                store.lon,
                warehouse.lat,
                warehouse.lon,
            ),
        )
        clusters[nearest.name]["stores"].append(store)

    return [cluster for cluster in clusters.values() if cluster["stores"]]


def multi_depot_summary_dataframe(plans):
    """Summarise each warehouse route in a compact comparison table."""
    columns = [
        "Warehouse",
        "Emirate",
        "Assigned Stops",
        "Stores Represented",
        "Algorithm",
        "Distance km",
        "Cost GBP",
        "Runtime s",
    ]
    rows = []
    for plan in plans:
        rows.append({
            "Warehouse": plan["warehouse"].name,
            "Emirate": plan["warehouse"].emirate,
            "Assigned Stops": len(plan["assigned_stores"]),
            "Stores Represented": sum(store.store_count for store in plan["assigned_stores"]),
            "Algorithm": plan["algorithm"],
            "Distance km": plan["distance_km"],
            "Cost GBP": plan["cost_gbp"],
            "Runtime s": plan["runtime_s"],
        })
    return pd.DataFrame(rows, columns=columns)


def multi_depot_sequence_dataframe(plans):
    """Flatten all warehouse plans into one route sequence table."""
    columns = [
        "Warehouse",
        "Route Stop",
        "Location",
        "Emirate",
        "Area",
        "Stores Represented",
    ]
    rows = []
    for plan in plans:
        warehouse = plan["warehouse"]
        route_stores = plan.get("route_stores", [])
        valid_route = valid_route_indices(plan.get("route", []), route_stores)
        stop_number = 0
        for store_index in valid_route:
            store = safe_store_at(route_stores, store_index)
            if store is None or store.store_count == 0:
                continue
            stop_number += 1
            rows.append({
                "Warehouse": warehouse.name,
                "Route Stop": str(stop_number),
                "Location": store.name,
                "Emirate": store.emirate,
                "Area": store.area,
                "Stores Represented": str(store.store_count),
            })
        rows.append({
            "Warehouse": warehouse.name,
            "Route Stop": "Return",
            "Location": warehouse.name,
            "Emirate": warehouse.emirate,
            "Area": warehouse.area,
            "Stores Represented": "-",
        })
    return pd.DataFrame(rows, columns=columns)


def relevant_warehouses_for_stores(stores, warehouses):
    emirates = {store.emirate for store in stores}
    return [warehouse for warehouse in warehouses if warehouse.emirate in emirates]


def single_route_legend_html(objective_name):
    route_color = ROUTE_COLORS.get(objective_name, "#00754A")
    return f'''
    <div class="map-legend-card">
        <div class="map-legend-title">Map legend</div>
        <div><span class="legend-line" style="background:{route_color};"></span> Recommended route ({objective_name})</div>
        <div><span class="legend-stop" style="border-color:{route_color}; color:{route_color};">1</span> Numbered delivery stop</div>
        <div><span class="legend-depot">W</span> Warehouse / depot option</div>
    </div>
    '''


def multi_depot_legend_html(plans):
    rows = ['<div class="map-legend-title">Multi-depot legend</div>']
    for plan in plans:
        rows.append(
            f'<div><span class="legend-line" style="background:{plan["color"]};"></span> W{plan["warehouse_number"]} - {plan["warehouse"].name}</div>'
        )
    rows.append('<div><span class="legend-depot">W</span> Depot marker</div>')
    return f'<div class="map-legend-card">{"".join(rows)}</div>'


def _fit_bounds(route_map_object, points):
    if not points:
        return
    route_map_object.fit_bounds(points, padding=(35, 35))


def _number_marker_html(label, color, size=22):
    font_size = 10 if len(str(label)) <= 2 else 9
    return f'''
    <div style="
        min-width: {size}px;
        height: {size}px;
        border-radius: 999px;
        background: white;
        color: {color};
        border: 2px solid {color};
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: {font_size}px;
        font-weight: 800;
        padding: 0 4px;
        box-shadow: 0 1px 3px rgba(16,24,40,0.25);
    ">{label}</div>
    '''


def _depot_marker_html(label, color="#101828"):
    return f'''
    <div style="
        min-width: 74px;
        height: 38px;
        border-radius: 20px;
        background: {color};
        color: white;
        border: 3px solid white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 850;
        padding: 0 10px;
        box-shadow: 0 3px 8px rgba(16,24,40,0.38);
    ">{label}</div>
    '''


def _add_route_line(route_map_object, points, color, tooltip):
    polyline = folium.PolyLine(
        points,
        color=color,
        weight=5,
        opacity=0.9,
        tooltip=tooltip,
    ).add_to(route_map_object)
    PolyLineTextPath(
        polyline,
        "     >     ",
        repeat=True,
        offset=8,
        attributes={
            "fill": color,
            "font-weight": "900",
            "font-size": "18",
        },
    ).add_to(route_map_object)
    return polyline


def _add_map_legend(route_map_object, title, rows):
    row_html = []
    for color, label in rows:
        row_html.append(
            f'''
            <div style="display:flex; align-items:center; gap:8px; margin-top:6px;">
                <span style="width:26px; height:4px; border-radius:999px; background:{color}; display:inline-block;"></span>
                <span>{label}</span>
            </div>
            '''
        )
    html = f'''
    <div style="
        position: fixed;
        bottom: 18px;
        right: 18px;
        z-index: 9999;
        background: rgba(255,255,255,0.96);
        color: #101828;
        border: 1px solid #D0D5DD;
        border-left: 4px solid #00754A;
        border-radius: 8px;
        padding: 9px 11px;
        font-family: Arial, sans-serif;
        font-size: 12px;
        max-width: 300px;
        box-shadow: 0 2px 8px rgba(16,24,40,0.18);
    ">
        <div style="font-weight: 850; margin-bottom: 3px;">{title}</div>
        {''.join(row_html)}
        <div style="display:flex; align-items:center; gap:8px; margin-top:6px;">
            <span style="min-width:20px; height:20px; border-radius:999px; border:2px solid #00754A; display:inline-flex; align-items:center; justify-content:center; font-size:10px; font-weight:800;">1</span>
            <span>Numbered stop marker</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-top:6px;">
            <span style="min-width:26px; height:18px; border-radius:999px; background:#101828; color:white; display:inline-flex; align-items:center; justify-content:center; font-size:9px; font-weight:800;">W</span>
            <span>Depot / warehouse</span>
        </div>
    </div>
    '''
    route_map_object.get_root().html.add_child(folium.Element(html))


def _routing_provider_config():
    """Read optional road-routing settings from environment variables."""
    provider = os.getenv("ROUTING_SERVICE", "").strip().lower()
    osrm_base_url = os.getenv("OSRM_BASE_URL", "").strip()
    if osrm_base_url:
        return "osrm", osrm_base_url.rstrip("/")
    if provider == "osrm":
        return "osrm", "https://router.project-osrm.org"
    return "", ""


def _osrm_route_points(points):
    """Ask OSRM for road geometry when routing is explicitly enabled."""
    if len(points) < 2:
        return None

    _, base_url = _routing_provider_config()
    if not base_url:
        return None

    coordinates = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in points)
    query = urllib.parse.urlencode({
        "overview": "full",
        "geometries": "geojson",
        "steps": "false",
    })
    url = f"{base_url}/route/v1/driving/{coordinates}?{query}"

    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None

    routes = payload.get("routes") or []
    if not routes:
        return None

    coordinates = routes[0].get("geometry", {}).get("coordinates") or []
    if not coordinates:
        return None

    return [(lat, lon) for lon, lat in coordinates]


def _route_geometry(points):
    """Return road geometry when available, otherwise use straight map links."""
    provider, _ = _routing_provider_config()
    if provider == "osrm":
        road_points = _osrm_route_points(points)
        if road_points:
            return road_points, "Road-based route via OSRM"
    return points, "Estimated coordinate connection"


def _add_route_status(route_map_object, status_text):
    html = f'''
    <div style="
        position: fixed;
        bottom: 18px;
        left: 18px;
        z-index: 9999;
        background: rgba(14, 31, 24, 0.95);
        color: white;
        border: 1px solid #24483A;
        border-left: 4px solid #00A862;
        border-radius: 8px;
        padding: 8px 10px;
        font-family: Arial, sans-serif;
        font-size: 12px;
        max-width: 280px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.28);
    ">
        <b>Route geometry</b><br>{status_text}
    </div>
    '''
    route_map_object.get_root().html.add_child(folium.Element(html))


def route_map(stores, route=None, warehouses=None, objective_name="Minimise Distance"):
    """Create a Folium map for a single route scenario."""
    centre = [
        sum(store.lat for store in stores) / len(stores),
        sum(store.lon for store in stores) / len(stores),
    ]
    route_map_object = folium.Map(location=centre, zoom_start=11, tiles="CartoDB positron")
    route_color = ROUTE_COLORS.get(objective_name, "#00754A")
    bounds_points = []

    if warehouses:
        for warehouse_number, warehouse in enumerate(warehouses, start=1):
            bounds_points.append([warehouse.lat, warehouse.lon])
            folium.Marker(
                [warehouse.lat, warehouse.lon],
                tooltip=(
                    f"W{warehouse_number} Depot | {warehouse.name} | "
                    f"{warehouse.area}, {warehouse.emirate}"
                ),
                popup=(
                    f"<b>W{warehouse_number} Depot</b><br>"
                    f"<b>Warehouse:</b> {warehouse.name}<br>"
                    f"<b>Area:</b> {warehouse.area}<br>"
                    f"<b>Emirate:</b> {warehouse.emirate}<br>"
                    f"<b>Latitude:</b> {warehouse.lat:.5f}<br>"
                    f"<b>Longitude:</b> {warehouse.lon:.5f}"
                ),
                icon=folium.DivIcon(html=_depot_marker_html(f"W{warehouse_number} Depot")),
            ).add_to(route_map_object)

    if route:
        valid_route = valid_route_indices(route, stores)
        route_points = [(stores[index].lat, stores[index].lon) for index in valid_route]
        if route_points:
            route_points.append(route_points[0])
        bounds_points.extend([[lat, lon] for lat, lon in route_points])
        display_points, route_status = _route_geometry(route_points)
        _add_route_line(
            route_map_object,
            display_points,
            route_color,
            f"{route_status}: {objective_name}",
        )
        _add_route_status(route_map_object, route_status)

        depot_name = warehouses[0].name if warehouses else stores[valid_route[0]].name if valid_route else "N/A"
        delivery_order = 0
        for order, store_index in enumerate(valid_route, start=1):
            store = safe_store_at(stores, store_index)
            if store is None:
                continue
            is_hub = store.store_count == 0 or (valid_route and store_index == valid_route[0])
            if is_hub:
                continue
            delivery_order += 1
            folium.Marker(
                [store.lat, store.lon],
                tooltip=(
                    f"Stop {delivery_order} | {store.name} | {store.area} | "
                    f"{store.store_count} store(s) | Hub: {depot_name}"
                ),
                popup=(
                    f"<b>Store:</b> {store.name}<br>"
                    f"<b>Assigned hub:</b> {depot_name}<br>"
                    f"<b>Emirate:</b> {store.emirate}<br>"
                    f"<b>Area:</b> {store.area}<br>"
                    f"<b>Stores represented:</b> {store.store_count}<br>"
                    f"<b>Latitude:</b> {store.lat:.5f}<br>"
                    f"<b>Longitude:</b> {store.lon:.5f}<br>"
                    f"<b>Route order:</b> {delivery_order}"
                ),
                icon=folium.DivIcon(html=_number_marker_html(delivery_order, route_color, size=22)),
            ).add_to(route_map_object)
    else:
        for index, store in enumerate(stores):
            bounds_points.append([store.lat, store.lon])
            folium.CircleMarker(
                [store.lat, store.lon],
                radius=5,
                color=store.color if store.color != "lightblue" else "#2563EB",
                fill=True,
                fill_color=store.color if store.color != "lightblue" else "#2563EB",
                fill_opacity=0.8,
                tooltip=f"{index}. {store.name} | {store.area} | {store.store_count} store(s)",
                popup=f"<b>Store:</b> {store.name}<br><b>Area:</b> {store.area}<br><b>Stores represented:</b> {store.store_count}",
            ).add_to(route_map_object)

    _add_map_legend(
        route_map_object,
        "Single Route Legend",
        [(route_color, f"Recommended route: {objective_name}")],
    )
    _fit_bounds(route_map_object, bounds_points)
    return route_map_object


def multi_depot_route_map(plans):
    """Create a Folium map for multiple warehouse route plans."""
    all_points = []
    for plan in plans:
        all_points.append([plan["warehouse"].lat, plan["warehouse"].lon])
        all_points.extend([store.lat, store.lon] for store in plan["assigned_stores"])

    centre = [
        sum(point[0] for point in all_points) / len(all_points),
        sum(point[1] for point in all_points) / len(all_points),
    ]
    route_map_object = folium.Map(location=centre, zoom_start=10, tiles="CartoDB positron")
    route_statuses = set()

    for plan in plans:
        warehouse = plan["warehouse"]
        color = plan["color"]
        route_stores = plan["route_stores"]
        route = plan["route"]
        warehouse_label = f"W{plan['warehouse_number']} Depot"

        folium.Marker(
            [warehouse.lat, warehouse.lon],
            tooltip=(
                f"{warehouse_label} | {warehouse.name} | "
                f"{warehouse.area}, {warehouse.emirate} | {len(plan['assigned_stores'])} assigned stops"
            ),
            popup=(
                f"<b>{warehouse_label}</b><br>"
                f"<b>Warehouse:</b> {warehouse.name}<br>"
                f"<b>Area:</b> {warehouse.area}<br>"
                f"<b>Emirate:</b> {warehouse.emirate}<br>"
                f"<b>Assigned stops:</b> {len(plan['assigned_stores'])}<br>"
                f"<b>Latitude:</b> {warehouse.lat:.5f}<br>"
                f"<b>Longitude:</b> {warehouse.lon:.5f}"
            ),
            icon=folium.DivIcon(html=_depot_marker_html(warehouse_label, color="#101828")),
        ).add_to(route_map_object)

        valid_route = valid_route_indices(route, route_stores)
        route_points = [(route_stores[index].lat, route_stores[index].lon) for index in valid_route]
        if route_points:
            route_points.append(route_points[0])
        display_points, route_status = _route_geometry(route_points)
        route_statuses.add(route_status)
        _add_route_line(
            route_map_object,
            display_points,
            color,
            f"{route_status}: {warehouse.name}",
        )

        stop_number = 0
        for store_index in valid_route:
            store = safe_store_at(route_stores, store_index)
            if store is None or store.store_count == 0:
                continue
            stop_number += 1
            marker_label = f"W{plan['warehouse_number']}-{stop_number}"
            folium.Marker(
                [store.lat, store.lon],
                tooltip=(
                    f"{marker_label} | {store.name} | {store.area} | "
                    f"{store.store_count} store(s)"
                ),
                popup=(
                    f"<b>Stop label:</b> {marker_label}<br>"
                    f"<b>Store:</b> {store.name}<br>"
                    f"<b>Depot/Warehouse:</b> {warehouse.name}<br>"
                    f"<b>Emirate:</b> {store.emirate}<br>"
                    f"<b>Area:</b> {store.area}<br>"
                    f"<b>Stores represented:</b> {store.store_count}<br>"
                    f"<b>Latitude:</b> {store.lat:.5f}<br>"
                    f"<b>Longitude:</b> {store.lon:.5f}<br>"
                    f"<b>Route order:</b> {stop_number}"
                ),
                icon=folium.DivIcon(html=_number_marker_html(marker_label, color, size=22)),
            ).add_to(route_map_object)

    if route_statuses == {"Road-based route via OSRM"}:
        status_text = "Road-based routes via OSRM"
    elif "Road-based route via OSRM" in route_statuses:
        status_text = "Mixed: OSRM roads where available, estimated links otherwise"
    else:
        status_text = "Estimated coordinate connections"
    _add_route_status(route_map_object, status_text)
    _add_map_legend(
        route_map_object,
        "Multi-Depot Legend",
        [(plan["color"], f"W{plan['warehouse_number']} - {plan['warehouse'].name}") for plan in plans],
    )
    _fit_bounds(route_map_object, all_points)
    return route_map_object


def brute_force_route_count(number_of_stops):
    return math.factorial(number_of_stops - 1)


def dataset_summary(stores):
    """Return basic checks used to explain the selected dataset."""
    evaluator = RouteEvaluator(stores)
    return {
        "stops": len(stores),
        "stores_represented": sum(store.store_count for store in stores),
        "distance_matrix_symmetric": evaluator.is_symmetric(),
    }

