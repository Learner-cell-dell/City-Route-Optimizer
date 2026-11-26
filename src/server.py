from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from src.algorithms import (
    ALTIndex,
    RoadGraphCSR,
    RouteResult,
    run_alt,
    run_astar,
    run_bidirectional_dijkstra,
    run_dijkstra,
)
from src.map_loader import load_twin_city_graph

BASE_DIR = Path(__file__).resolve().parent.parent
DEMO_DIR = BASE_DIR / "demo"
CACHE_DIR = BASE_DIR / "data" / "cache"
PLACES_FILE = DEMO_DIR / "places.json"
CSR_CACHE_FILE = CACHE_DIR / "road_graph_csr_distance.npz"
ALT_CACHE_FILE = CACHE_DIR / "alt_index_k12_distance.npz"
DEFAULT_SPEED_KMH = 35.0
ALT_LANDMARKS_K = 12


def _load_graph_and_alt() -> tuple[RoadGraphCSR, ALTIndex]:
    if CSR_CACHE_FILE.exists():
        print(f"Loading cached CSR graph from {CSR_CACHE_FILE}...")
        csr = RoadGraphCSR.load_cache(CSR_CACHE_FILE)
    else:
        ox_graph = load_twin_city_graph()
        print("Building RoadGraphCSR...")
        csr = RoadGraphCSR(ox_graph, weight_mode="distance")
        csr.save_cache(CSR_CACHE_FILE)

    if ALT_CACHE_FILE.exists():
        print(f"Loading cached ALT index from {ALT_CACHE_FILE}...")
        alt_index = ALTIndex.load_cache(csr, ALT_CACHE_FILE)
    else:
        print(f"Building ALTIndex (k={ALT_LANDMARKS_K})...")
        alt_index = ALTIndex(csr, k=ALT_LANDMARKS_K)
        alt_index.save_cache(ALT_CACHE_FILE)

    return csr, alt_index


app = Flask(__name__, static_folder=str(DEMO_DIR), static_url_path="")

csr, alt_index = _load_graph_and_alt()


def _idx_to_latlon(node_idx: int) -> list[float]:
    return [float(csr.lats[node_idx]), float(csr.lons[node_idx])]


def _nodes_to_coords(osm_nodes: list[int]) -> list[list[float]]:
    coords: list[list[float]] = []
    for osm_nid in osm_nodes:
        idx = csr.node_to_idx.get(int(osm_nid))
        if idx is not None:
            coords.append(_idx_to_latlon(int(idx)))
    return coords


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_m = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = (
        math.sin(dp / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    )
    return 2.0 * radius_m * math.asin(min(1.0, math.sqrt(a)))


def _path_distance_km(coords: list[list[float]]) -> float:
    total_m = 0.0
    for i in range(1, len(coords)):
        lat1, lon1 = coords[i - 1]
        lat2, lon2 = coords[i]
        total_m += _haversine_m(lat1, lon1, lat2, lon2)
    return total_m / 1000.0


def _run_algorithm(algo: str, start_idx: int, end_idx: int) -> RouteResult:
    key = algo.strip().lower()
    if key == "dijkstra":
        return run_dijkstra(csr, start_idx, end_idx)
    if key in {"bidir", "bidirectional", "bidirectional_dijkstra"}:
        return run_bidirectional_dijkstra(csr, start_idx, end_idx)
    if key in {"astar", "a_star"}:
        return run_astar(csr, start_idx, end_idx)
    if key == "alt":
        return run_alt(csr, alt_index, start_idx, end_idx)
    raise ValueError(f"Unsupported algorithm '{algo}'. Choose from: dijkstra, bidir, astar, alt.")


def _serialize_result(res: RouteResult) -> dict[str, Any]:
    path_coords = _nodes_to_coords(res.path_nodes)
    explored_coords = _nodes_to_coords(res.explored_nodes)

    has_finite_cost = math.isfinite(res.cost)
    if csr.weight_mode == "distance" and has_finite_cost and res.cost > 0:
        distance_km = float(res.cost) / 1000.0
    else:
        distance_km = _path_distance_km(path_coords)

    travel_time_min = (distance_km / DEFAULT_SPEED_KMH) * 60.0

    return {
        "algorithm": res.algorithm,
        "cost": float(res.cost) if has_finite_cost else None,
        "distance_km": round(distance_km, 2),
        "travel_time_min": round(travel_time_min, 1),
        "settled": int(res.settled_nodes),
        "pushes": int(res.pq_pushes),
        "elapsed_ms": round(float(res.runtime_ms), 2),
        "path": path_coords,
        "explored": explored_coords,
    }


@app.get("/")
def index():
    return send_from_directory(str(DEMO_DIR), "index.html")


@app.get("/api/places")
def get_places():
    if not PLACES_FILE.exists():
        return jsonify([])
    return jsonify(json.loads(PLACES_FILE.read_text(encoding="utf-8")))


@app.get("/api/route")
def route():
    try:
        start_raw = request.args.get("start")
        end_raw = request.args.get("end")
        if start_raw is None or end_raw is None:
            return jsonify({"error": "Missing 'start' or 'end' query parameter."}), 400

        start_idx = int(start_raw)
        end_idx = int(end_raw)
        algo = request.args.get("algo", "alt")

        if not (0 <= start_idx < csr.n) or not (0 <= end_idx < csr.n):
            return jsonify({"error": f"Node index out of range [0, {csr.n - 1}]."}), 400

        res = _run_algorithm(algo, start_idx, end_idx)
        return jsonify(_serialize_result(res))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Route computation failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)