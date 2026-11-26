from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from src.algorithms import RoadGraphCSR, haversine_m
from src.map_loader import load_twin_city_graph

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_PATH = BASE_DIR / "demo" / "places.json"
CSR_CACHE_FILE = BASE_DIR / "data" / "cache" / "road_graph_csr_distance.npz"


def load_csr_graph() -> RoadGraphCSR:
    if CSR_CACHE_FILE.exists():
        return RoadGraphCSR.load_cache(CSR_CACHE_FILE)
    ox_graph = load_twin_city_graph()
    csr = RoadGraphCSR(ox_graph, weight_mode="distance")
    csr.save_cache(CSR_CACHE_FILE)
    return csr


def snap_nearest_node_idx(
    csr: RoadGraphCSR, target_lat: float, target_lon: float
) -> tuple[int, float]:
    """Return (internal_csr_node_idx, distance_in_meters) for nearest road node."""
    cos_lat = math.cos(math.radians(target_lat))
    dlat = (csr.lats - target_lat) * 111_320.0
    dlon = (csr.lons - target_lon) * 111_320.0 * cos_lat
    approx_sq = dlat * dlat + dlon * dlon

    k = min(32, len(approx_sq))
    top_idx = np.argpartition(approx_sq, k - 1)[:k]

    best_idx = int(top_idx[0])
    best_dist = float("inf")
    for idx in top_idx:
        dist = haversine_m(float(csr.lats[idx]), float(csr.lons[idx]), target_lat, target_lon)
        if dist < best_dist:
            best_dist = dist
            best_idx = int(idx)

    return best_idx, best_dist


def _extract_from_loaded_graph() -> list[dict[str, Any]]:
    """Extract named nodes and named edges/ways directly from the OSMnx MultiDiGraph."""
    G = load_twin_city_graph()
    items: list[dict[str, Any]] = []

    for _, data in G.nodes(data=True):
        raw_name = data.get("name")
        if isinstance(raw_name, list):
            raw_name = raw_name[0] if raw_name else ""
        name = str(raw_name or "").strip()
        if not name or "y" not in data or "x" not in data:
            continue

        items.append({
            "name": name,
            "lat": float(data["y"]),
            "lon": float(data["x"]),
            "category": str(data.get("place") or data.get("amenity") or "node"),
        })

    for u, v, _, edata in G.edges(keys=True, data=True):
        raw_name = edata.get("name")
        if isinstance(raw_name, list):
            raw_name = raw_name[0] if raw_name else ""
        name = str(raw_name or "").strip()
        if not name:
            continue

        u_data = G.nodes[u]
        v_data = G.nodes[v]
        lat = (float(u_data["y"]) + float(v_data["y"])) / 2.0
        lon = (float(u_data["x"]) + float(v_data["x"])) / 2.0
        items.append({
            "name": name,
            "lat": lat,
            "lon": lon,
            "category": str(edata.get("highway") or "road"),
        })

    return items


def _centroid_from_ring(ring: list[Any]) -> tuple[float, float] | None:
    if not ring:
        return None
    lons = [float(pt[0]) for pt in ring if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    lats = [float(pt[1]) for pt in ring if isinstance(pt, (list, tuple)) and len(pt) >= 2]
    if not lats or not lons:
        return None
    return (sum(lats) / len(lats), sum(lons) / len(lons))


def _extract_from_geojson(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []

    for feat in raw.get("features", []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        name = str(props.get("name") or "").strip()
        if not name:
            continue

        gtype = geom.get("type")
        coords = geom.get("coordinates")
        latlon: tuple[float, float] | None = None

        if gtype == "Point" and isinstance(coords, (list, tuple)) and len(coords) >= 2:
            latlon = (float(coords[1]), float(coords[0]))
        elif gtype == "Polygon" and isinstance(coords, list) and coords:
            latlon = _centroid_from_ring(coords[0])
        elif gtype == "MultiPolygon" and isinstance(coords, list) and coords and coords[0]:
            latlon = _centroid_from_ring(coords[0][0])

        if latlon is not None:
            items.append({
                "name": name,
                "lat": latlon[0],
                "lon": latlon[1],
                "category": str(props.get("place") or props.get("amenity") or props.get("highway") or "place"),
            })

    return items


def _extract_from_osm_xml(path: Path) -> list[dict[str, Any]]:
    tree = ET.parse(path)
    root = tree.getroot()

    nodes: dict[str, tuple[float, float]] = {}
    items: list[dict[str, Any]] = []

    for elem in root.findall("node"):
        nid = elem.attrib.get("id")
        lat_str = elem.attrib.get("lat")
        lon_str = elem.attrib.get("lon")
        if nid and lat_str and lon_str:
            lat, lon = float(lat_str), float(lon_str)
            nodes[nid] = (lat, lon)

            tags = {t.attrib.get("k"): t.attrib.get("v") for t in elem.findall("tag")}
            name = str(tags.get("name") or "").strip()
            if name:
                items.append({
                    "name": name,
                    "lat": lat,
                    "lon": lon,
                    "category": str(tags.get("place") or tags.get("amenity") or "node"),
                })

    for way in root.findall("way"):
        tags = {t.attrib.get("k"): t.attrib.get("v") for t in way.findall("tag")}
        name = str(tags.get("name") or "").strip()
        if not name:
            continue

        ref_coords = [
            nodes[nd.attrib["ref"]]
            for nd in way.findall("nd")
            if nd.attrib.get("ref") in nodes
        ]
        if ref_coords:
            avg_lat = sum(c[0] for c in ref_coords) / len(ref_coords)
            avg_lon = sum(c[1] for c in ref_coords) / len(ref_coords)
            items.append({
                "name": name,
                "lat": avg_lat,
                "lon": avg_lon,
                "category": str(tags.get("place") or tags.get("amenity") or tags.get("building") or "way"),
            })

    return items


def export_places(
    osm_file: Path | None = None,
    out_path: Path = DEFAULT_OUT_PATH,
    max_snap_dist_m: float = 1500.0,
    limit: int | None = 1500,
) -> list[dict[str, Any]]:
    if osm_file is None:
        candidates = _extract_from_loaded_graph()
    else:
        if not osm_file.exists():
            raise FileNotFoundError(f"OSM input file not found: {osm_file}")
        suffix = osm_file.suffix.lower()
        if suffix in {".geojson", ".json"}:
            candidates = _extract_from_geojson(osm_file)
        elif suffix == ".osm":
            candidates = _extract_from_osm_xml(osm_file)
        else:
            raise ValueError(f"Unsupported OSM format '{suffix}'. Use .geojson, .json, or .osm.")

    csr = load_csr_graph()

    seen_names: set[str] = set()
    places: list[dict[str, Any]] = []

    for item in candidates:
        name = item["name"]
        key = name.casefold()
        if key in seen_names:
            continue

        node_idx, snap_dist_m = snap_nearest_node_idx(
            csr, float(item["lat"]), float(item["lon"])
        )
        if snap_dist_m > max_snap_dist_m:
            continue

        seen_names.add(key)
        slug = "".join(ch if ch.isalnum() else "_" for ch in key).strip("_")
        places.append({
            "id": slug,
            "name": name,
            "category": item["category"],
            "node": node_idx,
            "osm_node": int(csr.idx_to_node[node_idx]),
            "snap_dist_m": round(snap_dist_m, 1),
            "lat": round(float(csr.lats[node_idx]), 6),
            "lon": round(float(csr.lons[node_idx]), 6),
        })

        if limit is not None and len(places) >= limit:
            break

    places.sort(key=lambda p: p["name"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(places, indent=2, ensure_ascii=False), encoding="utf-8")
    return places


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export named OSM places snapped to RoadGraphCSR node indices."
    )
    parser.add_argument(
        "osm_file",
        nargs="?",
        type=Path,
        default=None,
        help="Optional OSM .geojson, .json, or .osm file (defaults to cached/loaded OSMnx graph)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path (default: demo/places.json)",
    )
    parser.add_argument(
        "--max-snap-m",
        type=float,
        default=1500.0,
        help="Max snap distance in meters (default: 1500)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1500,
        help="Max number of places to keep (default: 1500, 0 for all)",
    )
    args = parser.parse_args()

    effective_limit = None if args.limit == 0 else args.limit
    places = export_places(
        osm_file=args.osm_file,
        out_path=args.out,
        max_snap_dist_m=args.max_snap_m,
        limit=effective_limit,
    )
    print(f"Wrote {len(places)} locations to {args.out}")


if __name__ == "__main__":
    main()