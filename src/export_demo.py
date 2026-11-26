import heapq
import json
import math
from pathlib import Path
import time
import numpy as np
import osmnx as ox

from src.algorithms import ALTIndex, RoadGraphCSR, _reconstruct_path
from src.map_loader import load_twin_city_graph


PROCESSED_DIR = Path("data/processed")
DEMO_DIR = Path("demo")


def get_cached_csr_and_alt(
    weight_mode: str = "distance",
    k: int = 12,
) -> tuple[RoadGraphCSR, ALTIndex, float, float]:
    """Load or build cached CSR and ALT artifacts in data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    csr_path = PROCESSED_DIR / f"csr_{weight_mode}.npz"
    alt_path = PROCESSED_DIR / f"alt_{weight_mode}_k{k}.npz"

    if csr_path.exists():
        csr = RoadGraphCSR.load_cache(csr_path)
    else:
        G = load_twin_city_graph()
        csr = RoadGraphCSR(G, weight_mode=weight_mode)
        csr.save_cache(csr_path)

    t0 = time.perf_counter()
    if alt_path.exists():
        alt = ALTIndex.load_cache(csr, alt_path)
        build_s = 0.0
    else:
        alt = ALTIndex(csr, k=k)
        alt.save_cache(alt_path)
        build_s = time.perf_counter() - t0

    table_mb = (alt.dist_from_l.nbytes + alt.dist_to_l.nbytes) / (1024 * 1024)
    return csr, alt, build_s, table_mb


def alt_admissible_bound(alt: ALTIndex, u: int, goal: int) -> float:
    b1 = float(np.max(alt.dist_from_l[:, goal] - alt.dist_from_l[:, u]))
    b2 = float(np.max(alt.dist_to_l[:, u] - alt.dist_to_l[:, goal]))
    alt_h = max(0.0, b1, b2)
    if not math.isfinite(alt_h):
        alt_h = 0.0
    return max(alt_h, alt.graph.h_cost(u, goal))


def trace_dijkstra(graph: RoadGraphCSR, start: int, goal: int) -> dict:
    t0 = time.perf_counter()
    inf = float("inf")
    dist = np.full(graph.n, inf, dtype=np.float64)
    parent = np.full(graph.n, -1, dtype=np.int32)
    closed = np.zeros(graph.n, dtype=bool)
    dist[start] = 0.0
    pq = [(0.0, start)]
    settled_coords = []

    while pq:
        d, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True
        settled_coords.append(
            [round(float(graph.lats[u]), 6), round(float(graph.lons[u]), 6), len(settled_coords)]
        )
        if u == goal:
            break
        for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
            v = int(graph.fwd_to[idx])
            if not closed[v]:
                nd = d + float(graph.fwd_w[idx])
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

    ms = (time.perf_counter() - t0) * 1000.0
    path_ids = _reconstruct_path(parent, start, goal, graph.idx_to_node)
    path_coords = [
        [round(float(graph.lats[graph.node_to_idx[nid]]), 6), round(float(graph.lons[graph.node_to_idx[nid]]), 6)]
        for nid in path_ids
    ]
    return {
        "name": "Stage 1: Dijkstra",
        "cost": round(float(dist[goal]), 2),
        "runtime_ms": round(ms, 2),
        "settled_count": len(settled_coords),
        "settled": settled_coords,
        "route": path_coords,
    }


def trace_bidirectional(graph: RoadGraphCSR, start: int, goal: int) -> dict:
    t0 = time.perf_counter()
    inf = float("inf")
    f_dist = np.full(graph.n, inf, dtype=np.float64)
    b_dist = np.full(graph.n, inf, dtype=np.float64)
    f_parent = np.full(graph.n, -1, dtype=np.int32)
    b_parent = np.full(graph.n, -1, dtype=np.int32)
    f_closed = np.zeros(graph.n, dtype=bool)
    b_closed = np.zeros(graph.n, dtype=bool)

    f_dist[start] = 0.0
    b_dist[goal] = 0.0
    f_pq = [(0.0, start)]
    b_pq = [(0.0, goal)]
    best_cost = inf
    meet_node = -1
    settled_coords = []

    while f_pq and b_pq:
        if f_pq[0][0] + b_pq[0][0] >= best_cost:
            break
        if f_pq[0][0] <= b_pq[0][0]:
            d, u = heapq.heappop(f_pq)
            if f_closed[u]:
                continue
            f_closed[u] = True
            settled_coords.append(
                [round(float(graph.lats[u]), 6), round(float(graph.lons[u]), 6), len(settled_coords)]
            )
            for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
                v = int(graph.fwd_to[idx])
                nd = d + float(graph.fwd_w[idx])
                if nd < f_dist[v]:
                    f_dist[v] = nd
                    f_parent[v] = u
                    heapq.heappush(f_pq, (nd, v))
                if b_dist[v] < inf and nd + b_dist[v] < best_cost:
                    best_cost = nd + b_dist[v]
                    meet_node = v
        else:
            d, u = heapq.heappop(b_pq)
            if b_closed[u]:
                continue
            b_closed[u] = True
            settled_coords.append(
                [round(float(graph.lats[u]), 6), round(float(graph.lons[u]), 6), len(settled_coords)]
            )
            for idx in range(graph.rev_head[u], graph.rev_head[u + 1]):
                v = int(graph.rev_to[idx])
                nd = d + float(graph.rev_w[idx])
                if nd < b_dist[v]:
                    b_dist[v] = nd
                    b_parent[v] = u
                    heapq.heappush(b_pq, (nd, v))
                if f_dist[v] < inf and f_dist[v] + nd < best_cost:
                    best_cost = f_dist[v] + nd
                    meet_node = v

    ms = (time.perf_counter() - t0) * 1000.0
    path_coords = []
    if meet_node != -1 and math.isfinite(best_cost):
        f_part = _reconstruct_path(f_parent, start, meet_node, graph.idx_to_node)
        b_part = []
        cur = int(b_parent[meet_node])
        while cur >= 0:
            b_part.append(int(graph.idx_to_node[cur]))
            if cur == goal:
                break
            cur = int(b_parent[cur])
        path_coords = [
            [round(float(graph.lats[graph.node_to_idx[nid]]), 6), round(float(graph.lons[graph.node_to_idx[nid]]), 6)]
            for nid in (f_part + b_part)
        ]

    return {
        "name": "Stage 2: Bidir Dijkstra",
        "cost": round(float(best_cost), 2),
        "runtime_ms": round(ms, 2),
        "settled_count": len(settled_coords),
        "settled": settled_coords,
        "route": path_coords,
    }


def trace_heuristic(graph: RoadGraphCSR, start: int, goal: int, name: str, h_fn) -> dict:
    t0 = time.perf_counter()
    inf = float("inf")
    g_score = np.full(graph.n, inf, dtype=np.float64)
    parent = np.full(graph.n, -1, dtype=np.int32)
    closed = np.zeros(graph.n, dtype=bool)
    g_score[start] = 0.0
    pq = [(h_fn(start, goal), 0.0, start)]
    settled_coords = []

    while pq:
        _, g, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True
        settled_coords.append(
            [round(float(graph.lats[u]), 6), round(float(graph.lons[u]), 6), len(settled_coords)]
        )
        if u == goal:
            break
        for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
            v = int(graph.fwd_to[idx])
            if not closed[v]:
                ng = g + float(graph.fwd_w[idx])
                if ng < g_score[v]:
                    g_score[v] = ng
                    parent[v] = u
                    heapq.heappush(pq, (ng + h_fn(v, goal), ng, v))

    ms = (time.perf_counter() - t0) * 1000.0
    path_ids = _reconstruct_path(parent, start, goal, graph.idx_to_node)
    path_coords = [
        [round(float(graph.lats[graph.node_to_idx[nid]]), 6), round(float(graph.lons[graph.node_to_idx[nid]]), 6)]
        for nid in path_ids
    ]
    return {
        "name": name,
        "cost": round(float(g_score[goal]), 2),
        "runtime_ms": round(ms, 2),
        "settled_count": len(settled_coords),
        "settled": settled_coords,
        "route": path_coords,
    }


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    csr, alt, build_s, table_mb = get_cached_csr_and_alt(weight_mode="distance", k=12)
    G = load_twin_city_graph()

    start_osm = ox.distance.nearest_nodes(G, X=73.0372, Y=33.7086)  # F-8 Markaz, Islamabad
    goal_osm = ox.distance.nearest_nodes(G, X=73.0479, Y=33.5973)   # Saddar, Rawalpindi
    s_idx = csr.node_to_idx[start_osm]
    g_idx = csr.node_to_idx[goal_osm]

    payload = {
        "meta": {
            "origin_label": "F-8 Markaz, Islamabad",
            "destination_label": "Saddar, Rawalpindi",
            "origin_coord": [round(float(csr.lats[s_idx]), 6), round(float(csr.lons[s_idx]), 6)],
            "destination_coord": [round(float(csr.lats[g_idx]), 6), round(float(csr.lons[g_idx]), 6)],
            "alt_build_sec": round(build_s, 2),
            "alt_table_mb": round(table_mb, 2),
            "landmarks": [
                [round(float(csr.lats[lm]), 6), round(float(csr.lons[lm]), 6)]
                for lm in alt.landmarks
            ],
        },
        "algorithms": {
            "dijkstra": trace_dijkstra(csr, s_idx, g_idx),
            "bidirectional": trace_bidirectional(csr, s_idx, g_idx),
            "astar": trace_heuristic(csr, s_idx, g_idx, "Stage 3: A* (Haversine)", csr.h_cost),
            "alt": trace_heuristic(
                csr, s_idx, g_idx, "Stage 4: ALT", lambda u, goal: alt_admissible_bound(alt, u, goal)
            ),
        },
    }

    out_file = DEMO_DIR / "flood_demo.json"
    out_file.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {out_file} and cached artifacts in {PROCESSED_DIR}")
    for alg in payload["algorithms"].values():
        print(
            f"  {alg['name']:24s} | settled={alg['settled_count']:6d} | "
            f"cost={alg['cost']} m | {alg['runtime_ms']} ms"
        )


if __name__ == "__main__":
    main()