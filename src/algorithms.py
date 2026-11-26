from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
import time
import tracemalloc
import numpy as np


@dataclass
class RouteResult:
    algorithm: str
    cost: float
    path_nodes: list[int]
    settled_nodes: int
    pq_pushes: int
    max_pq_size: int
    runtime_ms: float
    peak_mem_kb: float
    explored_nodes: list[int] = field(default_factory=list)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_m = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _parse_speed_mps(raw_speed) -> float:
    default_kmh = 50.0
    if isinstance(raw_speed, list) and raw_speed:
        raw_speed = raw_speed[0]
    if isinstance(raw_speed, (int, float)) and math.isfinite(float(raw_speed)):
        speed_kmh = float(raw_speed)
    elif isinstance(raw_speed, str):
        digits = "".join(ch for ch in raw_speed if ch.isdigit() or ch == ".")
        speed_kmh = float(digits) if digits else default_kmh
    else:
        speed_kmh = default_kmh
    return max(speed_kmh / 3.6, 1.0)


class RoadGraphCSR:
    """Compact CSR directed road graph supporting forward and reverse traversal."""

    def __init__(self, G, weight_mode: str = "distance"):
        if weight_mode not in {"distance", "time"}:
            raise ValueError("weight_mode must be 'distance' or 'time'")
        self.weight_mode = weight_mode

        osm_nodes = list(G.nodes())
        self.node_to_idx = {node_id: idx for idx, node_id in enumerate(osm_nodes)}
        self.idx_to_node = np.array(osm_nodes, dtype=np.int64)
        self.n = len(osm_nodes)

        self.lats = np.array([float(G.nodes[nid]["y"]) for nid in osm_nodes], dtype=np.float64)
        self.lons = np.array([float(G.nodes[nid]["x"]) for nid in osm_nodes], dtype=np.float64)

        fwd_lists: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        rev_lists: list[list[tuple[int, float]]] = [[] for _ in range(self.n)]
        max_speed_mps = 1.0

        for u, v, _, data in G.edges(keys=True, data=True):
            ui = self.node_to_idx[u]
            vi = self.node_to_idx[v]
            length = max(float(data.get("length", 1.0)), 0.0)
            speed_mps = _parse_speed_mps(data.get("maxspeed"))
            max_speed_mps = max(max_speed_mps, speed_mps)

            weight = (length / speed_mps) if weight_mode == "time" else length
            fwd_lists[ui].append((vi, weight))
            rev_lists[vi].append((ui, weight))

        self.v_max_mps = max_speed_mps
        self.fwd_head, self.fwd_to, self.fwd_w = self._pack_csr(fwd_lists, self.n)
        self.rev_head, self.rev_to, self.rev_w = self._pack_csr(rev_lists, self.n)

    @staticmethod
    def _pack_csr(adj_lists: list[list[tuple[int, float]]], n: int):
        head = np.zeros(n + 1, dtype=np.int32)
        for i in range(n):
            head[i + 1] = head[i] + len(adj_lists[i])

        total_edges = int(head[n])
        to_arr = np.zeros(total_edges, dtype=np.int32)
        w_arr = np.zeros(total_edges, dtype=np.float64)
        cursor = head[:-1].copy()

        for u in range(n):
            for v, w in adj_lists[u]:
                pos = cursor[u]
                to_arr[pos] = v
                w_arr[pos] = w
                cursor[u] += 1

        return head, to_arr, w_arr

    def h_cost(self, u: int, goal: int) -> float:
        dist_m = haversine_m(self.lats[u], self.lons[u], self.lats[goal], self.lons[goal])
        if self.weight_mode == "time":
            return dist_m / self.v_max_mps
        return dist_m

    def save_cache(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            weight_mode=np.array([self.weight_mode]),
            v_max_mps=np.array([self.v_max_mps], dtype=np.float64),
            idx_to_node=self.idx_to_node,
            lats=self.lats,
            lons=self.lons,
            fwd_head=self.fwd_head,
            fwd_to=self.fwd_to,
            fwd_w=self.fwd_w,
            rev_head=self.rev_head,
            rev_to=self.rev_to,
            rev_w=self.rev_w,
        )

    @classmethod
    def load_cache(cls, path) -> "RoadGraphCSR":
        data = np.load(path, allow_pickle=False)
        obj = cls.__new__(cls)
        obj.weight_mode = str(data["weight_mode"][0])
        obj.v_max_mps = float(data["v_max_mps"][0])
        obj.idx_to_node = data["idx_to_node"]
        obj.n = int(len(obj.idx_to_node))
        obj.node_to_idx = {int(nid): idx for idx, nid in enumerate(obj.idx_to_node)}
        obj.lats = data["lats"]
        obj.lons = data["lons"]
        obj.fwd_head = data["fwd_head"]
        obj.fwd_to = data["fwd_to"]
        obj.fwd_w = data["fwd_w"]
        obj.rev_head = data["rev_head"]
        obj.rev_to = data["rev_to"]
        obj.rev_w = data["rev_w"]
        return obj


def _reconstruct_path(parent: np.ndarray, start: int, goal: int, idx_to_node: np.ndarray) -> list[int]:
    if goal < 0 or (start != goal and int(parent[goal]) < 0):
        return []
    path = []
    cur = goal
    while cur >= 0:
        path.append(int(idx_to_node[cur]))
        if cur == start:
            break
        cur = int(parent[cur])
    path.reverse()
    return path


def run_dijkstra(graph: RoadGraphCSR, start: int, goal: int) -> RouteResult:
    tracemalloc.start()
    t0 = time.perf_counter()

    inf = float("inf")
    dist = np.full(graph.n, inf, dtype=np.float64)
    parent = np.full(graph.n, -1, dtype=np.int32)
    closed = np.zeros(graph.n, dtype=bool)
    explored: list[int] = []

    dist[start] = 0.0
    pq = [(0.0, start)]
    settled = 0
    pushes = 1
    max_pq = 1

    while pq:
        d, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True
        settled += 1
        explored.append(int(graph.idx_to_node[u]))
        if u == goal:
            break

        for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
            v = int(graph.fwd_to[idx])
            if closed[v]:
                continue
            nd = d + float(graph.fwd_w[idx])
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
                pushes += 1
                if len(pq) > max_pq:
                    max_pq = len(pq)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cost = float(dist[goal]) if closed[goal] else inf
    path = _reconstruct_path(parent, start, goal, graph.idx_to_node) if math.isfinite(cost) else []
    return RouteResult("Stage 1: Dijkstra", cost, path, settled, pushes, max_pq, dt_ms, peak_bytes / 1024.0, explored)


def run_bidirectional_dijkstra(graph: RoadGraphCSR, start: int, goal: int) -> RouteResult:
    tracemalloc.start()
    t0 = time.perf_counter()

    if start == goal:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        start_nid = int(graph.idx_to_node[start])
        return RouteResult(
            "Stage 2: Bidir Dijkstra", 0.0, [start_nid], 1, 0, 0, dt_ms, peak_bytes / 1024.0, [start_nid]
        )

    inf = float("inf")
    f_dist = np.full(graph.n, inf, dtype=np.float64)
    b_dist = np.full(graph.n, inf, dtype=np.float64)
    f_parent = np.full(graph.n, -1, dtype=np.int32)
    b_parent = np.full(graph.n, -1, dtype=np.int32)
    f_closed = np.zeros(graph.n, dtype=bool)
    b_closed = np.zeros(graph.n, dtype=bool)
    explored: list[int] = []

    f_dist[start] = 0.0
    b_dist[goal] = 0.0
    f_pq = [(0.0, start)]
    b_pq = [(0.0, goal)]

    best_cost = inf
    meet_node = -1
    settled = 0
    pushes = 2
    max_pq = 2

    while f_pq and b_pq:
        if f_pq[0][0] + b_pq[0][0] >= best_cost:
            break

        if len(f_pq) <= len(b_pq):
            d, u = heapq.heappop(f_pq)
            if f_closed[u]:
                continue
            f_closed[u] = True
            settled += 1
            explored.append(int(graph.idx_to_node[u]))

            for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
                v = int(graph.fwd_to[idx])
                nd = d + float(graph.fwd_w[idx])
                if nd < f_dist[v]:
                    f_dist[v] = nd
                    f_parent[v] = u
                    heapq.heappush(f_pq, (nd, v))
                    pushes += 1
                if b_dist[v] < inf and nd + b_dist[v] < best_cost:
                    best_cost = nd + b_dist[v]
                    meet_node = v
        else:
            d, u = heapq.heappop(b_pq)
            if b_closed[u]:
                continue
            b_closed[u] = True
            settled += 1
            explored.append(int(graph.idx_to_node[u]))

            for idx in range(graph.rev_head[u], graph.rev_head[u + 1]):
                v = int(graph.rev_to[idx])
                nd = d + float(graph.rev_w[idx])
                if nd < b_dist[v]:
                    b_dist[v] = nd
                    b_parent[v] = u
                    heapq.heappush(b_pq, (nd, v))
                    pushes += 1
                if f_dist[v] < inf and f_dist[v] + nd < best_cost:
                    best_cost = f_dist[v] + nd
                    meet_node = v

        cur_pq = len(f_pq) + len(b_pq)
        if cur_pq > max_pq:
            max_pq = cur_pq

    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    path = []
    if meet_node != -1 and math.isfinite(best_cost):
        f_part = _reconstruct_path(f_parent, start, meet_node, graph.idx_to_node)
        b_part = []
        cur = int(b_parent[meet_node])
        while cur >= 0:
            b_part.append(int(graph.idx_to_node[cur]))
            if cur == goal:
                break
            cur = int(b_parent[cur])
        path = f_part + b_part

    return RouteResult("Stage 2: Bidir Dijkstra", best_cost, path, settled, pushes, max_pq, dt_ms, peak_bytes / 1024.0, explored)


def run_astar(graph: RoadGraphCSR, start: int, goal: int) -> RouteResult:
    tracemalloc.start()
    t0 = time.perf_counter()

    inf = float("inf")
    g_score = np.full(graph.n, inf, dtype=np.float64)
    parent = np.full(graph.n, -1, dtype=np.int32)
    closed = np.zeros(graph.n, dtype=bool)
    explored: list[int] = []

    g_score[start] = 0.0
    pq = [(graph.h_cost(start, goal), 0.0, start)]
    settled = 0
    pushes = 1
    max_pq = 1

    while pq:
        _, g, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True
        settled += 1
        explored.append(int(graph.idx_to_node[u]))
        if u == goal:
            break

        for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
            v = int(graph.fwd_to[idx])
            if closed[v]:
                continue
            ng = g + float(graph.fwd_w[idx])
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                f = ng + graph.h_cost(v, goal)
                heapq.heappush(pq, (f, ng, v))
                pushes += 1
                if len(pq) > max_pq:
                    max_pq = len(pq)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cost = float(g_score[goal]) if closed[goal] else inf
    path = _reconstruct_path(parent, start, goal, graph.idx_to_node) if math.isfinite(cost) else []
    return RouteResult("Stage 3: A* (Haversine)", cost, path, settled, pushes, max_pq, dt_ms, peak_bytes / 1024.0, explored)


class ALTIndex:
    """Precomputes distances from and to k landmark nodes for ALT lower bounds."""

    def __init__(self, graph: RoadGraphCSR, k: int = 12):
        self.graph = graph
        self.landmarks = self._select_farthest_landmarks(k)
        self.dist_from_l = np.vstack([self._dijkstra_all(lm, reverse=False) for lm in self.landmarks])
        self.dist_to_l = np.vstack([self._dijkstra_all(lm, reverse=True) for lm in self.landmarks])

    def _dijkstra_all(self, source: int, reverse: bool) -> np.ndarray:
        inf = float("inf")
        dist = np.full(self.graph.n, inf, dtype=np.float64)
        dist[source] = 0.0
        pq = [(0.0, source)]
        head = self.graph.rev_head if reverse else self.graph.fwd_head
        to = self.graph.rev_to if reverse else self.graph.fwd_to
        w_arr = self.graph.rev_w if reverse else self.graph.fwd_w

        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for idx in range(head[u], head[u + 1]):
                v = int(to[idx])
                nd = d + float(w_arr[idx])
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    def _select_farthest_landmarks(self, k: int) -> list[int]:
        k = min(k, self.graph.n)
        chosen = [0]
        min_d = self._dijkstra_all(0, reverse=False)
        for _ in range(1, k):
            valid = np.where(np.isfinite(min_d), min_d, -1.0)
            nxt = int(np.argmax(valid))
            if nxt in chosen:
                break
            chosen.append(nxt)
            d_new = self._dijkstra_all(nxt, reverse=False)
            min_d = np.minimum(min_d, d_new)
        return chosen

    def lower_bound(self, u: int, goal: int) -> float:
        b1 = float(np.max(self.dist_from_l[:, goal] - self.dist_from_l[:, u]))
        b2 = float(np.max(self.dist_to_l[:, u] - self.dist_to_l[:, goal]))
        alt_h = max(0.0, b1, b2)
        if not math.isfinite(alt_h):
            alt_h = 0.0
        return max(alt_h, self.graph.h_cost(u, goal))

    def save_cache(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            landmarks=np.array(self.landmarks, dtype=np.int32),
            dist_from_l=self.dist_from_l,
            dist_to_l=self.dist_to_l,
        )

    @classmethod
    def load_cache(cls, graph: RoadGraphCSR, path) -> "ALTIndex":
        data = np.load(path, allow_pickle=False)
        obj = cls.__new__(cls)
        obj.graph = graph
        obj.landmarks = [int(x) for x in data["landmarks"]]
        obj.dist_from_l = data["dist_from_l"]
        obj.dist_to_l = data["dist_to_l"]
        return obj


def run_alt(graph: RoadGraphCSR, alt_index: ALTIndex, start: int, goal: int) -> RouteResult:
    tracemalloc.start()
    t0 = time.perf_counter()

    inf = float("inf")
    g_score = np.full(graph.n, inf, dtype=np.float64)
    parent = np.full(graph.n, -1, dtype=np.int32)
    closed = np.zeros(graph.n, dtype=bool)
    explored: list[int] = []

    g_score[start] = 0.0
    pq = [(alt_index.lower_bound(start, goal), 0.0, start)]
    settled = 0
    pushes = 1
    max_pq = 1

    while pq:
        _, g, u = heapq.heappop(pq)
        if closed[u]:
            continue
        closed[u] = True
        settled += 1
        explored.append(int(graph.idx_to_node[u]))
        if u == goal:
            break

        for idx in range(graph.fwd_head[u], graph.fwd_head[u + 1]):
            v = int(graph.fwd_to[idx])
            if closed[v]:
                continue
            ng = g + float(graph.fwd_w[idx])
            if ng < g_score[v]:
                g_score[v] = ng
                parent[v] = u
                f = ng + alt_index.lower_bound(v, goal)
                heapq.heappush(pq, (f, ng, v))
                pushes += 1
                if len(pq) > max_pq:
                    max_pq = len(pq)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cost = float(g_score[goal]) if closed[goal] else inf
    path = _reconstruct_path(parent, start, goal, graph.idx_to_node) if math.isfinite(cost) else []
    return RouteResult("Stage 4: ALT", cost, path, settled, pushes, max_pq, dt_ms, peak_bytes / 1024.0, explored)