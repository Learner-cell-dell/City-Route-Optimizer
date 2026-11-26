from pathlib import Path
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import osmnx as ox
import pandas as pd

from src.algorithms import (
    ALTIndex,
    RoadGraphCSR,
    haversine_m,
    run_alt,
    run_astar,
    run_bidirectional_dijkstra,
    run_dijkstra,
)
from src.map_loader import load_twin_city_graph


RESULTS_DIR = Path("results")

# Anchor points across Islamabad & Rawalpindi (lat, lon)
ANCHOR_POINTS = [
    ("F-8 Markaz", 33.7086, 73.0372),
    ("F-10 Markaz", 33.6941, 73.0124),
    ("Blue Area / Jinnah Ave", 33.7138, 73.0580),
    ("G-9 Markaz", 33.6865, 73.0355),
    ("Zero Point Interchange", 33.6938, 73.0652),
    ("Faizabad Interchange", 33.6625, 73.0847),
    ("Saddar Rawalpindi", 33.5973, 73.0479),
    ("Rawalpindi Cantt / Mall Rd", 33.5865, 73.0620),
    ("Gulrez / Chaklala Scheme III", 33.5765, 73.0955),
    ("Sohan / Islamabad Expy", 33.6420, 73.1160),
    ("I-10 / Sabzi Mandi", 33.6550, 73.0380),
    ("D-12 / Margalla Foothills", 33.7220, 72.9760),
]


def _classify_bucket(straight_m: float) -> str | None:
    km = straight_m / 1000.0
    if 1.0 <= km < 4.0:
        return "short"
    if 4.0 <= km < 12.0:
        return "medium"
    if km >= 12.0:
        return "cross_city"
    return None


def sample_queries(G, csr: RoadGraphCSR, per_bucket: int = 12, seed: int = 42) -> list[tuple[str, int, int]]:
    """Sample origin-destination node indices across short, medium, and cross-city buckets."""
    rng = random.Random(seed)
    anchor_indices = []
    for _, lat, lon in ANCHOR_POINTS:
        osm_node = ox.distance.nearest_nodes(G, X=lon, Y=lat)
        if osm_node in csr.node_to_idx:
            anchor_indices.append(csr.node_to_idx[osm_node])

    # Also include random graph nodes for variety
    all_indices = list(range(csr.n))
    pool = anchor_indices + rng.sample(all_indices, min(250, csr.n))

    buckets: dict[str, list[tuple[str, int, int]]] = {
        "short": [],
        "medium": [],
        "cross_city": [],
    }
    seen_pairs: set[tuple[int, int]] = set()

    attempts = 0
    max_attempts = 20000
    while any(len(v) < per_bucket for v in buckets.values()) and attempts < max_attempts:
        attempts += 1
        s, g = rng.sample(pool, 2)
        if (s, g) in seen_pairs:
            continue
        dist_m = haversine_m(csr.lats[s], csr.lons[s], csr.lats[g], csr.lons[g])
        bucket = _classify_bucket(dist_m)
        if bucket is None or len(buckets[bucket]) >= per_bucket:
            continue

        # Verify reachability with Dijkstra
        check = run_dijkstra(csr, s, g)
        if check.cost < float("inf"):
            seen_pairs.add((s, g))
            buckets[bucket].append((bucket, s, g))

    queries = []
    for b_name in ("short", "medium", "cross_city"):
        queries.extend(buckets[b_name])
    return queries


def run_benchmark(
    weight_mode: str = "distance",
    k_landmarks: int = 12,
    per_bucket: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    G = load_twin_city_graph()
    csr = RoadGraphCSR(G, weight_mode=weight_mode)

    t_pre = time.perf_counter()
    alt_index = ALTIndex(csr, k=k_landmarks)
    alt_build_s = time.perf_counter() - t_pre
    alt_table_mb = (alt_index.dist_from_l.nbytes + alt_index.dist_to_l.nbytes) / (1024 * 1024)

    queries = sample_queries(G, csr, per_bucket=per_bucket)
    print(f"Running {len(queries)} queries across 4 stages (ALT build: {alt_build_s:.2f}s, ALT table: {alt_table_mb:.2f} MB)...")

    rows = []
    for q_idx, (bucket, s, g) in enumerate(queries):
        res_list = [
            run_dijkstra(csr, s, g),
            run_bidirectional_dijkstra(csr, s, g),
            run_astar(csr, s, g),
            run_alt(csr, alt_index, s, g),
        ]
        base_cost = res_list[0].cost
        straight_km = haversine_m(csr.lats[s], csr.lons[s], csr.lats[g], csr.lons[g]) / 1000.0

        for r in res_list:
            cost_diff = abs(r.cost - base_cost)
            rows.append(
                {
                    "query_id": q_idx,
                    "bucket": bucket,
                    "straight_km": round(straight_km, 3),
                    "algorithm": r.algorithm,
                    "cost": round(r.cost, 3),
                    "cost_diff_from_dijkstra": round(cost_diff, 6),
                    "settled_nodes": r.settled_nodes,
                    "pq_pushes": r.pq_pushes,
                    "max_pq_size": r.max_pq_size,
                    "runtime_ms": round(r.runtime_ms, 4),
                    "peak_mem_kb": round(r.peak_mem_kb, 2),
                }
            )

    df_runs = pd.DataFrame(rows)
    runs_path = RESULTS_DIR / "benchmark_runs.csv"
    df_runs.to_csv(runs_path, index=False)

    df_summary = (
        df_runs.groupby(["bucket", "algorithm"], as_index=False)
        .agg(
            queries=("query_id", "count"),
            median_settled=("settled_nodes", "median"),
            p95_settled=("settled_nodes", lambda x: np.percentile(x, 95)),
            median_max_pq=("max_pq_size", "median"),
            median_ms=("runtime_ms", "median"),
            p95_ms=("runtime_ms", lambda x: np.percentile(x, 95)),
            max_cost_diff=("cost_diff_from_dijkstra", "max"),
        )
    )
    summary_path = RESULTS_DIR / "benchmark_summary.csv"
    df_summary.to_csv(summary_path, index=False)

    meta = {
        "nodes": csr.n,
        "alt_k": k_landmarks,
        "alt_build_sec": round(alt_build_s, 3),
        "alt_table_mb": round(alt_table_mb, 2),
    }
    return df_runs, df_summary, meta


def plot_results(df_summary: pd.DataFrame) -> None:
    buckets = ["short", "medium", "cross_city"]
    algos = [
        "Stage 1: Dijkstra",
        "Stage 2: Bidir Dijkstra",
        "Stage 3: A* (Haversine)",
        "Stage 4: ALT",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(buckets))
    width = 0.19

    for i, algo in enumerate(algos):
        sub = df_summary[df_summary["algorithm"] == algo].set_index("bucket").reindex(buckets)
        axes[0].bar(x + (i - 1.5) * width, sub["median_settled"], width=width, label=algo)
        axes[1].bar(x + (i - 1.5) * width, sub["median_ms"], width=width, label=algo)

    axes[0].set_title("Median Settled Nodes by Route Bucket")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Short", "Medium", "Cross-City"])
    axes[0].set_ylabel("Settled Nodes")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].set_title("Median Query Runtime (ms) by Route Bucket")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Short", "Medium", "Cross-City"])
    axes[1].set_ylabel("Runtime (ms)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    out_path = RESULTS_DIR / "four_stage_comparison.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    runs_df, summary_df, meta = run_benchmark(weight_mode="distance", k_landmarks=12, per_bucket=10)
    plot_results(summary_df)
    print("\nMetadata:", meta)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))