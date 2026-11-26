from pathlib import Path
import networkx as nx
import osmnx as ox


RAW_DIR = Path("data/raw")

# Approximate bounding box covering Islamabad & Rawalpindi: (west, south, east, north)
ISB_RWP_BBOX = (72.78, 33.48, 73.25, 33.80)


def load_twin_city_graph(
    cache_name: str = "islamabad_rawalpindi_drive.graphml",
    bbox: tuple[float, float, float, float] = ISB_RWP_BBOX,
) -> nx.MultiDiGraph:
    """Download or load cached OSM driving graph for Islamabad and Rawalpindi."""
    if RAW_DIR.exists() and not RAW_DIR.is_dir():
        RAW_DIR.unlink()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / cache_name

    if cache_path.exists():
        print(f"Loading cached graph from {cache_path}...")
        G = ox.load_graphml(cache_path)
    else:
        ox.settings.use_cache = True
        ox.settings.log_console = False

        print(f"Downloading road network via Overpass for bbox {bbox}...")
        G = ox.graph_from_bbox(bbox=bbox, network_type="drive")

        print("Filtering to largest strongly connected component...")
        G = ox.truncate.largest_component(G, strongly=True)

        print(f"Saving graph cache to {cache_path}...")
        ox.save_graphml(G, cache_path)

    return G


def summarize_graph(G: nx.MultiDiGraph) -> dict:
    lengths = [float(data.get("length", 0.0)) for _, _, _, data in G.edges(keys=True, data=True)]
    lats = [float(data["y"]) for _, data in G.nodes(data=True)]
    lons = [float(data["x"]) for _, data in G.nodes(data=True)]
    return {
        "nodes": G.number_of_nodes(),
        "directed_edges": G.number_of_edges(),
        "total_road_km": round(sum(lengths) / 1000.0, 2),
        "lat_range": (round(min(lats), 4), round(max(lats), 4)),
        "lon_range": (round(min(lons), 4), round(max(lons), 4)),
    }


if __name__ == "__main__":
    graph = load_twin_city_graph()
    stats = summarize_graph(graph)
    print("\nLoaded Islamabad-Rawalpindi road graph:")
    for k, v in stats.items():
        print(f"  {k}: {v}")