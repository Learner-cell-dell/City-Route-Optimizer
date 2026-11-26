# City Route Planner — Islamabad & Rawalpindi

An interactive shortest-path route planner and algorithm visualizer for the Islamabad–Rawalpindi road network built with **OSMnx**, **NetworkX**, **NumPy**, **Flask**, and **Leaflet**.

## Features

- **Four Shortest-Path Stages (`src/algorithms.py`)**:
  - **Stage 1: Dijkstra** — Uniform-cost shortest-path search on a compact CSR road graph (`RoadGraphCSR`).
  - **Stage 2: Bidirectional Dijkstra** — Searches forward from start and backward from destination until frontiers meet.
  - **Stage 3: A\* (Haversine)** — Guides search toward the goal using straight-line Haversine distance.
  - **Stage 4: ALT** — Uses precomputed landmark distances (`ALTIndex`) and triangle-inequality lower bounds to prune search space.
- **Interactive Map UI (`demo/index.html`)**:
  - Start and destination location dropdowns backed by `demo/places.json` (`/api/places`).
  - Landmark markers, animated search exploration, shortest-path polyline, distance (`km`), and estimated travel time (`min`).

## Project Structure

- `src/map_loader.py` — Downloads or loads the cached Islamabad–Rawalpindi OSM driving graph.
- `src/algorithms.py` — `RoadGraphCSR`, `ALTIndex`, and the four routing algorithms.
- `src/export_places.py` — Extracts named places and snaps them to nearest graph nodes in `demo/places.json`.
- `src/server.py` — Flask backend serving `demo/index.html`, `/api/places`, and `/api/route`.
- `demo/index.html` — Frontend map interface and algorithm comparison panel.

## Quickstart

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt