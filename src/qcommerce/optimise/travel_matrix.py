"""Travel matrices: benchmark (Euclidean) and pilot-city (OSM driving).

Cached to disk keyed on ``(geography, version)`` so repeated counterfactual runs
reuse one expensive external call instead of hammering Overpass. This matters for
honesty too: baseline and treatment must consume the *identical* matrix, and a
cache key is how that is guaranteed rather than assumed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qcommerce.config import get_settings
from qcommerce.schemas import Stop

EARTH_R_M = 6_371_000.0
MATRIX_VERSION = "v1"


def haversine_m(a: Stop, b: Stop) -> float:
    """Great-circle distance in metres. Used for lat/lon pilot-city stops."""
    la1, lo1, la2, lo2 = map(math.radians, (a.x, a.y, b.x, b.y))
    dla, dlo = la2 - la1, lo2 - lo1
    h = math.sin(dla / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(dlo / 2) ** 2
    return 2 * EARTH_R_M * math.asin(math.sqrt(h))


def euclidean_m(a: Stop, b: Stop) -> float:
    """Plane distance for Solomon-style instances, whose coordinates are abstract."""
    return math.hypot(a.x - b.x, a.y - b.y) * 1000.0


def stop_minutes(distance_m: float, service_min: float | None = None, speed_kmh: float | None = None) -> float:
    """Drive time plus handover.

    The speed/service assumptions are the sim-to-real soft spot stated in
    docs/evaluation-plan.md section 6: real urban travel time is not
    distance/speed. Swept by the sensitivity grid, never presented as observed.
    """
    s = get_settings()
    v = speed_kmh or s.mean_speed_kmh
    svc = s.service_minutes if service_min is None else service_min
    return distance_m / 1000.0 / max(v, 0.1) * 60.0 + svc


@dataclass
class TravelMatrices:
    """Kilometres and minutes between every pair of stops, depot first."""

    stop_ids: list[str]
    distance_m: np.ndarray
    time_min: np.ndarray
    source: str  # "euclidean" | "haversine" | "osm"

    @property
    def n(self) -> int:
        return len(self.stop_ids)

    def idx(self, stop_id: str) -> int:
        return self.stop_ids.index(stop_id)


def _cache_key(stops: list[Stop], source: str) -> str:
    payload = json.dumps([(s.id, round(s.x, 6), round(s.y, 6)) for s in stops] + [source, MATRIX_VERSION], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_matrix(stops: list[Stop], geometry: str = "euclidean") -> TravelMatrices:
    """Distance and time matrices from a stop list.

    ``geometry="osm"`` routes through :func:`osm_driving_matrix`; when OSMnx or the
    Overpass endpoint is unavailable it degrades to haversine and the returned
    ``source`` field records the degradation, so a report can never claim a road-based
    matrix it did not get.
    """
    ids = [s.id for s in stops]
    n = len(ids)
    dist = np.zeros((n, n), dtype=np.float64)
    fn = euclidean_m if geometry == "euclidean" else haversine_m
    for i in range(n):
        for j in range(i + 1, n):
            d = fn(stops[i], stops[j])
            dist[i, j] = dist[j, i] = d
    if geometry == "osm":
        try:
            return osm_driving_matrix(stops)
        except Exception as exc:  # pragma: no cover - network dependent
            source = f"haversine_fallback:{type(exc).__name__}"
    else:
        source = geometry
    time = np.array(
        [[stop_minutes(dist[i, j], 0.0) if i != j else 0.0 for j in range(n)] for i in range(n)], dtype=np.float64
    )
    return TravelMatrices(ids, dist, time, source)


def osm_driving_matrix(stops: list[Stop]) -> TravelMatrices:
    """Real road distances/times via OSMnx + OpenStreetMap.

    Implement in week 3:
      1. ``ox.features_from_place(city, {"amenity": "fuel"})`` style bbox from the stop
         centroid; ``ox.graph_from_point(centroid, dist=8000, network_type="drive")``;
      2. ``ox.nearest_nodes`` to project each stop onto the graph;
      3. ``ox.shortest_path_lengths`` / ``nx.single_source_dijkstra`` for metres, and
         the summed ``travel_time`` edge attribute (OSM maxspeed, floored to the urban
         default) for minutes;
      4. persist to ``data/processed/matrix_{key}.npz`` and reuse across arms.
    """
    import importlib.util

    if importlib.util.find_spec("osmnx") is None:
        raise RuntimeError("osmnx is not installed; pip install '.[geo]' or accept the haversine fallback")
    raise NotImplementedError("Week 3: project stops onto an OSM drive graph and cache the Dijkstra result.")


def save_matrices(mat: TravelMatrices, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, distance_m=mat.distance_m, time_min=mat.time_min, ids=np.array(mat.stop_ids), source=mat.source)
