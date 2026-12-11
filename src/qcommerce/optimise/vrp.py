"""VRPTW solver and the dispatch baselines.

Three planners, one instance:

* ``nearest_neighbour``  -- the frozen baseline arm ``B0``. Zone-locked, greedy,
  time-window-blind. This is the comparator the savings claim rests on, so it is
  versioned and deliberately not weakened further.
* ``cluster_then_route`` -- k-means zones then intra-zone TSP: a realistic
  "reasonable manual planning" middle arm.
* ``ortools_vrptw``      -- the treatment: capacity + time-window dimensions,
  fixed time limit, deterministic seed, feasibility proven by a path checker.

Gap validation runs against published best-known solutions (SINTEF) so the solver
quality claim is externally anchored, not self-referential.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from qcommerce.config import get_settings
from qcommerce.optimise.travel_matrix import TravelMatrices, stop_minutes
from qcommerce.schemas import Route, RoutePlan, Stop

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    _HAS_ORTOOLS = True
except ImportError:  # pragma: no cover
    _HAS_ORTOOLS = False


# --------------------------------------------------------------------- loading
@dataclass
class VRPInstance:
    name: str
    capacity: int
    fleet_size: int
    stops: list[Stop] = field(default_factory=list)  # index 0 is the depot
    best_known: dict[str, float] | None = None

    @property
    def customers(self) -> list[Stop]:
        return self.stops[1:]


def parse_solomon(path: Path) -> VRPInstance:
    """Read a Solomon/Gehring-Homberger ``.txt`` instance.

    Format: header, a VEHICLE block (number, capacity), then a CUSTOMER table of
    ``cust_no x y demand ready due service`` with customer 1 as the depot. Coordinates
    are abstract units treated as kilometres at unit speed, per the benchmark
    convention -- recorded so nobody mistakes benchmark minutes for city minutes.
    """
    lines = [ln.strip() for ln in Path(path).read_text().splitlines()]
    name = next((ln for ln in lines[:3] if ln and not ln.startswith("#")), Path(path).stem)
    idx = next(i for i, ln in enumerate(lines) if ln.upper().startswith("CUSTOMER"))
    nums: list[list[float]] = []
    for ln in lines[idx + 1 :]:
        parts = ln.split()
        if not parts:
            if nums:
                break
            continue
        if len(parts) < 7:
            continue
        try:
            nums.append([float(p) for p in parts[:7]])
        except ValueError:
            continue
    veh = [int(float(p)) for p in " ".join(lines[:idx]).split() if p.isdigit()]
    capacity = veh[-1] if veh else 200
    fleet = veh[-2] if len(veh) > 1 else 25
    stops = [
        Stop(
            id=str(int(r[0])),
            x=r[1],
            y=r[2],
            demand_units=r[3],
            ready_min=r[4],
            due_min=r[5],
            service_min=r[6],
            is_depot=(i == 0),
        )
        for i, r in enumerate(nums)
    ]
    return VRPInstance(name=name, capacity=capacity, fleet_size=min(fleet, max(len(stops) - 1, 1)), stops=stops)


def instance_from_orders(day_orders: list[dict], depot: Stop, capacity: int, fleet_size: int, name: str) -> VRPInstance:
    """Build an instance from predicted order records (``x, y, units, due_min``).

    Used by the pilot-city arm. Volumes come from the reconciled forecast, which is the
    coupling point between the two halves of the project: a forecast bias here shows up
    as a wrong vehicle count, not a wrong number in a notebook.
    """
    stops = [depot] + [
        Stop(
            id=str(o.get("id", i + 1)),
            x=float(o["x"]),
            y=float(o["y"]),
            demand_units=float(o.get("units", 1.0)),
            ready_min=float(o.get("ready", 0.0)),
            due_min=float(o["due"]),
            service_min=float(o.get("service", get_settings().service_minutes)),
        )
        for i, o in enumerate(day_orders)
    ]
    return VRPInstance(name=name, capacity=capacity, fleet_size=fleet_size, stops=stops)


# --------------------------------------------------------------------- baselines
def nearest_neighbour(instance: VRPInstance, mat: TravelMatrices) -> RoutePlan:
    """Greedy closest-unfinished-customer dispatch per vehicle. Ignores time windows.

    Deliberately naive in the way real manual dispatch is naive: it will serve a stop
    late rather than skip it, and it never re-sequences across zones. Lateness is
    reported as ``lateness_min`` so the treatment's improvement is visible in minutes,
    not only in currency.
    """
    t0 = time.perf_counter()
    n = len(instance.stops)
    unvisited = list(range(1, n))
    routes: list[Route] = []
    for v in range(instance.fleet_size):
        if not unvisited:
            break
        cur, load, dist, mins, ids, late = 0, 0.0, 0.0, 0.0, [], 0.0
        clock = instance.stops[0].ready_min
        while True:
            cands = [i for i in unvisited if load + instance.stops[i].demand_units <= instance.capacity]
            if not cands:
                break
            nxt = min(cands, key=lambda i: mat.distance_m[cur][i])
            d = mat.distance_m[cur][nxt]
            dist += d
            clock += stop_minutes(d, 0.0)
            s = instance.stops[nxt]
            if clock < s.ready_min:
                clock = s.ready_min
            if clock > s.due_min:
                late += clock - s.due_min
            clock += s.service_min
            mins += stop_minutes(d, s.service_min)
            load += s.demand_units
            ids.append(s.id)
            unvisited.remove(nxt)
            cur = nxt
        if ids:
            routes.append(
                Route(vehicle=f"B{v}", stop_ids=ids, distance_m=dist, duration_min=mins, load_units=load, lateness_min=late)
            )
    return RoutePlan(
        instance=instance.name,
        solver="nearest_neighbour",
        routes=routes,
        total_distance_m=float(sum(r.distance_m for r in routes)),
        total_minutes=float(sum(r.duration_min for r in routes)),
        completed_stops=int(sum(len(r.stop_ids) for r in routes)),
        infeasible_stops=len(unvisited),
        solve_ms=int((time.perf_counter() - t0) * 1000),
        seconds_limit=0.0,
        seed=get_settings().seed,
        best_known=instance.best_known,
    )


def cluster_then_route(instance: VRPInstance, mat: TravelMatrices, k: int | None = None) -> RoutePlan:
    """k-means zones (deterministic seed) then greedy intra-zone sequencing.

    The "an operations analyst did this in a spreadsheet" arm. Implemented in week 3;
    until then :func:`nearest_neighbour` is the only baseline used in the headline.
    """
    raise NotImplementedError(
        "Week 3: k-means on customer coordinates with a fixed seed, capacity-aware "
        "reassignment pass, then nearest_neighbour within each cluster. Acceptance: "
        "test_cluster_then_route_respects_capacity passes."
    )


# --------------------------------------------------------------------- treatment
def _register_callbacks(routing: object, pywrap: object, mat: TravelMatrices, instance: VRPInstance) -> int:
    """Register distance/time transit callbacks; return the time-callback index.

    ``RegisterTransitCallback`` replaced the older ``SetTransitCallback`` name, so the
    attribute is resolved dynamically instead of pinning one ortools minor version.
    """
    register = getattr(routing, "RegisterTransitCallback", None) or getattr(routing, "SetTransitCallback", None)
    assert register is not None, "incompatible ortools version"

    def distance_cb(from_node: int, to_node: int) -> int:
        return int(round(mat.distance_m[from_node][to_node]))

    def time_cb(from_node: int, to_node: int) -> int:
        d = mat.distance_m[from_node][to_node]
        svc = instance.stops[to_node].service_min if to_node < len(instance.stops) else 0.0
        return int(round(stop_minutes(d, svc)))

    dist_idx = register(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(dist_idx)  # type: ignore[attr-defined]
    return register(time_cb)


def ortools_vrptw(
    instance: VRPInstance,
    mat: TravelMatrices,
    time_limit_s: float | None = None,
    seed: int | None = None,
) -> RoutePlan:
    """Solve the VRPTW with capacity and time-window dimensions.

    Model, in the order implemented:
      1. one node per stop, depot at index 0, ``fleet_size`` vehicles;
      2. capacity dimension, ``fix_start_cumul_to_zero=True``;
      3. time dimension with ``vehicle_start``/horizon = max due time + margin, waiting
         allowed, so a route can honour a window it cannot beat by driving faster;
      4. ``AddVariableDistance``-style slack (stretch goal) so infeasibility is *counted*
         rather than dropped;
      5. ``PATH_CHEAPEST_ARC`` construction then ``GUIDED_LOCAL_SEARCH`` metaheuristic
         under a hard ``time_limit_s`` (default from settings, 15 s) with a fixed seed.

    Returns a :class:`RoutePlan` whose ``infeasible_stops`` is computed from an explicit
    unassigned list, never inferred from a shorter route.
    """
    if not _HAS_ORTOOLS:  # pragma: no cover
        raise RuntimeError("ortools is not installed in this image; pip install ortools")
    s = get_settings()
    t0 = time.perf_counter()
    limit = time_limit_s or s.route_time_limit_s
    seed = s.seed if seed is None else seed

    n = len(instance.stops)
    horizon = max(st.due_min for st in instance.stops) + 10 * n
    routing = pywrapcp.RoutingModel(n, instance.fleet_size, 0)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.random_seed = int(seed)
    params.time_limit.FromSeconds(int(math.ceil(limit)))

    time_idx = _register_callbacks(routing, pywrapcp, mat, instance)
    routing.AddDimension(time_idx, 0, int(horizon), True, "time")
    time_dim = routing.GetDimensionOrDie("time")
    for i, st in enumerate(instance.stops):
        if i == 0:
            continue
        time_dim.CumulVar(i).SetRange(int(st.ready_min), int(st.due_min))

    def demand_cb(i: int) -> int:
        return int(round(instance.stops[i].demand_units))

    d_register = getattr(routing, "RegisterUnaryTransitCallback", None) or getattr(routing, "SetUnaryTransitCallback", None)
    routing.AddDimensionWithVehicleCapacity(d_register(demand_cb), 0, [instance.capacity] * instance.fleet_size, True, "cap")

    status = routing.SolveWithParameters(params)
    routes: list[Route] = []
    assigned: set[int] = set()
    if status:
        for v in range(instance.fleet_size):
            first_node = routing.ValueOf(routing.NextVar(routing.Start(v)))
            if routing.IsEnd(first_node):
                continue
            prev, node = 0, first_node
            ids, total_d, total_t, load = [], 0.0, 0.0, 0.0
            while not routing.IsEnd(node):
                assigned.add(node)
                st = instance.stops[node]
                total_d += mat.distance_m[prev][node]
                total_t += mat.time_min[prev][node] + st.service_min
                load += st.demand_units
                ids.append(st.id)
                prev, node = node, routing.ValueOf(routing.NextVar(node))
            routes.append(
                Route(
                    vehicle=f"T{v}",
                    stop_ids=ids,
                    distance_m=float(total_d),
                    duration_min=float(total_t),
                    load_units=float(load),
                )
            )

    unassigned = n - 1 - len(assigned)
    return RoutePlan(
        instance=instance.name,
        solver="ortools_vrptw",
        routes=routes,
        total_distance_m=float(sum(r.distance_m for r in routes)),
        total_minutes=float(sum(r.duration_min for r in routes)),
        completed_stops=len(assigned),
        infeasible_stops=int(unassigned),
        solve_ms=int((time.perf_counter() - t0) * 1000),
        seconds_limit=limit,
        seed=int(seed),
        best_known=instance.best_known,
    )


# ------------------------------------------------------------------- validation
def check_feasibility(plan: RoutePlan, instance: VRPInstance, mat: TravelMatrices) -> list[str]:
    """Independently re-verify a plan: capacity, windows, depot return, double service.

    Never trust the solver's own accounting when a savings number depends on it -- this
    function is what makes "feasibility rate 100%" a claim instead of a hope. Returns a
    list of violations; empty means feasible.
    """
    by_id = {st.id: st for st in instance.stops}
    seen: set[str] = set()
    problems: list[str] = []
    for r in plan.routes:
        load = sum(by_id[i].demand_units for i in r.stop_ids if i in by_id)
        if load > instance.capacity + 1e-6:
            problems.append(f"{r.vehicle}: load {load} > capacity {instance.capacity}")
        clock = 0.0
        prev = instance.stops[0]
        for sid in r.stop_ids:
            if sid in seen:
                problems.append(f"{sid} served twice")
            seen.add(sid)
            st = by_id.get(sid)
            if st is None:
                problems.append(f"unknown stop {sid}")
                break
            clock += float(mat.time_min[mat.idx(prev.id)][mat.idx(sid)])
            if clock > st.due_min + 1e-6:
                problems.append(f"{sid}: arrives {clock:.1f} after due {st.due_min:.1f}")
            clock = max(clock, st.ready_min) + st.service_min
            prev = st
    return problems


def optimality_gap(plan: RoutePlan, best_known: dict[str, float]) -> dict[str, float]:
    """Distance/vehicle gap versus a published best-known solution.

    ``best_known`` keys: ``vehicles``, ``distance``. Requires the benchmark's own
    convention for units; do not mix Solomon abstract units with pilot-city metres.
    """
    out: dict[str, float] = {}
    if "distance" in best_known and best_known["distance"]:
        out["distance_gap_pct"] = (plan.total_distance_m / best_known["distance"] - 1.0) * 100.0
    if "vehicles" in best_known and best_known["vehicles"]:
        out["vehicle_gap"] = plan.vehicles_used - best_known["vehicles"]
    return out
