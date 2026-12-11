"""Routing: instance parsing, capacity discipline, feasibility re-verification."""

from __future__ import annotations

import numpy as np
import pytest

from qcommerce.demo import demo_solomon_instance
from qcommerce.optimise.travel_matrix import build_matrix, euclidean_m, haversine_m, stop_minutes
from qcommerce.optimise.vrp import VRPInstance, check_feasibility, nearest_neighbour, optimality_gap, parse_solomon
from qcommerce.schemas import Route, RoutePlan, Stop


@pytest.fixture()
def instance_file(tmp_path):
    p = tmp_path / "DEMO19.txt"
    p.write_text(demo_solomon_instance(), encoding="utf-8")
    return p


def test_parse_solomon_reads_depot_demand_and_windows(instance_file) -> None:
    inst = parse_solomon(instance_file)
    assert inst.stops[0].is_depot or inst.stops[0].id == "0"
    assert len(inst.customers) == 19
    assert inst.capacity == 30
    assert all(c.due_min >= c.ready_min for c in inst.customers)
    assert all(c.demand_units > 0 for c in inst.customers)


def test_nearest_neighbour_never_exceeds_vehicle_capacity(instance_file) -> None:
    inst = parse_solomon(instance_file)
    mat = build_matrix(inst.stops, geometry="euclidean")
    plan = nearest_neighbour(inst, mat)
    by_id = {s.id: s.demand_units for s in inst.stops}
    for r in plan.routes:
        assert sum(by_id[i] for i in r.stop_ids) <= inst.capacity + 1e-6


def test_nearest_neighbour_serves_every_stop_when_capacity_allows(instance_file) -> None:
    inst = parse_solomon(instance_file)
    mat = build_matrix(inst.stops, geometry="euclidean")
    plan = nearest_neighbour(inst, mat)
    assert plan.completed_stops == len(inst.customers)
    assert plan.infeasible_stops == 0
    assert len({i for r in plan.routes for i in r.stop_ids}) == plan.completed_stops


def test_feasibility_checker_flags_a_route_that_breaks_a_time_window() -> None:
    """The checker must catch a hand-built violation, or it validates nothing."""
    stops = [
        Stop(id="0", x=0.0, y=0.0, demand_units=0, ready_min=0, due_min=10000, service_min=0, is_depot=True),
        Stop(id="1", x=50.0, y=0.0, demand_units=5, ready_min=0, due_min=1.0, service_min=1.0),
    ]
    inst = VRPInstance(name="violating", capacity=20, fleet_size=2, stops=stops)
    mat = build_matrix(stops, geometry="euclidean")
    bad = RoutePlan(
        instance="violating",
        solver="nearest_neighbour",
        routes=[Route(vehicle="X", stop_ids=["1"], distance_m=50000, duration_min=100, load_units=5)],
        total_distance_m=50000,
        total_minutes=100,
        completed_stops=1,
        infeasible_stops=0,
        solve_ms=1,
        seconds_limit=0,
        seed=7,
    )
    problems = check_feasibility(bad, inst, mat)
    assert any("after due" in p for p in problems)


def test_feasibility_checker_flags_overcapacity_and_double_service() -> None:
    stops = [
        Stop(id="0", x=0.0, y=0.0, demand_units=0, ready_min=0, due_min=10000, service_min=0, is_depot=True),
        Stop(id="1", x=1.0, y=0.0, demand_units=15, ready_min=0, due_min=10000, service_min=1.0),
    ]
    inst = VRPInstance(name="cap", capacity=10, fleet_size=2, stops=stops)
    mat = build_matrix(stops, geometry="euclidean")
    bad = RoutePlan(
        instance="cap",
        solver="nearest_neighbour",
        routes=[Route(vehicle="X", stop_ids=["1", "1"], distance_m=100, duration_min=10, load_units=30)],
        total_distance_m=100,
        total_minutes=10,
        completed_stops=2,
        infeasible_stops=0,
        solve_ms=1,
        seconds_limit=0,
        seed=7,
    )
    problems = check_feasibility(bad, inst, mat)
    assert any("capacity" in p for p in problems)
    assert any("served twice" in p for p in problems)


def test_clean_plan_reports_no_violations(instance_file) -> None:
    inst = parse_solomon(instance_file)
    mat = build_matrix(inst.stops, geometry="euclidean")
    plan = nearest_neighbour(inst, mat)
    assert check_feasibility(plan, inst, mat) == []


def test_minutes_per_stop_is_total_time_over_completed_drops(instance_file) -> None:
    inst = parse_solomon(instance_file)
    mat = build_matrix(inst.stops, geometry="euclidean")
    plan = nearest_neighbour(inst, mat)
    assert plan.minutes_per_stop == pytest.approx(plan.total_minutes / plan.completed_stops)


def test_optimality_gap_uses_the_benchmark_convention() -> None:
    plan = RoutePlan(
        instance="R101",
        solver="ortools_vrptw",
        routes=[Route(vehicle="T0", stop_ids=["1"], distance_m=1050, duration_min=10, load_units=1)],
        total_distance_m=1050,
        total_minutes=10,
        completed_stops=1,
        infeasible_stops=0,
        solve_ms=100,
        seconds_limit=15,
        seed=7,
    )
    gap = optimality_gap(plan, {"distance": 1000.0, "vehicles": 1})
    assert gap["distance_gap_pct"] == pytest.approx(5.0)
    assert gap["vehicle_gap"] == 0


def test_euclidean_and_haversine_units_are_metres() -> None:
    a = Stop(id="a", x=0.0, y=0.0, demand_units=1, ready_min=0, due_min=10, service_min=0)
    b = Stop(id="b", x=1.0, y=0.0, demand_units=1, ready_min=0, due_min=10, service_min=0)
    assert euclidean_m(a, b) == pytest.approx(1000.0)
    # One degree of latitude at the equator is roughly 111 km.
    c = Stop(id="c", x=0.0, y=0.0, demand_units=1, ready_min=0, due_min=10, service_min=0)
    d = Stop(id="d", x=1.0, y=0.0, demand_units=1, ready_min=0, due_min=10, service_min=0)
    assert 110_000 < haversine_m(c, d) < 112_000


def test_stop_minutes_includes_service_time() -> None:
    m = stop_minutes(22000.0, service_min=5.0, speed_kmh=22.0)
    assert m == pytest.approx(60.0 + 5.0)


def test_matrix_is_symmetric_with_zero_diagonal(instance_file) -> None:
    inst = parse_solomon(instance_file)
    mat = build_matrix(inst.stops, geometry="euclidean")
    np.testing.assert_allclose(mat.distance_m, mat.distance_m.T)
    assert float(np.trace(mat.distance_m)) == 0.0
    assert mat.source == "euclidean"
