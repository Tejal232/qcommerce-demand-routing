"""Optimisation subpackage: routing and inventory.

Money is deliberately absent from this package. The solvers minimise distance,
minutes, and capacity violations; the conversion to currency happens in
:mod:`qcommerce.savings` under a declared, sweepable cost model. Keeping the two
apart is what lets a reviewer change an assumption without re-running a solver.
"""

from qcommerce.optimise.inventory import (
    ReplenishmentLine,
    baseline_order,
    critical_ratio,
    expected_short,
    order_up_to,
    plan_replenishment,
)
from qcommerce.optimise.travel_matrix import TravelMatrices, build_matrix, haversine_m, stop_minutes
from qcommerce.optimise.vrp import (
    VRPInstance,
    check_feasibility,
    instance_from_orders,
    nearest_neighbour,
    optimality_gap,
    ortools_vrptw,
    parse_solomon,
)

__all__ = [
    "ReplenishmentLine",
    "TravelMatrices",
    "VRPInstance",
    "baseline_order",
    "build_matrix",
    "check_feasibility",
    "critical_ratio",
    "expected_short",
    "haversine_m",
    "instance_from_orders",
    "nearest_neighbour",
    "optimality_gap",
    "order_up_to",
    "ortools_vrptw",
    "parse_solomon",
    "plan_replenishment",
    "stop_minutes",
]
