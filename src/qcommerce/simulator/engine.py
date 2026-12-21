"""Day-by-day replay engine.

Both arms run through this single loop, in the same step order, on the same oracle.
Every quantity that later becomes money is recorded here as a physical outcome
(units served, units lost, node-days out of stock, courier minutes) so the cost model
stays a separate, editable layer.

Scope honesty: this simulates inventory physics and dispatch time. It does not simulate
traffic, weather, courier behaviour, substitutions, or the operator's real ordering
cadence. Those are the sim-to-real gap named in docs/evaluation-plan.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qcommerce.config import CostModel, get_settings
from qcommerce.schemas import ArmResult, DailyOutcome
from qcommerce.simulator.policies import Policy

# Dispatcher: (day, orders_with_coords) -> (minutes, distance_m, completed, infeasible)
Dispatcher = Callable[[pd.Timestamp, list[dict]], tuple[float, float, int, int]]


@dataclass
class EngineState:
    """Mutable inventory book. Deliberately explicit so the accounting is reviewable."""

    on_hand: dict[str, float] = field(default_factory=dict)
    pipeline: dict = field(default_factory=dict)  # arrival_date -> {node: qty}
    history: list = field(default_factory=list)

    def schedule(self, arrival, node: str, qty: float) -> None:
        bucket = self.pipeline.setdefault(arrival, {})
        bucket[node] = bucket.get(node, 0.0) + qty

    def receive(self, arrival) -> dict[str, float]:
        return self.pipeline.pop(arrival, {})


def simple_zone_dispatch(day: pd.Timestamp, orders: list[dict], speed_kmh: float | None = None) -> tuple[float, float, int, int]:
    """Baseline dispatcher: fixed radius zones, no sequencing, no window awareness.

    Cost is a function of stop count and straight-line distance from the zone centroid,
    which is what a zone-based manual dispatch effectively pays. The treatment replaces
    this with :func:`qcommerce.optimise.vrp.ortools_vrptw` over the same stop list.
    """
    v = speed_kmh or get_settings().mean_speed_kmh
    if not orders:
        return 0.0, 0.0, 0, 0
    xs = np.array([o["x"] for o in orders], dtype=float)
    ys = np.array([o["y"] for o in orders], dtype=float)
    cx, cy = float(xs.mean()), float(ys.mean())
    dist_km = float(np.hypot(xs - cx, ys - cy).sum() * 2.0 + np.ptp(xs) + np.ptp(ys))
    minutes = dist_km / max(v, 0.1) * 60.0 + sum(float(o.get("service", 4.0)) for o in orders)
    return minutes, dist_km * 1000.0, len(orders), 0


def run_arm(
    arm: str,
    policy: Policy,
    oracle: object,
    panel: pd.DataFrame,
    days: list[pd.Timestamp],
    nodes: list[str],
    coords: pd.DataFrame | None = None,
    costs: CostModel | None = None,
    dispatcher: Dispatcher | None = None,
    capacity: float | None = None,
) -> ArmResult:
    """Replay ``policy`` over ``days`` against the oracle.

    Step order per day, fixed for every arm:
      1. receipts scheduled ``lead_time_days`` ago land;
      2. policy issues replenishment (it may see history only up to yesterday);
      3. realised demand arrives and is served from stock, remainder is lost;
      4. dispatch: stops with coordinates are routed by ``dispatcher``, minutes and
         distance accumulated, unserved stops counted as infeasible;
      5. holding and shortage costs are booked from the physical outcomes.

    ``coords`` missing or ``None`` runs the whole comparison with inventory effects only
    and sets the dispatch fields to zero -- useful for ``A_forecast_only`` and for CI, and
    it must never be reported as a routing result.
    """
    s = get_settings()
    c = costs or s.cost
    dispatch = dispatcher or simple_zone_dispatch
    pos: dict[str, tuple[float, float]] = {}
    if coords is not None:
        c2 = coords.copy()
        if not {"node", "x", "y"}.issubset(c2.columns):
            raise ValueError("coords frame needs columns: node, x, y")
        pos = {str(t.node): (float(t.x), float(t.y)) for t in c2.itertuples(index=False)}
    state = EngineState(on_hand=dict.fromkeys(nodes, 0.0))
    outcomes: list[DailyOutcome] = []
    panel = panel.copy()
    panel["ds"] = pd.to_datetime(panel["ds"])

    for i, day in enumerate(days):
        for n, qty in state.receive(day.date()).items():
            state.on_hand[n] = state.on_hand.get(n, 0.0) + qty

        history = panel[panel["ds"] <= day - pd.Timedelta(days=1)]
        actions = policy.plan(day, history, nodes)

        orders: list[dict] = []
        units_demanded = units_served = units_lost = 0.0
        stockout_days = 0.0
        orders_today = 0
        for n in nodes:
            realised = float(oracle.realise(day.date(), n, day.date()).units)  # type: ignore[attr-defined]
            qty = float(actions.replenishment.get(n, 0.0))
            if not np.isfinite(qty):
                qty = 0.0  # a policy returning NaN must not poison the accounting
            cap = capacity if capacity is not None else np.inf
            state.schedule(
                (day + pd.Timedelta(days=c.lead_time_days)).date(),
                n,
                min(qty, max(cap - state.on_hand.get(n, 0.0), 0.0)),
            )
            have = state.on_hand.get(n, 0.0)
            served = min(have, realised)
            lost = realised - served
            if realised > 0 and served < realised:
                stockout_days += 1.0
            state.on_hand[n] = have - served
            units_demanded += realised
            units_served += served
            units_lost += lost
            if realised > 0:
                # Modelled order count drives the per-1,000-order normalisation and the
                # per-order fixed pick/pack cost, so it must not depend on whether this
                # arm was given coordinates.
                orders_today += 1
            if realised > 0 and str(n) in pos:
                x, y = pos[str(n)]
                orders.append(
                    {
                        "id": str(n),
                        "x": x,
                        "y": y,
                        "units": realised,
                        "due": 480.0 + 30.0 * min(i, 10),
                        "ready": 0.0,
                        "service": s.service_minutes,
                    }
                )

        minutes, distance, _completed, _infeasible = dispatch(day, orders)
        outcomes.append(
            DailyOutcome(
                day=day.date(),
                policy=policy.name,
                arm=arm,
                units_demanded=units_demanded,
                units_served=units_served,
                units_lost=units_lost,
                stockout_node_days=stockout_days,
                holding_cost=sum(state.on_hand.values()) * c.unit_cost * c.holding_rate_per_day,
                shortage_cost=units_lost * c.stockout_penalty_per_unit,
                courier_minutes=minutes,
                courier_cost=minutes * c.courier_cost_per_minute + orders_today * c.order_fixed_cost,
                distance_m=distance,
                orders=orders_today,
            )
        )

    return ArmResult(arm=arm, days=outcomes)


def paired_frame(a: ArmResult, b: ArmResult) -> pd.DataFrame:
    """Day-aligned differences ``treatment - baseline`` for the bootstrap.

    Requires identical day sets; a mismatch means the arms saw different worlds, which
    invalidates the comparison, so this raises instead of outer-joining.
    """
    ta = pd.DataFrame([o.model_dump() for o in a.days])
    tb = pd.DataFrame([o.model_dump() for o in b.days])
    if not ta["day"].equals(tb["day"]):
        raise ValueError("arms evaluated different days: the counterfactual is invalid")
    keys = ["holding_cost", "shortage_cost", "courier_cost", "courier_minutes", "units_lost", "stockout_node_days", "distance_m", "orders"]
    out = ta[["day", "orders"]].copy()
    for k in keys:
        out[f"d_{k}"] = tb[k].to_numpy() - ta[k].to_numpy()
    out["arm_baseline"], out["arm_treatment"] = a.arm, b.arm
    return out
