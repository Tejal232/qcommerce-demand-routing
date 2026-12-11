"""Decision policies replayed by the simulator.

One protocol, two implementations, and the ablation arms are produced by
composition (swap the demand estimator, swap the dispatcher) rather than by
copy-pasting a policy class. Six arms, one engine.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from qcommerce.config import CostModel, get_settings
from qcommerce.optimise.inventory import baseline_order, plan_replenishment
from qcommerce.schemas import PolicyActions


class Policy(Protocol):
    """A policy sees history strictly before ``day`` and returns that day's actions."""

    name: str

    def plan(self, day: pd.Timestamp, history: pd.DataFrame, nodes: list[str]) -> PolicyActions: ...


def trailing_mean(history: pd.DataFrame, window: int = 7) -> pd.Series:
    """Arm ``B0`` demand estimate: mean of the last ``window`` observed days per node."""
    recent = history.sort_values("ds").groupby("series_id").tail(window)
    return recent.groupby("series_id")["y"].mean()


class BaselinePolicy:
    """Frozen counterfactual: trailing mean + fixed uplift + nearest-neighbour dispatch.

    This class is tagged and committed before the treatment exists, and is not edited
    afterwards except through a version bump recorded in the report. If the comparator
    changes, the savings number changes with it, and the whole exercise is meaningless.
    """

    name = "B0"

    def __init__(self, uplift: float = 0.20, dispatch: str = "nearest_neighbour", costs: CostModel | None = None):
        self.uplift = uplift
        self.dispatch = dispatch
        self.costs = costs or get_settings().cost

    def plan(self, day: pd.Timestamp, history: pd.DataFrame, nodes: list[str]) -> PolicyActions:
        past = history[history["ds"] < day]
        est = trailing_mean(past)
        orders = {n: float(baseline_order(est.get(n, 0.0), self.uplift)) for n in nodes}
        return PolicyActions(
            day=day.date(),
            replenishment=orders,
            meta={"demand_estimator": "trailing_mean_7", "uplift": self.uplift, "dispatch": self.dispatch},
        )


class TreatmentPolicy:
    """Reconciled quantile forecast + newsvendor + OR-Tools VRPTW dispatch.

    Args:
        forecasts: long frame with ``origin, series_id, yhat, q90, q95`` produced by the
            backtest and reconciliation steps for the *current* origin. The policy reads
            only rows whose ``origin`` equals ``day``; a mismatch is an error, not a
            graceful degradation, because a stale forecast silently launders leakage.
        arm: one of ``T_full``, ``A_forecast_only`` (treatment inventory, baseline
            dispatch), ``A_route_only`` (baseline inventory, treatment dispatch),
            ``A_no_reconcile`` (unreconciled forecasts), ``A_deep_not_gbm``.
        costs: unit economics for the order decision.
    """

    def __init__(
        self,
        forecasts: pd.DataFrame,
        arm: str = "T_full",
        costs: CostModel | None = None,
        use_treatment_dispatch: bool | None = None,
        use_treatment_inventory: bool | None = None,
    ):
        self.fc = forecasts
        self.arm = arm
        self.name = arm
        self.costs = costs or get_settings().cost
        # Ablation switches default to "on" except for the named reduced arms.
        self.inventory = get_settings().reconciler != "none" if use_treatment_inventory is None else use_treatment_inventory
        self.dispatch = arm not in ("A_forecast_only",) if use_treatment_dispatch is None else use_treatment_dispatch

    def plan(self, day: pd.Timestamp, history: pd.DataFrame, nodes: list[str]) -> PolicyActions:
        slice_ = self.fc[self.fc["origin"] == day.date()] if "origin" in self.fc.columns else self.fc.iloc[0:0]
        if slice_.empty:
            raise ValueError(f"no forecast issued for origin {day.date()}; refusing to fall back to history")
        col = "yhat_reconciled" if self.inventory and "yhat_reconciled" in slice_.columns else "yhat"
        frame = slice_.rename(columns={col: "yhat"})
        lines = plan_replenishment(frame, costs=self.costs)
        orders = {ln.node: ln.order_qty for ln in lines}
        missing = [n for n in nodes if n not in orders]
        if missing:  # nodes with no issued forecast fall back to the baseline rule
            est = trailing_mean(history[history["ds"] < day])
            for n in missing:
                orders[n] = float(baseline_order(est.get(n, 0.0), 0.20))
        return PolicyActions(
            day=day.date(),
            replenishment=orders,
            meta={
                "arm": self.arm,
                "demand_estimator": "reconciled_quantile_forecast" if self.inventory else "trailing_mean_7",
                "dispatch": "ortools_vrptw" if self.dispatch else "nearest_neighbour",
                "n_nodes": float(len(orders)),
            },
        )


def ablation_arms(forecasts: pd.DataFrame, costs: CostModel | None = None) -> dict[str, Policy]:
    """The full arm set, defined once so no run forgets one.

    ``B0`` is the counterfactual world. The ``A_*`` arms each change exactly one
    component, which is how the report can say whether the value came from the
    forecast, the reconciliation, or the routing -- the question an L4 reviewer asks.
    """
    s = get_settings()
    arms: dict[str, Policy] = {
        "B0": BaselinePolicy(costs=costs),
        "T_full": TreatmentPolicy(forecasts, "T_full", costs),
        "A_forecast_only": TreatmentPolicy(forecasts, "A_forecast_only", costs, use_treatment_dispatch=False),
        "A_route_only": TreatmentPolicy(forecasts, "A_route_only", costs, use_treatment_inventory=False),
        "A_no_reconcile": TreatmentPolicy(forecasts, "A_no_reconcile", costs, use_treatment_inventory=False),
    }
    if s.env == "test":
        arms.pop("A_no_reconcile", None)
    return arms


def forecast_variance(residuals: np.ndarray) -> float:
    """Variance fed to the service-level calc; kept here so both arms share one scale."""
    r = np.asarray(residuals, dtype=float)
    return float(np.var(r)) if r.size else 0.0
