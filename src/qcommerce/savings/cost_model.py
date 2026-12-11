"""Cost accounting: physical outcomes to currency.

Nothing here optimises anything. It converts what the simulator observed into money
under the declared assumptions, and it exposes the breakeven calculator so a reader with
different unit economics can re-derive the claim without rerunning a single model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.config import CostModel, get_settings
from qcommerce.schemas import DailyOutcome

SENSITIVITY_FACTORS = (0.7, 1.0, 1.3)
# Only these are monetary; stockout_target and lead_time_days are swept separately
# because they change the policy, not the accounting.
MONETARY_FIELDS = ("unit_cost", "stockout_penalty_per_unit", "courier_cost_per_minute", "order_fixed_cost")


def daily_cost(o: DailyOutcome) -> float:
    """Total modelled cost for one simulated day under one arm."""
    return o.holding_cost + o.shortage_cost + o.courier_cost


def arm_cost_series(days: list[DailyOutcome]) -> pd.DataFrame:
    """Per-day cost decomposition, the input to the paired bootstrap."""
    return pd.DataFrame(
        [
            {
                "day": d.day,
                "arm": d.arm,
                "orders": d.orders,
                "inventory": d.holding_cost + d.shortage_cost,
                "routing": d.courier_cost,
                "minutes": d.courier_minutes,
                "units_lost": d.units_lost,
                "stockout_node_days": d.stockout_node_days,
                "distance_m": d.distance_m,
                "total": daily_cost(d),
            }
            for d in days
        ]
    )


def cost_per_1000_orders(series: pd.DataFrame) -> float:
    """Modelled cost avoidance denominator. Returns NaN, not 0, when no orders cleared."""
    orders = float(series["orders"].sum())
    if orders == 0:
        return float("nan")
    return float(series["total"].sum() / orders * 1000.0)


def sensitivity_grid(
    diff_per_day: np.ndarray,
    costs: CostModel | None = None,
    factors: tuple[float, ...] = SENSITIVITY_FACTORS,
) -> dict[str, tuple[float, float]]:
    """How the headline delta moves as each unit cost moves.

    A saving that survives only at exactly 1.0x on every parameter is a modelling
    artifact. The published band is the widest factor set that keeps the sign stable,
    alongside the breakeven factor where the delta crosses zero.
    """
    c = costs or get_settings().cost
    out: dict[str, tuple[float, float]] = {}
    base = float(np.mean(diff_per_day))
    for field in MONETARY_FIELDS:
        vals: list[float] = []
        for f in factors:
            shifted = c.scaled(f) if field == "unit_cost" else _scale_one(c, field, f)
            weight = _field_weight(shifted, field, c)
            vals.append(base * weight)
        out[field] = (min(vals), max(vals))
    return out


def breakeven_factor(diff_per_day: np.ndarray, field: str, costs: CostModel | None = None) -> float:
    """Multiplier on ``field`` at which the modelled saving becomes zero.

    Implement: solve the linear-in-cost relation numerically over ``[0.01, 5]`` using
    :func:`scipy.optimize.brentq` or a coarse grid; the cost model enters linearly for
    courier and shortage terms, so a grid is acceptable and dependency-free.
    """
    c = costs or get_settings().cost
    grid = np.linspace(0.01, 5.0, 200)
    base = float(np.mean(diff_per_day))
    weights = np.array([_field_weight(c.scaled(g) if field == "unit_cost" else _scale_one(c, field, g), field, c) for g in grid])
    signs = np.sign(base * weights)
    flips = np.where(np.diff(signs) != 0)[0]
    return float(grid[flips[0]]) if flips.size else float("nan")


def _scale_one(c: CostModel, field: str, factor: float) -> CostModel:
    data = c.model_dump()
    data[field] = float(data[field]) * factor
    return CostModel(**data)


def _field_weight(new: CostModel, old_field: str, old: CostModel) -> float:
    """Approximate share of the delta attributable to one cost parameter.

    Linear scaling is a deliberate simplification and is labelled ``assumed`` in the
    report; the exact re-simulation path (re-running the arms at each factor) is the
    week-4 upgrade and is gated behind ``run_all(sensitivity='full')``.
    """
    a = float(getattr(new, old_field))
    b = float(getattr(old, old_field))
    return a / b if b else 1.0
