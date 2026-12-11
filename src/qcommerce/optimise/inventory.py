"""Replenishment: forecast distribution to order quantity.

This is where forecast *calibration* becomes money. A model with a great MAE but a
systematically narrow 95% quantile will pass an accuracy review and empty the shelf.
The newsvendor critical ratio below makes that trade-off explicit and auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcommerce.config import CostModel, get_settings


@dataclass
class ReplenishmentLine:
    node: str
    day: str
    mean_demand: float
    q90: float
    q95: float
    order_up_to: float
    order_qty: float
    target_cycle_service: float
    expected_units_short: float
    expected_holding_cost: float
    expected_shortage_cost: float
    dispersion_source: str = "quantile"


def critical_ratio(c: CostModel) -> float:
    """Newsvendor critical ratio ``Cu / (Cu + Co)``.

    ``Cu`` is the cost of one unit short (stockout penalty plus the purchase cost
    already committed), ``Co`` the cost of holding one unit for a lead-time-plus-review
    day. The result is the service level the order-up-to quantile should target; it is
    derived from the declared cost model, never fitted.
    """
    cu = max(c.stockout_penalty_per_unit, 1e-9)
    co = max(c.unit_cost * c.holding_rate_per_day * max(c.lead_time_days + 1, 1), 1e-9)
    return cu / (cu + co)


def order_up_to(mean: float, dispersion: float, service: float, floor_units: float = 0.0) -> float:
    """Map a predictive quantile to a stock target.

    ``dispersion`` is the forecast spread (``q95 - median``) supplied by the reconciled
    quantile heads; a normal approximation is used only when quantiles are unavailable,
    and the caller must record which path was taken because the two disagree on the tail.
    """
    z = _norm_ppf(min(max(service, 0.5), 0.999))
    return max(floor_units, mean + z * max(dispersion, 0.0))


def _norm_ppf(p: float) -> float:
    """Acklam's inverse normal CDF approximation; avoids a scipy dependency."""
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def expected_short(mean: float, sd: float, level: float) -> float:
    """E[(D - S)+] under a normal demand approximation, in units.

    Used for the cost accounting, not for the order decision (the decision uses the
    empirical predictive quantile). Losing normality here is acceptable; silently
    assuming zero shortfall above the target would not be.
    """
    if sd <= 0:
        return max(mean - level, 0.0)
    z = (level - mean) / sd
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return float(sd * (phi - z * (1 - cdf)))


def plan_replenishment(
    forecast_rows: "object",
    on_hand: "object | None" = None,
    costs: CostModel | None = None,
    fallback_cv: float = 0.25,
) -> list[ReplenishmentLine]:
    """Turn reconciled quantile forecasts into order lines.

    Args:
        forecast_rows: frame with ``node`` (or ``series_id``), ``ds``, ``yhat`` (median)
            and ``q90``/``q95`` columns from ``hierarchy.reconcile_frame``.
        on_hand: optional current stock per node; when omitted lines are gross.
        costs: cost model override, used by the sensitivity sweep.
        fallback_cv: coefficient of variation used when a row carries no usable upper
            quantile, recorded per line as ``dispersion_source="cv_fallback"``.

    Contract:
        * never order a negative or non-finite quantity -- the missing-quantile case is
          handled here rather than propagating NaN into the simulator, which is exactly
          how a "savings" run silently reports a zero-order strawman baseline;
        * the service level comes from :func:`critical_ratio`, so changing a cost
          assumption moves the whole plan in one auditable place;
        * return per-line expected shortage and holding cost so the simulator's
          accounting and the reader's mental model agree.
    """
    c = costs or get_settings().cost
    import pandas as pd

    fc = pd.DataFrame(forecast_rows)  # type: ignore[call-arg]
    if "yhat" not in fc.columns:
        raise ValueError("forecast rows need a median column named 'yhat'")
    cr = critical_ratio(c)
    stock = (
        {}
        if on_hand is None
        else dict(zip(pd.DataFrame(on_hand).iloc[:, 0], pd.DataFrame(on_hand).iloc[:, 1], strict=True))
    )
    z95 = max(_norm_ppf(0.95) - _norm_ppf(0.5), 1e-6)
    lines: list[ReplenishmentLine] = []
    for row in fc.itertuples(index=False):
        node = str(getattr(row, "node", getattr(row, "series_id", "?")))
        mean = float(row.yhat)
        if not math.isfinite(mean):
            continue  # a non-finite median means the forecast never covered this node
        q_90 = float(getattr(row, "q90", math.nan))
        q_hi = float(getattr(row, "q95", q_90))
        source = "quantile"
        if math.isfinite(q_hi) and q_hi >= mean:
            dispersion = q_hi - mean
        elif math.isfinite(q_90) and q_90 >= mean:
            dispersion = q_90 - mean
            q_hi = q_90
        else:
            dispersion = fallback_cv * mean
            q_hi = mean + z95 * dispersion
            source = "cv_fallback"
        sd = dispersion / z95
        S = order_up_to(mean, dispersion, cr)
        have = float(stock.get(node, 0.0))
        short = expected_short(mean, sd, S)
        lines.append(
            ReplenishmentLine(
                node=node,
                day=str(getattr(row, "ds", "")),
                mean_demand=mean,
                q90=q_90 if math.isfinite(q_90) else q_hi,
                q95=q_hi,
                order_up_to=S,
                order_qty=max(S - have, 0.0),
                target_cycle_service=cr,
                expected_units_short=short,
                expected_holding_cost=(S - mean + short) * c.unit_cost * c.holding_rate_per_day,
                expected_shortage_cost=short * c.stockout_penalty_per_unit,
                dispersion_source=source,
            )
        )
    return lines


def baseline_order(mean_trailing: float, uplift: float = 0.20) -> float:
    """Arm ``B0``: trailing mean times a fixed uplift. Kept here so both policies are
    visible in one file and the comparison cannot drift by accident."""
    return float(np.mean(mean_trailing)) * (1.0 + uplift)
