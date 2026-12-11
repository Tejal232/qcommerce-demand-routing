"""Seasonal naive: the mandatory floor and the MASE denominator.

Implemented in full because it must never be the thing you debug at 2am in
week 5. If the learned models cannot beat this, the project has no finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcommerce.config import get_settings


def seasonal_naive(history: np.ndarray, horizon: int, m: int | None = None) -> np.ndarray:
    """Repeat the last full seasonal cycle, tiled to ``horizon``.

    ``m`` defaults to the configured seasonal period (7 for daily retail).
    When history is shorter than one cycle, falls back to the mean of the
    available history rather than emitting NaN.
    """
    m = m or get_settings().seasonal_period
    h = np.asarray(history, dtype=float)
    h = h[~np.isnan(h)]
    if h.size == 0:
        return np.zeros(horizon)
    if h.size < m:
        return np.full(horizon, h.mean())
    cycle = h[-m:]
    reps = int(np.ceil(horizon / m))
    return np.tile(cycle, reps)[:horizon]


def seasonal_naive_drift(
    history: np.ndarray, horizon: int, m: int | None = None, damp: float = 0.9
) -> np.ndarray:
    """Seasonal naive plus a damped linear drift term.

    Captures trend, which plain seasonal naive cannot, and is a nastier
    baseline to beat. ``damp`` < 1 is the standard damped-trend stabiliser.
    """
    m = m or get_settings().seasonal_period
    h = np.asarray(history, dtype=float)
    base = seasonal_naive(h, horizon, m)
    if h.size < 2:
        return base
    slope = (h[-1] - h[0]) / (h.size - 1)
    cumulative = np.cumsum([slope * damp**i for i in range(1, horizon + 1)])
    return base + cumulative


def naive_from_panel(
    panel: pd.DataFrame, horizon: int, m: int | None = None, drift: bool = False
) -> pd.DataFrame:
    """Vectorised over the panel: returns ``series_id, ds, yhat``.

    Takes the tail of each series strictly before its own last observation, so
    it is safe to call inside a rolling-origin loop that has already truncated
    the panel.
    """
    rows: list[pd.DataFrame] = []
    for sid, grp in panel.sort_values("ds").groupby("series_id", sort=False):
        hist = grp["y"].to_numpy(dtype=float)
        last_ds = pd.Timestamp(grp["ds"].max())
        yhat = seasonal_naive_drift(hist, horizon, m) if drift else seasonal_naive(hist, horizon, m)
        dates = pd.date_range(last_ds + pd.Timedelta(days=1), periods=horizon, freq="D")
        rows.append(pd.DataFrame({"series_id": sid, "ds": dates, "yhat": yhat}))
    if not rows:
        return pd.DataFrame(columns=["series_id", "ds", "yhat"])
    return pd.concat(rows, ignore_index=True)


def rolling_one_step_forecasts(
    panel: pd.DataFrame, days: list, m: int | None = None, drift: bool = False
) -> pd.DataFrame:
    """Issue one-step-ahead forecasts for each evaluation day: ``origin, series_id, ds, yhat``.

    ``TreatmentPolicy`` refuses a day with no issued forecast, because silently reusing an
    older origin launders staleness into the counterfactual. This helper produces exactly
    the frame that contract wants, truncating history strictly before each origin.
    """
    frames = []
    for d in days:
        day = pd.Timestamp(d)
        hist = panel[panel["ds"] < day]
        if hist.empty:
            continue
        f = naive_from_panel(hist, 1, m, drift)
        f["origin"] = day.date()
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["series_id", "ds", "yhat", "origin"])
    return pd.concat(frames, ignore_index=True)


def scale_from_train(history: np.ndarray, m: int | None = None) -> float:
    """The MASE denominator for one series: mean absolute seasonal change."""
    m = m or get_settings().seasonal_period
    h = np.asarray(history, dtype=float)
    h = h[~np.isnan(h)]
    if h.size <= m:
        return 0.0
    return float(np.abs(h[m:] - h[:-m]).mean())
