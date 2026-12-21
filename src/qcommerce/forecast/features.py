"""Feature construction with the leakage gate.

``build_features`` is the only sanctioned way to turn the panel into a model
matrix. It refuses, loudly, to hand a model anything dated on or after the
forecast origin. That assertion is the single most important line of code in the
repository: without it every held-out number in the savings report is theatre.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

LAGS = (7, 14, 21, 28)
ROLLS = (7, 14, 28)


class LeakageError(RuntimeError):
    """Raised when a feature window touches or crosses the forecast origin."""


def assert_no_future(df: pd.DataFrame, origin: date, ds_col: str = "ds") -> None:
    """Guard: every row fed to a model or feature builder predates ``origin``."""
    if df.empty:
        return
    latest = pd.to_datetime(df[ds_col]).max().date()
    if latest >= origin:
        raise LeakageError(f"feature window reaches {latest.isoformat()}, origin is {origin.isoformat()}")


def add_lag_features(panel: pd.DataFrame, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """Per-series lags. Assumes one contiguous row per (series_id, ds)."""
    out = panel.sort_values(["series_id", "ds"]).copy()
    for lag in lags:
        out[f"lag_{lag}"] = out.groupby("series_id")["y"].shift(lag)
    return out


def add_rolling_features(panel: pd.DataFrame, windows: tuple[int, ...] = ROLLS, min_periods: int = 3) -> pd.DataFrame:
    """Shifted rolling mean/std: the window ends at t-1, never at t.

    ``shift(1)`` before ``rolling`` is the difference between a valid predictor
    and a memorised answer. Do not remove it to improve scores.
    """
    out = panel.sort_values(["series_id", "ds"]).copy()
    g = out.groupby("series_id")["y"]
    for w in windows:
        out[f"roll_mean_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=min_periods).mean())
        out[f"roll_std_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=min_periods).std())
        out[f"roll_max_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=min_periods).max())
    return out


def add_calendar_features(df: pd.DataFrame, ds_col: str = "ds") -> pd.DataFrame:
    """Weekday / week-of-year / month / is_weekend / day index.

    Cyclical encodings (sin/cos) are intentionally left to the deep model; the
    tree models do fine on the raw integers and are easier to explain in error
    analysis.
    """
    out = df.copy()
    d = pd.to_datetime(out[ds_col])
    out["dow"] = d.dt.day_of_week
    out["week"] = d.dt.isocalendar().week.astype(int)
    out["month"] = d.dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    return out


def build_features(
    panel: pd.DataFrame,
    origin: date,
    horizon: int = 14,
    covariate_cols: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, targets)`` for a single rolling origin.

    Args:
        panel: tidy panel with columns ``series_id, ds, y`` plus any covariates.
        origin: first future day to be predicted. Strictly excluded from ``train``.
        horizon: number of days ahead.
        covariate_cols: known-future covariates (holiday flags, promo, oil price).
            These may reach past the origin because they are genuinely known in
            advance; anything derived from ``y`` may not.

    ``train`` holds lag/rolling/calendar features. ``targets`` is the held-out
    ``(series_id, ds, y)`` slice the score is computed against.
    """
    origin_ts = pd.Timestamp(origin)
    hist = panel[panel["ds"] < origin_ts].copy()
    assert_no_future(hist, origin)

    feats = add_calendar_features(add_rolling_features(add_lag_features(hist)))
    future_mask = (panel["ds"] >= origin_ts) & (panel["ds"] < origin_ts + pd.Timedelta(days=horizon))
    targets = panel.loc[panel["ds"].isin(panel.loc[future_mask, "ds"]), ["series_id", "ds", "y"]].copy()

    # Last-observed value per series becomes the static carry-forward column the
    # multi-step forecasters consume at inference time.
    last = feats.sort_values("ds").groupby("series_id").tail(1).set_index("series_id")
    carry = last[["y"] + [f"lag_{lag}" for lag in LAGS if f"lag_{lag}" in last.columns]].rename(
        columns={"y": "y_last"}
    )
    train = feats.merge(carry, on="series_id", how="left", suffixes=("", "_carry"))
    if covariate_cols:
        keep = ["series_id", "ds", *covariate_cols]
        train = train.merge(panel[keep], on=["series_id", "ds"], how="left")
    return train, targets


def horizon_grid(origin: date, horizon: int) -> list[date]:
    """The evaluation dates for one origin, in order."""
    return [origin + timedelta(days=i) for i in range(horizon)]


def origins(start: date, count: int, step: int = 1) -> list[date]:
    """Rolling-origin schedule: ``count`` origins ``step`` days apart."""
    return [start + timedelta(days=i * step) for i in range(count)]


def zero_share(series: pd.Series) -> float:
    """Intermittency diagnostic; drives the Croston stretch-goal decision."""
    s = np.asarray(series, dtype=float)
    if s.size == 0:
        return float("nan")
    return float(np.mean(s == 0))
