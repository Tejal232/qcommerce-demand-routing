"""Rolling-origin backtest driver.

This is the only sanctioned way to produce a forecast number in the repository.
It exists so that no script, notebook, or API handler can accidentally score a
model on data it trained on, which is the most common way a portfolio project's
"savings" quietly become fiction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qcommerce.config import get_settings
from qcommerce.forecast.features import build_features, origins
from qcommerce.forecast.gbm import GBMForecaster
from qcommerce.forecast.naive import naive_from_panel


@dataclass
class BacktestResult:
    per_origin: pd.DataFrame
    per_series: pd.DataFrame
    per_slice: pd.DataFrame

    def headline(self) -> dict[str, float]:
        """Volume-weighted WAPE and mean MASE per model -- the leaderboard row."""
        rows: dict[str, dict[str, float]] = {}
        for model, grp in self.per_series.groupby("model"):
            abs_err = float(np.nansum(grp["abs_err"]))
            tot = float(np.nansum(grp["y_abs"]))
            rows[model] = {
                "wape": abs_err / tot if tot else float("nan"),
                "mase": float(np.nanmean(grp["mase"])),
                "n_series": float(grp["series_id"].nunique()),
            }
        return {f"{m}_{k}": v for m, r in rows.items() for k, v in r.items()}


def _score_frame(pred: pd.DataFrame, actual: pd.DataFrame, scale: pd.Series, sp: int) -> pd.DataFrame:
    """Join predictions to realised demand and compute per-series error columns."""
    j = pred.merge(actual, on=["series_id", "ds"], how="inner")
    if j.empty:
        return j
    j["abs_err"] = (j["yhat"] - j["y"]).abs()
    j["y_abs"] = j["y"].abs()
    grp = j.groupby("series_id")
    out = grp.apply(
        lambda g: pd.Series(
            {
                "wape": float(g["abs_err"].sum() / g["y_abs"].sum()) if g["y_abs"].sum() else np.nan,
                "mase": float(g["abs_err"].mean() / scale.get(g.name, 0.0))
                if scale.get(g.name, 0.0)
                else np.nan,
                "mae": float(g["abs_err"].mean()),
                "bias": float((g["yhat"] - g["y"]).mean()),
                "n": float(len(g)),
            }
        ),
        include_groups=False,
    )
    return out.reset_index()


def _issue_frame(train: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Each series' last origin-safe feature row, replicated forward across the horizon.

    ``predict_frame`` scores whatever dates the frame carries. Handing it the training
    frame therefore put every prediction on an in-sample day, and the inner join against
    held-out targets in ``_score_frame`` returned nothing: the whole gbm arm vanished from
    the leaderboard instead of losing on accuracy. Dating the tail row forward fixes the
    join without reading a post-origin value -- lags stay frozen at their origin values,
    which is a flat-path approximation of the direct multi-horizon design and is reported
    as a limitation, not as a trained ``horizon_step`` response.
    """
    frames: list[pd.DataFrame] = []
    for _sid, grp in train.sort_values("ds").groupby("series_id", sort=False):
        dates = pd.date_range(pd.Timestamp(grp["ds"].max()) + pd.Timedelta(days=1), periods=horizon, freq="D")
        issued = pd.concat([grp.tail(1)] * horizon, ignore_index=True)
        issued["ds"] = dates
        issued["horizon_step"] = np.arange(1, horizon + 1)
        frames.append(issued)
    if not frames:
        return train.iloc[0:0]
    return pd.concat(frames, ignore_index=True)


def run_backtest(
    panel: pd.DataFrame,
    first_origin: date,
    n_origins: int | None = None,
    models: tuple[str, ...] = ("naive", "gbm"),
    refit_every: int | None = None,
    covariate_cols: tuple[str, ...] = (),
    max_series: int | None = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score ``models`` over ``n_origins`` daily origins.

    Args:
        panel: tidy ``series_id, ds, y`` (+ covariates) frame, whole history.
        first_origin: first day to predict; everything earlier is in-sample.
        models: subset of ``{"naive", "gbm"}``. ``deep`` is wired in week 2.
        refit_every: GBM refit cadence in origins. Coarser than 1 is a deliberate
            free-tier/compute compromise and must be stated as a limitation.
        max_series: cap on series per origin for CPU-bounded runs (None = all).

    Returns:
        ``(per_origin_rows, per_series_rows)`` with metric columns and a
        ``basis="measured"`` tag, because these errors are against realised demand.
    """
    s = get_settings()
    n_origins = n_origins or s.rolling_origins
    refit_every = refit_every or s.refit_every
    horizon = s.horizon_days
    orig = origins(first_origin, n_origins)

    # Recomputed per origin from in-sample history only. A scale term taken from the
    # whole panel would leak evaluation-period variability into MASE.
    def scales_for(hist: pd.DataFrame) -> pd.Series:
        return hist.groupby("series_id")["y"].apply(
            lambda x: float(np.abs(x.iloc[7:] - x.iloc[:-7]).mean()) if len(x) > 14 else 0.0
        )

    per_origin: list[pd.DataFrame] = []
    fitted: GBMForecaster | None = None

    for i, o in enumerate(orig):
        hist = panel[panel["ds"] < pd.Timestamp(o)]
        if max_series:
            keep = hist.groupby("series_id")["y"].count().sort_values(ascending=False).head(max_series).index
            panel_here = panel[panel["series_id"].isin(keep)]
            hist = hist[hist["series_id"].isin(keep)]
        else:
            panel_here = panel
        # build_features takes the FULL panel: it truncates the feature window itself and
        # reads the realised future rows for scoring. Passing an already-truncated frame
        # here would silently return empty targets and a zero-origin leaderboard.
        train, targets = build_features(panel_here, o, horizon, covariate_cols)
        if targets.empty:
            continue
        scale = scales_for(hist)

        actual = targets.rename(columns={"y": "y"}).dropna(subset=["y"])
        if "is_missing" in actual.columns:
            actual = actual[~actual["is_missing"].astype(bool)]

        if "naive" in models:
            ndf = naive_from_panel(hist, horizon, s.seasonal_period)
            rows = _score_frame(ndf.rename(columns={"yhat": "yhat"}), actual, scale, s.seasonal_period)
            if not rows.empty:
                rows["origin"], rows["model"] = o, "naive"
                per_origin.append(rows)

        if "gbm" in models:
            if fitted is None or i % refit_every == 0:
                fitted = GBMForecaster(quantiles=s.quantiles, seed=s.seed).fit(train)
            base = fitted.predict_frame(_issue_frame(train, horizon))
            yhat = base.rename(columns={f"q_{s.quantiles[0]}": "yhat"})[["series_id", "ds", "yhat"]]
            rows = _score_frame(yhat, actual, scale, s.seasonal_period)
            if not rows.empty:
                rows["origin"], rows["model"] = o, "gbm"
                per_origin.append(rows)

    if not per_origin:
        empty = pd.DataFrame(columns=["series_id", "wape", "mase", "mae", "bias", "n", "origin", "model"])
        return empty, empty

    joined = pd.concat(per_origin, ignore_index=True)
    joined["basis"] = "measured"
    per_series = (
        joined.groupby(["model", "series_id"], as_index=False)[["wape", "mase", "mae", "bias"]]
        .mean(numeric_only=True)
        .assign(basis="measured")
    )
    return joined, per_series


def slice_analysis(per_series: pd.DataFrame, meta: pd.DataFrame, by: str = "region") -> pd.DataFrame:
    """Where does the model lose? Joins errors to series metadata and groups.

    Required slices for the write-up: store-size decile, family, weekday,
    promo week, zero-sales share, horizon step. A single aggregate WAPE hides a
    long tail that the operator will feel first.
    """
    j = per_series.merge(meta, on="series_id", how="left")
    if by not in j.columns:
        raise KeyError(f"slice column {by!r} not present in metadata; available: {list(j.columns)}")
    return j.groupby([by, "model"], dropna=False).agg(
        wape=("wape", "mean"), mase=("mase", "mean"), n_series=("series_id", "nunique")
    ).reset_index()
