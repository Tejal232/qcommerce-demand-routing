"""The gbm arm has to reach the leaderboard, not just run.

Two ways the sanctioned backtest quietly dropped it: the panel's object-dtype
metadata (``store_id``, ``region``) reached the booster as "features" and raised
inside ``fit``, and the inference frame carried in-sample dates, so scoring
against held-out targets matched zero rows. Both made ``make train`` unusable
while the naive arm kept printing a clean table.
"""

from __future__ import annotations

from datetime import date
from importlib.util import find_spec

import numpy as np
import pandas as pd
import pytest

from qcommerce.forecast.backtest import _issue_frame, _score_frame, run_backtest
from qcommerce.forecast.features import build_features
from qcommerce.forecast.gbm import GBMForecaster
from qcommerce.forecast.naive import naive_from_panel

needs_booster = pytest.mark.skipif(
    find_spec("lightgbm") is None and find_spec("sklearn") is None, reason="no booster installed"
)

ORIGIN = date(2024, 11, 1)
HORIZON = 14


@pytest.fixture()
def small_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """12 of the 40 demo series: still well over ``MIN_TRAIN_ROWS``, fits in seconds."""
    keep = sorted(panel["series_id"].unique())[:12]
    return panel[panel["series_id"].isin(keep)]


@needs_booster
def test_fit_skips_object_dtype_metadata(small_panel: pd.DataFrame) -> None:
    train, _ = build_features(small_panel, ORIGIN, horizon=HORIZON)
    assert "store_id" in train.columns  # the panel really does carry the metadata
    fitted = GBMForecaster(quantiles=(0.5,)).fit(train)
    assert "store_id" not in fitted.feature_names
    assert "region" not in fitted.feature_names
    assert {"lag_7", "roll_mean_7", "dow"} <= set(fitted.feature_names)


@needs_booster
def test_issuance_frames_are_dated_past_their_last_observation(small_panel: pd.DataFrame) -> None:
    train, _ = build_features(small_panel, ORIGIN, horizon=HORIZON)
    issued = _issue_frame(train, horizon=HORIZON)
    assert issued["ds"].min() > train["ds"].max()
    assert issued.groupby("series_id")["ds"].count().eq(HORIZON).all()
    assert not issued.duplicated(["series_id", "ds"]).any()


@needs_booster
def test_gbm_predictions_join_to_held_out_targets(small_panel: pd.DataFrame) -> None:
    """The join that silently produced an empty gbm arm, asserted directly."""
    train, targets = build_features(small_panel, ORIGIN, horizon=HORIZON)
    hist = small_panel[small_panel["ds"] < pd.Timestamp(ORIGIN)]
    actual = targets.dropna(subset=["y"])
    scale = hist.groupby("series_id")["y"].apply(lambda x: float(np.abs(x.iloc[7:] - x.iloc[:-7]).mean()))

    scored = _score_frame(
        GBMForecaster(quantiles=(0.5,)).fit(train).predict_frame(_issue_frame(train, HORIZON))[
            ["series_id", "ds", "q_0.5"]
        ].rename(columns={"q_0.5": "yhat"}),
        actual,
        scale,
        7,
    )
    naive = _score_frame(naive_from_panel(hist, HORIZON, 7), actual, scale, 7)
    assert len(scored) == len(naive) == hist["series_id"].nunique()
    assert (scored["n"] == naive["n"]).all()
    assert scored["n"].min() > 0


@needs_booster
def test_gbm_arm_appears_in_the_backtest_output(small_panel: pd.DataFrame, monkeypatch) -> None:
    from qcommerce.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "horizon_days", 7)  # one quantile, short horizon: the arms are what is under test
    monkeypatch.setattr(settings, "quantiles", (0.5,))
    per_origin, per_series = run_backtest(
        small_panel, ORIGIN, n_origins=2, models=("naive", "gbm"), refit_every=99, max_series=None
    )
    assert set(per_series["model"]) == {"naive", "gbm"}
    gbm = per_origin[per_origin["model"] == "gbm"]
    assert len(gbm) > 0, "gbm backtest scored zero rows"
    assert gbm["wape"].notna().any()
    assert gbm["n"].min() > 0
    assert (gbm["origin"] >= ORIGIN).all()
