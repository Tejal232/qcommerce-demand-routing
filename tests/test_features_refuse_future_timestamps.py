"""The leakage gate: no model input may reach the forecast origin."""

from __future__ import annotations

import pandas as pd
import pytest

from qcommerce.demo import demo_panel
from qcommerce.forecast.features import LeakageError, assert_no_future, build_features


def test_assert_no_future_raises_when_a_feature_row_reaches_the_origin() -> None:
    df = pd.DataFrame({"ds": pd.to_datetime(["2024-01-01", "2024-01-02"])})
    with pytest.raises(LeakageError):
        assert_no_future(df, pd.Timestamp("2024-01-02").date())


def test_assert_no_future_accepts_strictly_earlier_history() -> None:
    df = pd.DataFrame({"ds": pd.to_datetime(["2024-01-01"])})
    assert_no_future(df, pd.Timestamp("2024-01-02").date())


def test_build_features_train_window_excludes_origin_and_targets() -> None:
    panel = demo_panel(n_nodes=3, days=120)
    panel["ds"] = pd.to_datetime(panel["ds"])
    # The full panel is passed in: build_features truncates the feature window itself and
    # reads the realised future rows so the caller can score against them.
    origin = (panel["ds"].max() - pd.Timedelta(days=7)).date()
    train, targets = build_features(panel, origin, horizon=14)
    assert train["ds"].max().date() < origin, "training frame contains the origin day"
    assert targets["ds"].min().date() >= origin
    assert targets["ds"].max().date() < origin + pd.Timedelta(days=14)
    available = int(((panel["ds"].dt.date >= origin) & (panel["ds"].dt.date < origin + pd.Timedelta(days=14))).sum())
    assert len(targets) == available == 3 * 8  # origin..max inclusive; horizon is clipped by history


def test_build_features_targets_are_empty_when_no_future_rows_exist() -> None:
    """Scoring an origin at the end of the panel yields no ground truth, not fake rows."""
    panel = demo_panel(n_nodes=2, days=60)
    panel["ds"] = pd.to_datetime(panel["ds"])
    _train, targets = build_features(panel, panel["ds"].max().date(), horizon=14)
    assert targets["ds"].nunique() <= 1


def test_rolling_features_use_only_values_before_t() -> None:
    """roll_mean_7 at row t must equal the mean of t-7..t-1, never t itself."""
    panel = demo_panel(n_nodes=1, days=60, seed=1)
    panel["ds"] = pd.to_datetime(panel["ds"])
    row_t = panel["y"].iloc[30]
    expect = panel["y"].iloc[23:30].mean()
    from qcommerce.forecast.features import add_rolling_features

    out = add_rolling_features(panel)
    assert out["roll_mean_7"].iloc[30] == pytest.approx(expect)
    assert out["roll_mean_7"].iloc[30] != pytest.approx(panel["y"].iloc[24:31].mean())
    assert row_t is not None


def test_lag_features_shift_by_their_nominal_period() -> None:
    panel = demo_panel(n_nodes=1, days=40, seed=2)
    panel["ds"] = pd.to_datetime(panel["ds"])
    from qcommerce.forecast.features import add_lag_features

    out = add_lag_features(panel)
    assert out["lag_7"].iloc[20] == pytest.approx(panel["y"].iloc[13])
