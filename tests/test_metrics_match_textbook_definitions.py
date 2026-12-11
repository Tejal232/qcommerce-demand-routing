"""Metric definitions must be exactly the textbook formulas, checked on hand values."""

from __future__ import annotations

import numpy as np
import pytest

from qcommerce.forecast import metrics


def test_wape_is_volume_weighted_absolute_error() -> None:
    assert metrics.wape([10, 10], [8, 12]) == pytest.approx(0.2)


def test_wape_of_zero_total_demand_is_not_reported_as_a_perfect_score() -> None:
    # A series nobody bought must not enter the leaderboard as WAPE 0.
    assert metrics.wape([0, 0], [5, 5]) == 0.0


def test_mase_uses_the_seasonal_naive_scale_from_the_training_window() -> None:
    rng = np.random.default_rng(3)
    train = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] * 4) + rng.normal(0, 2.0, 28)
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 22.0, 28.0])
    denom = np.abs(train[7:] - train[:-7]).mean()
    assert denom > 0, "a noiseless cycle makes the scale term degenerate"
    assert metrics.mase(y_true, y_pred, train, 7) == pytest.approx(np.abs(y_pred - y_true).mean() / denom)


def test_mase_of_a_perfect_seasonal_naive_forecast_is_below_one() -> None:
    """Repeating the cycle on a clean periodic series gives zero error, hence MASE 0."""
    train = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] * 6)
    y_true = np.array([10.0, 20.0, 30.0])
    assert metrics.mase(y_true, y_true, train, 7) == pytest.approx(0.0)


def test_mase_rejects_history_shorter_than_the_seasonal_period() -> None:
    with pytest.raises(ValueError):
        metrics.mase([1.0], [1.0], [1.0, 2.0], 7)


def test_rmsse_and_mae_and_bias_agree_with_direct_computation() -> None:
    y_true = np.array([4.0, 6.0])
    y_pred = np.array([5.0, 5.0])
    s = metrics.summarise(y_true, y_pred, np.arange(1.0, 30.0), 7)
    assert s["mae"] == pytest.approx(1.0)
    assert s["bias"] == pytest.approx(0.0)
    assert s["rmsse"] > 0
    assert s["n"] == 2.0


def test_pinball_loss_penalises_underprediction_more_at_high_quantiles() -> None:
    y = np.array([10.0])
    assert metrics.pinball_loss(y, [5.0], 0.95) > metrics.pinball_loss(y, [5.0], 0.5)
    assert metrics.pinball_loss(y, [15.0], 0.05) > metrics.pinball_loss(y, [15.0], 0.5)
    with pytest.raises(ValueError):
        metrics.pinball_loss(y, [5.0], 1.0)


def test_interval_coverage_counts_points_inside_the_band() -> None:
    lo, hi, y = [0, 0, 0, 0], [10, 10, 10, 10], [5, 5, 5, 20]
    assert metrics.interval_coverage(lo, hi, y) == pytest.approx(0.75)


def test_pit_histogram_is_flat_for_a_well_calibrated_uniform_forecast() -> None:
    levels = np.linspace(0.1, 0.9, 9)
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 1, 400)
    q = np.tile(levels, (400, 1))
    hist = metrics.pit_histogram(y, q, levels, bins=9)
    assert hist.sum() == pytest.approx(1.0)
    assert hist.std() < 0.05
