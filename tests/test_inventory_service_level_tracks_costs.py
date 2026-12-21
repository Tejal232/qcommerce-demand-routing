"""Replenishment economics: service level, dispersion handling, finite quantities."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from qcommerce.config import CostModel
from qcommerce.optimise.inventory import (
    _norm_ppf,
    baseline_order,
    critical_ratio,
    expected_short,
    order_up_to,
    plan_replenishment,
)


def test_critical_ratio_rises_when_stockouts_get_more_expensive() -> None:
    cheap = CostModel(stockout_penalty_per_unit=1.0)
    dear = CostModel(stockout_penalty_per_unit=10.0)
    assert critical_ratio(dear) > critical_ratio(cheap)
    assert 0.0 < critical_ratio(cheap) < 1.0


def test_critical_ratio_falls_when_holding_gets_more_expensive() -> None:
    light = CostModel(holding_rate_per_day=0.005)
    heavy = CostModel(holding_rate_per_day=0.20)
    assert critical_ratio(heavy) < critical_ratio(light)


def test_order_up_to_level_is_monotone_in_service_level() -> None:
    lo = order_up_to(100.0, 20.0, 0.80)
    hi = order_up_to(100.0, 20.0, 0.99)
    assert hi > lo
    assert order_up_to(100.0, 0.0, 0.95) == pytest.approx(100.0)


def test_norm_ppf_matches_known_quantiles() -> None:
    assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-6)
    assert _norm_ppf(0.975) == pytest.approx(1.96, abs=1e-2)
    assert _norm_ppf(0.025) == pytest.approx(-1.96, abs=1e-2)


def test_expected_short_is_zero_above_the_mean_and_positive_below_it() -> None:
    assert expected_short(100.0, 10.0, 1000.0) == pytest.approx(0.0, abs=1e-6)
    assert expected_short(100.0, 10.0, 90.0) > 1.0


def test_missing_quantile_columns_fall_back_instead_of_ordering_zero() -> None:
    """A NaN dispersion must not become a zero order: that is a strawman generator."""
    rows = pd.DataFrame({"series_id": ["a", "b"], "ds": ["2024-06-01", "2024-06-01"], "yhat": [50.0, 80.0]})
    lines = plan_replenishment(rows, costs=CostModel())
    assert all(math.isfinite(lbl.order_qty) and lbl.order_qty > 0 for lbl in lines)
    assert {lbl.dispersion_source for lbl in lines} == {"cv_fallback"}


def test_upper_quantile_sets_the_level_when_present() -> None:
    rows = pd.DataFrame(
        {
            "series_id": ["a", "a2"],
            "ds": ["2024-06-01", "2024-06-01"],
            "yhat": [50.0, 50.0],
            "q90": [55.0, 55.0],
            "q95": [60.0, 90.0],
        }
    )
    tight, loose = plan_replenishment(rows, costs=CostModel())
    assert tight.dispersion_source == "quantile"
    assert loose.order_up_to > tight.order_up_to, "a wider predictive tail must buy more stock"


def test_on_hand_reduces_the_order_but_not_the_target_level() -> None:
    rows = pd.DataFrame({"series_id": ["a"], "ds": ["2024-06-01"], "yhat": [50.0], "q95": [70.0]})
    gross = plan_replenishment(rows, costs=CostModel())[0]
    net = plan_replenishment(rows, on_hand=pd.DataFrame({"series_id": ["a"], "on_hand": [15.0]}), costs=CostModel())[0]
    assert net.order_up_to == pytest.approx(gross.order_up_to)
    assert net.order_qty == pytest.approx(gross.order_qty - 15.0)


def test_stockout_target_and_lead_time_do_not_scale_as_money() -> None:
    """CostModel.scaled multiplies monetary fields only; policy knobs stay put."""
    c = CostModel(lead_time_days=3, stockout_target=0.05)
    s = c.scaled(1.3)
    assert s.lead_time_days == 3 and s.stockout_target == 0.05
    assert s.courier_cost_per_minute == pytest.approx(c.courier_cost_per_minute * 1.3)


def test_baseline_policy_orders_a_fixed_uplift_of_the_trailing_mean() -> None:
    assert baseline_order(100.0, 0.20) == pytest.approx(120.0)
    assert baseline_order(0.0, 0.20) == pytest.approx(0.0)
