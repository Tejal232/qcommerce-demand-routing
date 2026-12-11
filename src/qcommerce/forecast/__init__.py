"""Forecasting subpackage.

Model zoo with a common contract: given an origin-truncated panel, emit a long
frame of ``series_id, ds, yhat`` (plus ``q_*`` columns for probabilistic models).
Nothing in here knows about money -- that is ``qcommerce.savings``.
"""

from qcommerce.forecast import features, metrics, naive
from qcommerce.forecast.backtest import BacktestResult, run_backtest, slice_analysis
from qcommerce.forecast.gbm import GBMForecaster

__all__ = [
    "BacktestResult",
    "GBMForecaster",
    "features",
    "metrics",
    "naive",
    "run_backtest",
    "slice_analysis",
]
