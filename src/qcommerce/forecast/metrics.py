"""Forecast accuracy: pure numpy, zero model imports.

Keeping this module dependency-free means the evaluation harness can score a
CSV of predictions long after the training environment is gone, which is what
makes the numbers re-checkable by a reader.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _as_1d(x: Array | list[float]) -> Array:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def wape(y_true: Array | list[float], y_pred: Array | list[float]) -> float:
    """Weighted absolute percentage error: sum|e| / sum|y|.

    The operations-readable metric: volume-weighted, so a miss on a fast mover
    costs more than a miss on the long tail. Undefined (0.0) when total demand
    is zero; callers should exclude such series rather than average in a fake 0.
    """
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    denom = np.abs(yt).sum()
    if denom == 0:
        return 0.0
    return float(np.abs(yt - yp).sum() / denom)


def mase(
    y_true: Array | list[float],
    y_pred: Array | list[float],
    y_train: Array | list[float],
    seasonal_period: int = 7,
) -> float:
    """Mean absolute scaled error. Naive seasonal baseline scores exactly 1.0.

    ``y_train`` is the in-sample series *strictly before the origin*: passing a
    window that includes any evaluation point is leakage and invalidates the
    scale term. Denominator uses one-step seasonal-naive errors.
    """
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    tr = _as_1d(y_train)
    if seasonal_period <= 0 or tr.size <= seasonal_period:
        raise ValueError("need more training history than the seasonal period")
    denom = np.abs(tr[seasonal_period:] - tr[:-seasonal_period]).mean()
    if denom == 0:
        # Flat history: scaling is undefined. Return MAE and let the caller
        # exclude the series from the aggregate (documented in the report).
        return float(np.abs(yt - yp).mean())
    return float(np.abs(yt - yp).mean() / denom)


def rmsse(
    y_true: Array | list[float],
    y_pred: Array | list[float],
    y_train: Array | list[float],
    seasonal_period: int = 7,
) -> float:
    """Root mean squared scaled error, the square-root analogue of MASE."""
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    tr = _as_1d(y_train)
    denom = np.mean((tr[seasonal_period:] - tr[:-seasonal_period]) ** 2)
    if denom == 0:
        return float(np.sqrt(np.mean((yt - yp) ** 2)))
    return float(np.sqrt(np.mean((yt - yp) ** 2) / denom))


def pinball_loss(y_true: Array | list[float], y_pred: Array | list[float], q: float) -> float:
    """Quantile (pinball) loss at level ``q``.

    The inventory policy consumes quantiles directly, so this is the loss that
    actually matters for stock decisions -- more so than point error.
    """
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    yt, yp = _as_1d(y_true), _as_1d(y_pred)
    diff = yt - yp
    return float(np.maximum(q * diff, (q - 1.0) * diff).mean())


def interval_coverage(lower: Array | list[float], upper: Array | list[float], y_true: Array | list[float]) -> float:
    """Fraction of realised values inside [lower, upper].

    Target for a nominal 90% band is roughly 85-95%. Below means the safety
    stock implied by the quantiles is optimistic; above means it is overbuying.
    """
    lo, hi, yt = _as_1d(lower), _as_1d(upper), _as_1d(y_true)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def pit_histogram(
    y_true: Array | list[float],
    quantiles: Array | list[float],
    levels: Array | list[float],
    bins: int = 10,
) -> Array:
    """Probability-integral-transform histogram for calibration checks.

    ``quantiles[i, k]`` is the forecast at ``levels[k]`` for series sample ``i``.
    A flat histogram means the predictive distribution is calibrated; a
    bottom-heavy one means the model is systematically over-forecasting.
    """
    qs = np.atleast_2d(np.asarray(quantiles, dtype=np.float64))
    lv = _as_1d(levels)
    yt = _as_1d(y_true)
    if qs.shape[1] != lv.size:
        raise ValueError("levels must match the number of quantile columns")
    u = np.array([np.interp(yt[i], qs[i], lv) for i in range(yt.size)])
    hist, _ = np.histogram(u, bins=bins, range=(0.0, 1.0))
    return hist.astype(np.float64) / max(yt.size, 1)


def summarise(
    y_true: Array | list[float],
    y_pred: Array | list[float],
    y_train: Array | list[float],
    seasonal_period: int = 7,
) -> dict[str, float]:
    """One-call accuracy block used by the backtest driver and the API."""
    return {
        "wape": wape(y_true, y_pred),
        "mase": mase(y_true, y_pred, y_train, seasonal_period),
        "rmsse": rmsse(y_true, y_pred, y_train, seasonal_period),
        "mae": float(np.abs(_as_1d(y_true) - _as_1d(y_pred)).mean()),
        "bias": float((_as_1d(y_pred) - _as_1d(y_true)).mean()),
        "n": float(_as_1d(y_true).size),
    }
