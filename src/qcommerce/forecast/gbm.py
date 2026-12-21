"""Global gradient-boosted forecaster (LightGBM, scikit-learn fallback).

Strategy: one global model per quantile level, fitted across all series on
origin-safe lag/rolling/calendar features. ``predict_frame`` scores whichever dates
the frame it is given carries, so the issued path comes from the caller
(:func:`qcommerce.forecast.backtest._issue_frame`): the last pre-origin row per
series, replicated over the horizon. ``horizon_step`` is carried through the frame
for the direct multi-horizon training the deep model implements; the tree model
does not train on it yet, so its forecast path is flat rather than decaying.

Why this is the workhorse: it trains in minutes on CPU, needs no GPU budget, and
is the strongest published-class performer on daily retail panels with engineered
lags. The deep model exists to challenge it, not to replace it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb

    _HAS_LGB = True
except ImportError:  # pragma: no cover
    _HAS_LGB = False


def _sklearn_fallback():
    """Resolve the scikit-learn quantile booster lazily.

    Deferred so the API/Lambda image imports this module with neither lightgbm nor
    scikit-learn installed; only :meth:`GBMForecaster.fit` actually needs one of them.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("install lightgbm (default) or scikit-learn (fallback) for GBMForecaster") from exc
    return HistGradientBoostingRegressor

QUANTILES_DEFAULT = (0.5, 0.9, 0.95)
MIN_TRAIN_ROWS = 500


@dataclass
class GBMForecaster:
    """Fits ``len(quantiles)`` models. Keys of ``models`` are quantile levels.

    Implement when extending:
      * grouped time-series CV inside the training window (never across an
        origin) if you want early stopping instead of a fixed ``n_estimators``;
      * monotone constraints on promo/lag features once error analysis shows
        implausible partial dependence;
      * a log1p target transform for heavy-tailed families (invert in predict).
    """

    quantiles: tuple[float, ...] = QUANTILES_DEFAULT
    n_estimators: int = 400
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_data_in_leaf: int = 40
    seed: int = 7
    feature_names: list[str] = field(default_factory=list)
    models: dict[float, object] = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, target: str = "y") -> GBMForecaster:
        """``train`` must already be origin-truncated by ``features.build_features``.

        Drops rows with missing lag/rolling values (series younger than the
        longest window) instead of imputing, so short histories fall back to the
        naive model rather than a silently biased one.

        Panel metadata reaches ``train`` as object dtype (``store_id``, ``city``,
        ``region``, ``family``), so only numeric columns become features: no
        encoding is applied here and a covariate has to be numeric to count.
        """
        feats = [
            c
            for c in train.columns
            if c not in {target, "series_id", "ds", "y_last"} and pd.api.types.is_numeric_dtype(train[c])
        ]
        self.feature_names = feats
        self.models = {}
        for q in self.quantiles:
            sub = train.dropna(subset=[target, *feats])
            if len(sub) < MIN_TRAIN_ROWS:
                raise ValueError(f"only {len(sub)} usable rows for quantile {q}; widen the training window")
            X, y = sub[feats].to_numpy(dtype=np.float64), sub[target].to_numpy(dtype=np.float64)
            if _HAS_LGB:
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=q,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    num_leaves=self.num_leaves,
                    min_data_in_leaf=self.min_data_in_leaf,
                    random_state=self.seed,
                    n_jobs=2,  # capped: the batch container is limited to 2 vCPU
                    verbose=-1,
                )
            else:  # pragma: no cover - exercised only without lightgbm
                HGB = _sklearn_fallback()
                model = HGB(
                    loss="quantile",
                    quantile=q,
                    max_iter=self.n_estimators,
                    learning_rate=self.learning_rate,
                    max_leaf_nodes=self.num_leaves,
                    min_samples_leaf=self.min_data_in_leaf,
                    random_state=self.seed,
                )
            model.fit(X, y)
            self.models[q] = model
        return self

    # -------------------------------------------------------------- predict
    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Long output: ``series_id, ds, horizon_step, quantile, value``."""
        missing = [c for c in self.feature_names if c not in frame.columns]
        if missing:
            raise ValueError(f"prediction frame is missing features: {missing[:5]}")
        X = frame[self.feature_names].fillna(0.0).to_numpy(dtype=np.float64)
        out = frame[[c for c in ("series_id", "ds", "horizon_step") if c in frame.columns]].copy()
        for q, model in self.models.items():
            out[f"q_{q}"] = np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)
        return out.reset_index(drop=True)

    def predict_quantile(self, frame: pd.DataFrame, q: float) -> np.ndarray:
        if q not in self.models:
            raise KeyError(f"quantile {q} was not fitted; fitted={sorted(self.models)}")
        X = frame[self.feature_names].fillna(0.0).to_numpy(dtype=np.float64)
        return np.clip(np.asarray(self.models[q].predict(X), dtype=float), 0.0, None)

    # ----------------------------------------------------------------- misc
    def feature_importance(self, q: float = 0.5, top: int = 20) -> pd.Series:
        """Error-analysis input: which lags actually carry the signal."""
        model = self.models.get(q)
        if model is None or not hasattr(model, "feature_importances_"):
            return pd.Series(dtype=float)
        imp = np.asarray(model.feature_importances_, dtype=float)  # type: ignore[attr-defined]
        return pd.Series(imp, index=self.feature_names).sort_values(ascending=False).head(top)

    @property
    def backend(self) -> str:
        return "lightgbm" if _HAS_LGB else "sklearn_hgb"
