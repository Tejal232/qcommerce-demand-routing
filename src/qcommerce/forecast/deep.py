"""Deep sequence forecaster (PyTorch, CPU).

A compact GRU encoder with learned series embeddings and a *direct* multi-horizon
quantile head. This stands in for Temporal Fusion Transformer / DeepAR: same
contract (shared cross-series representation, 14-step output, quantile loss),
without the dependency weight of a full TFT implementation.

Documented decision: if this does not beat :mod:`qcommerce.forecast.gbm` on MASE,
the finding is the comparison, not a model swap. Report both.

References for the ideas implemented here (titles/authors only, confirm the
identifier before citing in a write-up): Lim et al., "Temporal Fusion
Transformers", ICLR 2021; Salinas et al., "DeepAR: Probabilistic Forecasting with
Autoregressive Recurrent Networks", International Journal of Forecasting 2020;
Oreshkin et al., "N-BEATS", ICLR 2020.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch import Tensor, nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - the API/Lambda image ships without torch
    _HAS_TORCH = False

    class _Missing:  # placeholder so type hints and imports still resolve
        def __init__(self, *a: object, **k: object) -> None:
            raise RuntimeError("torch is not installed in this image; use forecast.gbm")

    nn = _Missing  # type: ignore[assignment]
    Tensor = object  # type: ignore[misc]

QUANTILES_DEFAULT = (0.5, 0.9, 0.95)


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for qcommerce.forecast.deep (pip install '.[deep]')")


if _HAS_TORCH:

    class QuantileGRU(nn.Module):
        """Encoder over the lookback window, decoder-free direct horizon output.

        Args:
            n_series: cardinality of the series embedding table.
            n_static: width of the static covariate block (store size, region one-hot).
            n_dynamic: width of the per-step known-future covariate block.
            horizon: forecast steps produced per forward pass.
            levels: quantile levels; the head emits ``len(levels) * horizon`` values.

        Shape contract: ``x`` is ``(B, lookback, 1 + n_dynamic)`` with channel 0 the
        normalised target, ``static`` is ``(B, n_static)``, ``series_idx`` is ``(B,)``.
        Output is ``(B, horizon, len(levels))`` and is already monotone in the
        quantile dimension (see ``_monotone`` -- a non-monotone quantile set is an
        invalid predictive distribution and breaks the newsvendor inversion).
        """

        def __init__(
            self,
            n_series: int,
            n_static: int,
            n_dynamic: int,
            horizon: int,
            levels: tuple[float, ...] = QUANTILES_DEFAULT,
            hidden: int = 64,
            embed_dim: int = 8,
            layers: int = 2,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            _require_torch()
            self.levels = levels
            self.horizon = horizon
            self.embedding = nn.Embedding(n_series, embed_dim)
            self.encoder = nn.GRU(1 + n_dynamic, hidden, num_layers=layers, batch_first=True, dropout=dropout)
            self.head = nn.Sequential(
                nn.Linear(hidden + embed_dim + n_static, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, horizon * len(levels)),
            )

        def forward(self, x: Tensor, static: Tensor, series_idx: Tensor) -> Tensor:
            h, _ = self.encoder(x)
            ctx = torch.cat([h[:, -1, :], self.embedding(series_idx), static], dim=-1)
            out = self.head(ctx).view(-1, self.horizon, len(self.levels))
            return self._monotone(out)

        @staticmethod
        def _monotone(out: Tensor) -> Tensor:
            """Cumulative positive increments enforce q0.5 <= q0.9 <= q0.95."""
            base = out[..., :1]
            steps = torch.cumsum(torch.nn.functional.softplus(out[..., 1:]), dim=-1)
            return torch.cat([base, base + steps], dim=-1)


@dataclass
class DeepTrainer:
    """Training loop spec. Implement in week 2 only if the GBM path is green.

    Required behaviour, in this order:
      1. ``fit``: normalise targets per series (log1p or stationarity-aware
         differencing; document which), build ``(B, lookback, C)`` windows with a
         NumPy stride trick, train with quantile (pinball) loss summed over levels,
         early-stop on a *validation origin* that ends before the first test origin.
      2. ``predict``: return the ``(B, horizon, Q)`` tensor de-normalised to units.
      3. ``to_artifact`` / ``from_artifact``: state dict plus the scaler and the
         series vocabulary, so inference cannot silently mis-index embeddings.
      4. Determinism: seed torch and numpy from ``Settings.seed``; record the torch
         version in the artifact so a reported number can be reproduced.

    Constraints that are non-negotiable for this project:
      * CPU tensors only -- the budget is $0 and the batch box has 2 vCPU. If a run
        exceeds local capacity, use Kaggle's free notebook GPU quota and record the
        runtime and quota used, or reduce the architecture; do not add an AWS GPU.
      * The lookback window may not cross the forecast origin.
    """

    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    patience: int = 5
    lookback: int = 56
    levels: tuple[float, ...] = QUANTILES_DEFAULT
    model: object | None = None
    scaler: dict[str, float] | None = None
    vocabulary: dict[str, int] | None = None

    def build_model(self, n_series: int, n_static: int, n_dynamic: int, horizon: int) -> object:
        _require_torch()
        assert nn is not None
        self.model = QuantileGRU(
            n_series=n_series,
            n_static=n_static,
            n_dynamic=n_dynamic,
            horizon=horizon,
            levels=self.levels,
        )
        return self.model

    def fit(self, windows: object, targets: object, **_: object) -> DeepTrainer:
        """Train on origin-truncated windows. Raises until implemented (week 2)."""
        _require_torch()
        raise NotImplementedError(
            "Implement the pinball-loss training loop described in this class docstring. "
            "Acceptance: beats seasonal naive on MASE for >= 60% of series, and passes "
            "test_deep_quantile_monotonicity."
        )

    def predict(self, windows: object) -> np.ndarray:
        """Return array of shape ``(n_series, horizon, n_levels)``."""
        _require_torch()
        raise NotImplementedError("Implement inference plus de-normalisation via self.scaler.")

    def to_artifact(self, path: object) -> None:
        """Persist state_dict + scaler + vocabulary + torch version to ``path``."""
        _require_torch()
        raise NotImplementedError("Implement with torch.save on a dict; path is out/models/deep.pt")
