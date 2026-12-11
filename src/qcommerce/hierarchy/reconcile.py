"""Hierarchical forecast reconciliation.

All reconcilers take the base (uncoordinated) forecasts for every node and return
forecasts that are *coherent by construction*: the aggregate equals the sum of its
children. Reference family: Hyndman, Ahmed & Athanasopoulos (2011) for optimal
reconstruction; Wickramasuriya, Athanasopoulos & Hyndman (2015) for trace
minimisation. Both are implemented here in their matrix form on ``S``.

The project's honest position: reconciliation is usually neutral-to-slightly-positive
for point accuracy on retail panels. It is included because a plan that does not add
up is not shippable, and the ablation arm ``A_no_reconcile`` measures whether that
guarantee costs or buys accuracy in *this* data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
EPS = 1e-9


def _leaf_slice(S: Array) -> tuple[slice, Array]:
    n = S.shape[1]
    return slice(S.shape[0] - n, S.shape[0]), S[-n:, :]


def bottom_up(S: Array, y_hat: Array) -> Array:
    """Ignore upper-level base forecasts; rebuild them from the leaves.

    ``y_hat`` is ``(m,)`` or ``(h, m)`` with node order matching the rows of ``S``.
    """
    leaf, _ = _leaf_slice(S)
    return S @ y_hat[leaf]


def top_down(S: Array, y_hat: Array, share: Array | None = None) -> Array:
    """Distribute the grand-total forecast down the tree using structural shares.

    ``share`` is the ``(m, n)`` leaf-membership matrix normalised per node; when
    omitted it is derived from ``S``. The result is coherent (aggregates rebuild from
    leaves) but only as good as the apportionment weights, which is exactly why the
    historical-informed variant belongs in the ablation rather than in the defaults.
    """
    y = np.asarray(y_hat, dtype=float)
    flat = y.ndim == 1
    Y = y.reshape(1, -1) if flat else y
    if share is None:
        share = S / np.clip(S.sum(axis=1, keepdims=True), EPS, None)
    w = share[0] / max(float(share[0].sum()), EPS)
    total = Y[:, 0][:, None]
    leaves = total * w[None, :]
    out = leaves @ S.T
    return out[0] if flat else out


def top_down_proportional(S: Array, y_hat: Array, leaf_history: Array) -> Array:
    """Same as :func:`top_down` but weighted by realised leaf volumes.

    ``leaf_history`` is ``(k, n)`` history used only through its column means; it must
    come from data strictly before the forecast origin.
    """
    means = np.abs(np.asarray(leaf_history, dtype=float)).mean(axis=0)
    share = S * (means / max(means.sum(), EPS))[None, :]
    return top_down(S, y_hat, share)


def ols_reconcile(S: Array, y_hat: Array) -> Array:
    """Optimal reconstruction (Hyndman et al. 2011): unweighted least squares.

    ``P = (S'S)^-1 S'`` then ``y_tilde = S P y_hat``. This is the min-variance
    reconciler when base-forecast errors are homoscedastic and uncorrelated, and it
    is the correct ablation comparator for MinTrace.
    """
    St = S.T
    G = St @ S + EPS * np.eye(S.shape[1])
    P = np.linalg.solve(G, St)
    return S @ (P @ y_hat)


def min_trace(S: Array, y_hat: Array, W: Array | None = None) -> Array:
    """Trace-minimising reconciliation.

    ``W`` is the covariance of base-forecast *errors*. With ``W = I`` this reduces to
    :func:`ols_reconcile`. The production path passes a diagonal of per-node residual
    variances (cheap, stable, and the usual starting point on panels of a few hundred
    nodes); the full dense covariance is a stretch goal because inverting a noisy
    ``m x m`` matrix with limited history degrades rather than improves.

    ``P = (S' W^-1 S)^-1 S' W^-1``; ``y_tilde = S P y_hat``.
    """
    n = S.shape[1]
    if W is None:
        return ols_reconcile(S, y_hat)
    if W.ndim == 1:
        winv = 1.0 / np.clip(W, EPS, None)
        StW = S.T * winv[None, :]  # (n, m) weighted column-wise by inverse variance
        G = StW @ S + EPS * np.eye(n)
    else:
        Winv = np.linalg.inv(W + EPS * np.eye(W.shape[0]))
        StW = S.T @ Winv
        G = StW @ S + EPS * np.eye(n)
    P = np.linalg.solve(G, StW)
    return S @ (P @ y_hat)


def incoherence(S: Array, y_hat: Array) -> float:
    """Max absolute disagreement between any node and the sum of its children.

    Must be exactly 0 after reconciliation; reported anyway, because a nonzero value
    after the reconciler runs means a node-ordering bug, not noise.
    """
    y = np.asarray(y_hat, dtype=float).reshape(-1)
    leaf, _ = _leaf_slice(S)
    rebuilt = S @ y[leaf]
    return float(np.max(np.abs(rebuilt - y[: S.shape[0]])))


RECONCILERS = {
    "none": lambda S, y, **_: np.asarray(y, dtype=float),
    "bottom_up": bottom_up,
    "top_down": top_down,
    "ols": ols_reconcile,
    "min_trace": min_trace,
}


def reconcile_frame(
    forecasts: "object",
    S: Array,
    leaf_col_of_series: dict[str, int],
    reconciler: str = "min_trace",
    residual_var: Array | None = None,
    node_labels: list[str] | None = None,
    clip_negative: bool = True,
) -> "object":
    """Apply a reconciler to a long forecast frame, one vector per origin (and quantile).

    Args:
        forecasts: rows with ``origin``, ``series_id``, ``yhat``. An optional ``level``
            column marks rows that are base forecasts issued directly at an aggregate;
            they are matched to ``S`` rows through ``node_labels``. Without them the
            aggregate vector is built bottom-up, which makes OLS/MinTrace mathematically
            equal to bottom-up, and the frame records that in ``fallback`` so a report
            cannot claim a reconciliation it did not run.
        leaf_col_of_series: ``series_id`` -> column index of ``S`` (not row index).
        node_labels: row labels of ``S`` in order, from ``Hierarchy.node_labels()``.
        residual_var: diagonal error variances per node for ``min_trace``.
        clip_negative: explicit, logged clip. Silent negative demand is the bug an
            operator finds first, so clipping is a reported event, never free.

    Write both ``yhat_raw`` and ``yhat_reconciled`` to
    ``data/processed/forecasts.parquet`` so the ``A_no_reconcile`` ablation is re-scored
    without refitting anything. Reconcile each quantile independently; reconciling the
    median and reusing the spread destroys calibration.
    """
    import pandas as pd

    fc = pd.DataFrame(forecasts)  # type: ignore[call-arg]
    needed = {"origin", "series_id", "yhat"}
    if not needed.issubset(fc.columns):
        raise ValueError(f"forecast frame needs at least: {sorted(needed)}")
    if reconciler not in RECONCILERS:
        raise KeyError(f"unknown reconciler {reconciler!r}; have {sorted(RECONCILERS)}")
    fn = RECONCILERS[reconciler]
    keys = ["origin", "quantile"] if "quantile" in fc.columns else ["origin"]
    m, n_leaves = S.shape[0], S.shape[1]
    leaf_offset = m - n_leaves
    label_row = {lab: i for i, lab in enumerate(node_labels)} if node_labels else {}
    has_level = "level" in fc.columns

    out: list[pd.DataFrame] = []
    for _, grp in fc.groupby(keys, sort=False):
        vec = np.zeros(m)
        filled = np.zeros(n_leaves, dtype=bool)
        agg_issued = False
        for row in grp.itertuples(index=False):
            sid = str(row.series_id)
            lvl = str(getattr(row, "level", "leaf")) if has_level else "leaf"
            if lvl != "leaf" and sid in label_row:
                vec[label_row[sid]] = float(row.yhat)
                agg_issued = True
            elif sid in leaf_col_of_series:
                vec[leaf_offset + leaf_col_of_series[sid]] = float(row.yhat)
                filled[leaf_col_of_series[sid]] = True

        fallback = ""
        if not filled.all():
            rec, fallback = bottom_up(S, vec), "missing_leaves_bottom_up"
        elif not agg_issued and reconciler in ("ols", "min_trace", "top_down"):
            rec, fallback = bottom_up(S, vec), "leaf_only_bottom_up"
        else:
            rec = fn(S, vec, W=residual_var) if reconciler == "min_trace" else fn(S, vec)
        if clip_negative and np.any(rec < 0):
            rec = np.clip(rec, 0, None)
            fallback = (fallback + "+clipped").lstrip("+")

        g = grp[grp["series_id"].isin(leaf_col_of_series)].copy()
        g["yhat_reconciled"] = [rec[leaf_offset + leaf_col_of_series[str(s)]] for s in g["series_id"]]
        g["yhat_raw"] = g["yhat"]
        g["reconciler"] = reconciler
        g["fallback"] = fallback
        out.append(g)
    if not out:
        return fc.assign(yhat_reconciled=fc["yhat"], yhat_raw=fc["yhat"], reconciler=reconciler, fallback="empty")
    return pd.concat(out, ignore_index=True)
