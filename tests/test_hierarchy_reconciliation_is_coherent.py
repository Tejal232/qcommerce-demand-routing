"""Hierarchical structure: the summing matrix and coherence after reconciliation."""

from __future__ import annotations

import numpy as np
import pytest

from qcommerce.hierarchy import (
    bottom_up,
    build_hierarchy,
    check_strict,
    incoherence,
    min_trace,
    ols_reconcile,
    reconcile_frame,
    top_down,
)


def test_summing_matrix_has_a_total_row_of_ones_and_a_leaf_identity_block(small_meta) -> None:
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    assert h.S.shape[0] == len(h.nodes)
    assert h.S[0].tolist() == [1.0] * h.n_leaves, "row 0 must be the grand total"
    n = h.n_leaves
    np.testing.assert_array_equal(h.S[-n:, :], np.eye(n))


def test_bottom_up_aggregates_equal_the_sum_of_their_leaves(small_meta) -> None:
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    y = np.array([1.0] * (h.n_nodes - 4) + [10.0, 20.0, 30.0, 40.0])
    rec = bottom_up(h.S, y)
    assert rec[-4:].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert rec[0] == 100.0  # TOTAL
    assert rec[1] == 30.0 and rec[2] == 70.0  # R1 = a+b, R2 = c+d


@pytest.mark.parametrize("fn", [bottom_up, ols_reconcile, min_trace, top_down])
def test_every_reconciler_makes_the_forecast_vector_coherent(small_meta, fn) -> None:
    """Incoherence after reconciliation must be numerically zero, not merely small."""
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    rng = np.random.default_rng(0)
    y = rng.uniform(1, 50, h.n_nodes)
    out = fn(h.S, y) if fn is not min_trace else min_trace(h.S, y, W=np.ones(h.n_nodes))
    assert incoherence(h.S, out) == pytest.approx(0.0, abs=1e-9)


def test_min_trace_without_weights_equals_ols(small_meta) -> None:
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    y = np.linspace(1.0, 40.0, h.n_nodes)
    np.testing.assert_allclose(min_trace(h.S, y), ols_reconcile(h.S, y), rtol=1e-6)


def test_min_trace_with_diagonal_weights_downweights_noisy_nodes(small_meta) -> None:
    """A leaf with huge error variance should be pulled toward the aggregate signal."""
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    y = np.full(h.n_nodes, 20.0)
    y[-1] = 200.0  # noisy leaf
    W_even = np.ones(h.n_nodes)
    W_noisy = np.ones(h.n_nodes)
    W_noisy[-1] = 1e6
    even = min_trace(h.S, y, W=W_even)[-1]
    weighted = min_trace(h.S, y, W=W_noisy)[-1]
    assert weighted < even, "variance weighting must shrink an implausibly noisy leaf"


def test_check_strict_detects_a_store_under_two_cities(strict_violating_meta) -> None:
    problems = check_strict(strict_violating_meta, ["region", "city", "store_id"])
    assert problems, "a store mapped to two cities is grouped, not hierarchical"


def test_check_strict_passes_on_a_proper_tree(small_meta) -> None:
    assert check_strict(small_meta, ["region", "city", "store_id"]) == []


def test_reconcile_frame_labels_leaf_only_input_as_bottom_up(small_meta) -> None:
    """Without aggregate base forecasts the honest answer is bottom-up, and it must say so."""
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    import pandas as pd

    fc = pd.DataFrame(
        {"origin": [pd.Timestamp("2024-06-01").date()] * 4, "series_id": list("abcd"), "yhat": [10.0, 20.0, 30.0, 40.0]}
    )
    out = reconcile_frame(fc, h.S, {s: i for i, s in enumerate(h.leaf_series)}, "min_trace", node_labels=h.node_labels())
    assert set(out["fallback"]) == {"leaf_only_bottom_up"}
    assert out["yhat_reconciled"].sum() == pytest.approx(100.0)


def test_reconcile_frame_uses_issued_aggregate_forecasts(small_meta) -> None:
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    import pandas as pd

    origin = pd.Timestamp("2024-06-01").date()
    rows = [
        {"origin": origin, "series_id": s, "yhat": v, "level": "leaf"}
        for s, v in zip("abcd", [10.0, 20.0, 30.0, 40.0], strict=True)
    ] + [
        {"origin": origin, "series_id": "R1", "yhat": 100.0, "level": "region"},
        {"origin": origin, "series_id": "R2", "yhat": 100.0, "level": "region"},
        {"origin": origin, "series_id": "TOTAL", "yhat": 200.0, "level": "total"},
    ]
    out = reconcile_frame(pd.DataFrame(rows), h.S, {s: i for i, s in enumerate(h.leaf_series)}, "ols", node_labels=h.node_labels())
    assert "leaf_only_bottom_up" not in set(out["fallback"])
    # The issued aggregates dominate: leaves are lifted toward the 200 total.
    assert out["yhat_reconciled"].sum() > 100.0


def test_reconcile_frame_clips_negatives_and_records_it(small_meta) -> None:
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    import pandas as pd

    origin = pd.Timestamp("2024-06-01").date()
    rows = [{"origin": origin, "series_id": s, "yhat": v, "level": "leaf"} for s, v in zip("abcd", [5.0, 5.0, 5.0, 5.0], strict=True)]
    rows += [{"origin": origin, "series_id": "TOTAL", "yhat": -1000.0, "level": "total"}]
    out = reconcile_frame(pd.DataFrame(rows), h.S, {s: i for i, s in enumerate(h.leaf_series)}, "ols", node_labels=h.node_labels())
    assert (out["yhat_reconciled"] >= 0).all()
    assert "clipped" in out["fallback"].iloc[0]


def test_build_hierarchy_rejects_missing_level_columns(small_meta) -> None:
    with pytest.raises(KeyError):
        build_hierarchy(small_meta, levels=["region", "district"])


def test_aggregate_panel_rolls_leaf_demand_up_to_every_node(small_meta) -> None:
    """Regression: aggregate_panel referenced an undefined name and raised
    UnboundLocalError on every non-empty input, which no test exercised."""
    import pandas as pd

    from qcommerce.hierarchy import aggregate_panel

    days = list(pd.date_range("2026-01-01", periods=2))
    panel = pd.DataFrame(
        {
            "series_id": [sid for sid in "abcd" for _ in days],
            "ds": days * 4,
            "y": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        }
    )
    h = build_hierarchy(small_meta, levels=["region", "city", "store_id"])
    out = aggregate_panel(panel, h)

    assert not out.empty
    assert set(out.columns) >= {"node", "ds", "y"}
    day_one = out[out["ds"] == pd.Timestamp("2026-01-01")].set_index("node")["y"]
    assert day_one["R1"] == 3.0, "region R1 must equal a+b"
    assert day_one["R2"] == 7.0, "region R2 must equal c+d"
    root = h.node_labels()[0]
    assert day_one[root] == 10.0, "root must equal the sum of all leaves"
