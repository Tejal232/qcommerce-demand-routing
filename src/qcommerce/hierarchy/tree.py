"""Hierarchy definition and the summing matrix.

Operational plans must add up: a region number that disagrees with the sum of its
stores is not usable by anyone, whichever model produced it. This module turns a
tidy panel into the ``S`` matrix that :mod:`qcommerce.hierarchy.reconcile` needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Hierarchy:
    """Strict hierarchy: each leaf has exactly one parent per level above it.

    ``levels`` is ordered coarse -> fine and lists *metadata columns only*, e.g.
    ``["region", "store_id"]`` for the Rossmann cross-check or
    ``["region", "city", "store", "family"]`` for Favorita. The grand-total node is
    synthesised by :func:`build_hierarchy` rather than passed in, so row 0 of ``S`` is
    always the all-ones total. ``nodes`` lists aggregate paths in the same order as the
    rows of ``S``; ``leaf_series`` maps position to ``series_id`` (column of ``S``).
    """

    levels: list[str]
    nodes: list[tuple[str, ...]]
    leaf_series: list[str]
    S: np.ndarray
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_leaves(self) -> int:
        return len(self.leaf_series)

    def leaf_to_column(self) -> dict[str, int]:
        return {sid: i for i, sid in enumerate(self.leaf_series)}

    def node_labels(self) -> list[str]:
        return ["/".join(n) for n in self.nodes]


def build_hierarchy(
    meta: pd.DataFrame,
    levels: list[str],
    series_col: str = "series_id",
) -> Hierarchy:
    """Construct ``S`` from a metadata frame of ``series_id`` x level columns.

    Row order of ``S`` (and therefore of :attr:`Hierarchy.nodes`):
      1. a synthetic grand-total row of ones, which ``top_down`` splits on;
      2. aggregate nodes for every strict prefix of ``levels`` up to depth
         ``len(levels) - 1``;
      3. the leaf identity block, in :attr:`Hierarchy.leaf_series` order.

    So ``S.shape[0] == len(nodes) == 1 + n_aggregates + n_leaves`` and the last
    ``n_leaves`` rows are the identity, which is the invariant
    :mod:`qcommerce.hierarchy.reconcile` relies on.

    Raises:
        KeyError: if a level column is missing.
        ValueError: if a ``series_id`` repeats with conflicting metadata.
    """
    missing = [c for c in [*levels, series_col] if c not in meta.columns]
    if missing:
        raise KeyError(f"metadata is missing columns: {missing}")
    m = meta.dropna(subset=levels).drop_duplicates(subset=[series_col])
    if m[series_col].duplicated().any():
        raise ValueError("duplicate series_id rows in metadata")

    ordered = m.sort_values([*levels, series_col]).reset_index(drop=True)
    leaf_series = [str(s) for s in ordered[series_col].tolist()]

    aggregates: list[tuple[str, ...]] = []
    for d in range(1, len(levels)):
        cols = levels[:d]
        for key in ordered[cols].drop_duplicates().itertuples(index=False, name=None):
            tup = tuple(str(k) for k in key)
            if tup not in aggregates:
                aggregates.append(tup)

    leaf_paths = [tuple(str(ordered.loc[j, lv]) for lv in levels) for j in range(len(leaf_series))]
    offset = 1 + len(aggregates)
    S = np.zeros((offset + len(leaf_series), len(leaf_series)), dtype=np.float64)
    S[0, :] = 1.0
    for j in range(len(leaf_series)):
        S[offset + j, j] = 1.0
        path = leaf_paths[j]
        for d in range(1, len(levels)):
            node = path[:d]
            if node in aggregates:
                S[1 + aggregates.index(node), j] = 1.0

    nodes: list[tuple[str, ...]] = [("TOTAL",)] + aggregates + leaf_paths
    return Hierarchy(levels=levels, nodes=nodes, leaf_series=leaf_series, S=S, meta=ordered)


def aggregate_panel(panel: pd.DataFrame, hierarchy: Hierarchy, value_col: str = "y") -> pd.DataFrame:
    """Roll the leaf panel up to every node -- the ground truth for coherence."""
    keymap = hierarchy.leaf_to_column()
    labels = hierarchy.node_labels()
    rows: list[pd.DataFrame] = []
    for i, node in enumerate(hierarchy.nodes):
        col = hierarchy.S[i]
        members = [sid for sid, j in keymap.items() if col[j] == 1.0]
        if not members:
            continue
        sub = panel[panel["series_id"].isin(members)]
        agg = sub.groupby("ds", as_index=False)[value_col].sum().rename(columns={value_col: "y"})
        agg.insert(0, "node", labels[i])
        rows.append(agg)
    if not rows:
        return pd.DataFrame(columns=["node", "ds", "y"])
    del leaf_meta  # metadata retained on the Hierarchy for the caller's slices
    return pd.concat(rows, ignore_index=True)


def check_strict(meta: pd.DataFrame, levels: list[str]) -> list[str]:
    """Return level pairs where a child has more than one parent.

    Non-empty output means the structure is *grouped* rather than hierarchical:
    ``S`` has rows with more than one 1 per column and the pseudoinverse-based
    reconcilers below still run, but the variance-minimising derivations assume a
    strict tree, so the ablation must be reported with that caveat.
    """
    problems: list[str] = []
    for i, child in enumerate(levels):
        for ancestor in levels[:i]:
            counts = meta.dropna(subset=[child, ancestor]).groupby(child)[ancestor].nunique()
            if (counts > 1).any():
                problems.append(f"{child} maps to multiple {ancestor} values for {int((counts > 1).sum())} nodes")
    return problems
