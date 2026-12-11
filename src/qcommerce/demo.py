"""Synthetic fixture data. NEVER a source of published numbers.

Purpose: let CI, a fresh clone, and the ``--demo`` CLI path exercise the whole pipeline
without a dataset download or any cloud call. Anything written from this module is tagged
``smoke_run`` so it cannot be mistaken for a result. Real evaluation reads
``data/processed/panel.parquet`` built from the public datasets named in the README.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

DEMO_PROVENANCE = "synthetic; not a published number"


def demo_panel(n_nodes: int = 40, days: int = 420, seed: int = 7, start: date = date(2024, 1, 1)) -> pd.DataFrame:
    """Weekly-seasonal, trending panel with per-node amplitude and noise.

    Columns match the contract in docs/architecture.md: ``series_id, ds, y`` plus the
    hierarchy metadata ``store_id, city, region, family``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    rows: list[dict] = []
    for i in range(n_nodes):
        base = float(rng.uniform(20, 400))
        trend = float(rng.uniform(-0.2, 0.6))
        amp = base * float(rng.uniform(0.05, 0.35))
        shape = rng.uniform(0.8, 1.2, 7)
        for k, d in enumerate(dates):
            y = base + trend * k + amp * shape[d.day_of_week] + rng.normal(0, base * 0.08)
            rows.append(
                {
                    "series_id": f"demo:S{i:03d}",
                    "ds": d,
                    "y": max(0.0, round(float(y), 1)),
                    "store_id": f"S{i:03d}",
                    "city": f"C{i % 5}",
                    "region": f"R{i % 2}",
                    "family": "ALL",
                    "is_missing": False,
                }
            )
    return pd.DataFrame(rows)


def demo_coords(nodes: list[str], seed: int = 7, box_km: float = 8.0) -> pd.DataFrame:
    """Deterministic synthetic node positions for the dispatch arm.

    Flagged as synthetic geography in the report: minutes-per-stop derived from these
    coordinates is a solver-behaviour check, not a claim about any real city.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"node": nodes, "x": rng.uniform(-box_km, box_km, len(nodes)), "y": rng.uniform(-box_km, box_km, len(nodes))})


def demo_solomon_instance(name: str = "DEMO19", n_customers: int = 19, seed: int = 7) -> str:
    """A tiny instance in Solomon text format, for parser and feasibility tests."""
    rng = np.random.default_rng(seed)
    lines = [name, "", "VEHICLE", "NUMBER     CAPACITY", "     8           30", "", "CUSTOMER", "",
             "CUST_NO. XCOORD. YCOORD. DEMAND READY_TIME DUE_TIME SERVICE_TIME", "0 0.00 0.00 0 0 1000 0"]
    for i in range(1, n_customers + 1):
        ready = int(rng.integers(0, 300))
        due = ready + int(rng.integers(200, 700))
        lines.append(f"{i} {rng.uniform(-5,5):.2f} {rng.uniform(-5,5):.2f} 6 {ready} {due} 4")
    return "\n".join(lines) + "\n"
