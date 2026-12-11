"""Shared fixtures. Synthetic data only: no dataset download, no cloud call."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from qcommerce.demo import demo_coords, demo_panel


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    """40 nodes x 420 days, deterministic seed. Fixtures, not results."""
    df = demo_panel(n_nodes=40, days=420, seed=7)
    df["ds"] = pd.to_datetime(df["ds"])
    return df


@pytest.fixture(scope="session")
def nodes(panel: pd.DataFrame) -> list[str]:
    return sorted(panel["series_id"].unique())[:20]


@pytest.fixture(scope="session")
def eval_days(panel: pd.DataFrame) -> list[pd.Timestamp]:
    return [pd.Timestamp(d) for d in sorted(panel["ds"].unique())[-14:]]


@pytest.fixture()
def coords(nodes: list[str]) -> pd.DataFrame:
    return demo_coords(nodes, seed=7)


@pytest.fixture()
def small_meta() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["a", "b", "c", "d"],
            "region": ["R1", "R1", "R2", "R2"],
            "city": ["C1", "C2", "C3", "C4"],
            "store_id": ["a", "b", "c", "d"],
        }
    )


@pytest.fixture()
def strict_violating_meta() -> pd.DataFrame:
    """Same store appearing under two cities: grouped, not hierarchical."""
    return pd.DataFrame(
        {
            "series_id": ["a", "b"],
            "region": ["R1", "R1"],
            "city": ["C1", "C2"],
            "store_id": ["S", "S"],
        }
    )


@pytest.fixture()
def periodic_history() -> list[float]:
    """Pure weekly cycle with no noise: seasonal naive must be perfect on it."""
    return [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0] * 6


@pytest.fixture()
def origin() -> date:
    return date(2024, 6, 1)
