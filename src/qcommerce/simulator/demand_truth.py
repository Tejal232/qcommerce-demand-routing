"""Oracle demand for the simulator.

The demand truth is *realised history*, replayed identically to both arms. That is
what makes the counterfactual admissible: the world is the same, only the decisions
differ. Nothing here may peek past the day being simulated, so the access API is
day-indexed and guarded.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DayDemand:
    day: date
    node: str
    units: float
    orders: int
    # order timestamps in minutes since midnight, used by the dispatch stage
    arrival_minutes: tuple[int, ...]


class DemandOracle:
    """Read-only view over realised demand, keyed by ``(node, day)``.

    ``peek`` exists for the policy arms to consume *their own* forecast inputs;
    ``realise`` is the only way to learn what actually happened and it refuses any
    day beyond the current simulation day. The guard is the leakage defence on the
    simulator side, mirroring ``features.assert_no_future`` on the model side.
    """

    def __init__(self, panel: pd.DataFrame, node_col: str = "series_id", value_col: str = "y", seed: int = 7):
        p = panel.copy()
        p["ds"] = pd.to_datetime(p["ds"]).dt.date
        self._table: dict[tuple[date, str], float] = {
            (d, str(n)): float(v) for d, n, v in p[[ "ds", node_col, value_col]].itertuples(index=False, name=None)
        }
        self._rng = np.random.default_rng(seed)
        self.nodes = sorted({n for _, n in self._table})
        self.days = sorted({d for d, _ in self._table})

    def realise(self, day: date, node: str, current_day: date) -> DayDemand:
        """Realised units for ``node`` on ``day``. Raises if ``day > current_day``."""
        if day > current_day:
            raise PermissionError(f"oracle refusal: {day} is in the future relative to {current_day}")
        units = self._table.get((day, node), 0.0)
        return DayDemand(day=day, node=node, units=units, orders=self._orders_for(units), arrival_minutes=())

    def _orders_for(self, units: float) -> int:
        """Units to order count.

        Quick-commerce collapses several units into one order. Implement in week 4 with
        a documented basket-size assumption drawn from the dataset's transaction-to-sales
        ratio where available (Favorita ships both ``store_sales`` and ``transactions``);
        a constant basket size is acceptable if it is stated, swept, and identical across
        arms.
        """
        basket = 4.0
        return int(np.ceil(units / basket)) if units > 0 else 0

    def coordinates(self) -> pd.DataFrame:
        """``node, x, y`` for the simulated network.

        Week 3-4: real lat/lon where the dataset provides it (Favorita/Rossmann store
        locations are public in the competition data) mapped onto the pilot-city OSM
        graph; otherwise a deterministic seeded placement inside a bounding box, flagged
        in the report as synthetic geography.
        """
        raise NotImplementedError("Provide store coordinates or a seeded synthetic placement.")

    def time_windows(self, day: date, promise_minutes: int = 30) -> dict[str, tuple[int, int]]:
        """``(ready, due)`` per node for the day.

        Derived from realised arrival times when available, otherwise from the
        deterministic promise rule in ``.env``. Windows must be identical across arms;
        generating them inside a policy would let the treatment invent easier routes.
        """
        raise NotImplementedError("Week 4: derive windows from arrivals, seeded and arm-independent.")
