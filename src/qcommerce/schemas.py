"""Pydantic contracts shared by the forecast, optimisation, and savings layers.

The important thing here is :class:`Basis`. Every emitted metric and every
savings claim carries it, and the report renderer refuses to emit a number that
does not. That is how "measured" versus "simulated" survives from the docs all
the way into the API response instead of living only in the README.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Basis(StrEnum):
    """Evidence class for a number. See docs/evaluation-plan.md section 1."""

    MEASURED = "measured"                    # computed against realised outcomes
    MEASURED_BENCHMARK = "measured-benchmark"  # public instances vs published BKS
    SIMULATED = "simulated"                  # produced by the counterfactual engine
    ASSUMED = "assumed"                      # cost-model input, not an observation


class SeriesKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset: str
    store_id: str
    family_id: str = "ALL"

    def __str__(self) -> str:
        return f"{self.dataset}:{self.store_id}:{self.family_id}"


class ForecastRow(BaseModel):
    """One issued forecast. ``reconciled`` is absent until the hierarchy layer runs."""

    series: SeriesKey
    origin: date
    target_ds: date
    horizon_step: int = Field(ge=1)
    model: Literal["naive", "gbm", "deep"]
    quantile: float = Field(ge=0.0, le=1.0)
    value: float
    reconciled: float | None = None
    fallback: str | None = None


class MetricRow(BaseModel):
    series_id: str
    origin: date
    model: str
    reconciler: str = "none"
    metric: str
    value: float
    slice: dict[str, Any] = Field(default_factory=dict)


class Stop(BaseModel):
    """A delivery stop, or a depot when ``is_depot`` is set."""

    id: str
    x: float
    y: float
    demand_units: float = Field(ge=0)
    ready_min: float = Field(ge=0)
    due_min: float = Field(ge=0)
    service_min: float = Field(ge=0)
    is_depot: bool = False

    @model_validator(mode="after")
    def _window(self) -> Stop:
        if self.due_min < self.ready_min:
            raise ValueError(f"stop {self.id}: due_min < ready_min")
        return self


class Route(BaseModel):
    vehicle: str
    stop_ids: list[str]
    distance_m: float = Field(ge=0)
    duration_min: float = Field(ge=0)
    load_units: float = Field(ge=0)
    wait_min: float = Field(0.0, ge=0)
    lateness_min: float = Field(0.0, ge=0, description="must be 0 for a feasible plan")


class RoutePlan(BaseModel):
    """Output of ``optimise.vrp``. Feasibility is reported before any cost claim."""

    instance: str
    solver: Literal["ortools_vrptw", "nearest_neighbour", "cluster_then_route"]
    routes: list[Route]
    total_distance_m: float
    total_minutes: float
    completed_stops: int
    infeasible_stops: int
    solve_ms: int
    seconds_limit: float
    seed: int
    best_known: dict[str, float] | None = None

    @property
    def minutes_per_stop(self) -> float:
        return self.total_minutes / max(self.completed_stops, 1)

    @property
    def vehicles_used(self) -> int:
        return len([r for r in self.routes if r.stop_ids])


class PolicyActions(BaseModel):
    """What a policy decided on one simulated day."""

    day: date
    replenishment: dict[str, float] = Field(default_factory=dict)
    plan: RoutePlan | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class DailyOutcome(BaseModel):
    """Simulator accounting for one day under one policy."""

    day: date
    policy: str
    arm: str
    units_demanded: float
    units_served: float
    units_lost: float
    stockout_node_days: float
    holding_cost: float
    shortage_cost: float
    courier_minutes: float
    courier_cost: float
    distance_m: float
    orders: int


class ArmResult(BaseModel):
    arm: str
    days: list[DailyOutcome]

    @property
    def total_cost(self) -> float:
        return sum(d.holding_cost + d.shortage_cost + d.courier_cost for d in self.days)

    @property
    def total_orders(self) -> int:
        return sum(d.orders for d in self.days)


class SavingsClaim(BaseModel):
    """A number that is allowed to appear in the README or the API response."""

    name: str
    value: float
    unit: str
    basis: Basis
    ci95: tuple[float, float] | None = None
    arm_treatment: str
    arm_baseline: str
    n_origins: int
    sign_flip_rate: float | None = None
    sensitivity: dict[str, tuple[float, float]] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _must_be_labelled(self) -> SavingsClaim:
        if self.basis is Basis.SIMULATED and not self.caveats:
            raise ValueError("simulated claims require at least one caveat")
        return self

    def as_markdown(self) -> str:
        ci = "" if self.ci95 is None else f" [95% CI {self.ci95[0]:.2f}, {self.ci95[1]:.2f}]"
        return f"- **{self.name}**: {self.value:.2f} {self.unit}{ci} _(basis: {self.basis.value})_"


class SavingsReport(BaseModel):
    generated_at: str
    dataset: str
    protocol: dict[str, Any]
    claims: list[SavingsClaim]
    ablation: list[dict[str, Any]] = Field(default_factory=list)
    forecast_leaderboard: list[dict[str, Any]] = Field(default_factory=list)
    routing_benchmark: list[dict[str, Any]] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
