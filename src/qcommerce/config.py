"""Settings and the explicit cost model.

Single source of truth for knobs referenced in the README, docs and Makefile.
Everything is overridable from ``.env`` with the ``QCOMMERCE_`` prefix so a
sensitivity sweep never requires an edit to source.

Implement: keep the field names stable -- ``schemas``, ``savings.cost_model`` and
the CI smoke test all read them.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

try:  # pydantic-settings is optional at import time so the CI image can boot.
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:  # pragma: no cover - exercised only in a stripped install

    class BaseSettings(BaseModel):  # type: ignore[no-redef]
        """Minimal stand-in: defaults only, no ``.env`` parsing."""

    SettingsConfigDict = dict  # type: ignore[assignment,misc]


Env = Literal["local", "aws", "test"]


class CostModel(BaseModel):
    """Assumed unit economics. NOT observations.

    These values live outside the optimiser on purpose: the solver minimises
    distance/time, money is applied afterwards in ``savings.counterfactual``.
    Each field is swept +-30% by the sensitivity grid; document the citation or
    reasoning for the central value in the README table before quoting a
    currency figure anywhere.
    """

    unit_cost: float = Field(1.00, gt=0, description="Purchase cost per unit")
    holding_rate_per_day: float = Field(0.012, ge=0, description="Holding cost as fraction of unit cost per day")
    stockout_penalty_per_unit: float = Field(2.40, ge=0, description="Lost margin + goodwill per unserved unit")
    courier_cost_per_minute: float = Field(0.18, gt=0, description="Fully loaded courier minute rate")
    order_fixed_cost: float = Field(0.60, ge=0, description="Pick/pack cost per order released to dispatch")
    stockout_target: float = Field(0.02, gt=0, lt=1, description="Target cycle service shortfall")
    lead_time_days: int = Field(1, ge=0)

    def scaled(self, factor: float) -> CostModel:
        """Return a copy with every monetary field multiplied by ``factor``.

        Used by the +-30% sensitivity sweep. Non-monetary fields are preserved.
        """
        data = self.model_dump()
        for k in ("unit_cost", "stockout_penalty_per_unit", "courier_cost_per_minute", "order_fixed_cost"):
            data[k] = float(data[k]) * factor
        return CostModel(**data)


class Settings(BaseSettings):
    """Runtime configuration. Prefix: ``QCOMMERCE_``."""

    model_config = SettingsConfigDict(  # type: ignore[call-arg]
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="QCOMMERCE_",
        # Without this the QCOMMERCE_COST__* overrides in .env.example are silently
        # dropped, because `cost` is a nested model rather than a flat field.
        env_nested_delimiter="__",
        # Complex fields arrive as plain strings so _split_csv below can accept the
        # comma-separated form .env.example documents instead of requiring JSON.
        enable_decoding=False,
        extra="ignore",
    )

    env: Env = "local"
    seed: int = 7
    log_level: str = "INFO"
    data_dir: Path = Path("./data")
    out_dir: Path = Path("./out")

    # datasets
    pilot_city: str = "Lisbon"
    active_dataset: Literal["favorita", "rossmann", "online_retail_ii"] = "favorita"
    dataset_slugs: tuple[str, ...] = (
        "store-sales-time-series-forecasting",
        "rossmann-store-sales",
        "favorita-grocery-sales-forecasting",
    )

    # forecast
    horizon_days: int = Field(14, ge=1, le=56)
    seasonal_period: int = Field(7, ge=1)
    rolling_origins: int = Field(56, ge=1)
    refit_every: int = Field(7, ge=1)
    quantiles: tuple[float, ...] = (0.5, 0.9, 0.95)
    reconciler: Literal["none", "bottom_up", "top_down", "ols", "min_trace"] = "min_trace"

    # optimise
    route_time_limit_s: float = Field(15.0, gt=0)
    vehicle_capacity_units: int = Field(240, gt=0)
    fleet_size: int = Field(12, gt=0)
    service_minutes: float = Field(4.0, ge=0)
    mean_speed_kmh: float = Field(22.0, gt=0)

    cost: CostModel = Field(default_factory=CostModel)

    # aws (opt-in only)
    aws_region: str = Field("us-east-1", alias="AWS_REGION")
    s3_bucket: str | None = None
    s3_prefix: str = "qcommerce/plans"
    dynamo_table: str | None = None

    @field_validator("quantiles", "dataset_slugs", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Accept the comma-separated form documented in .env.example."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @property
    def is_local(self) -> bool:
        return self.env != "aws"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.out_dir, self.data_dir / "raw", self.data_dir / "processed"):
            Path(p).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings loader used by every module instead of reading env inline."""
    s = Settings()  # type: ignore[call-arg]
    s.ensure_dirs()
    return s
