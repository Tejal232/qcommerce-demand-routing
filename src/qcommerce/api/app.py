"""FastAPI serving surface.

Read-only over precomputed artifacts. The API never solves a VRP synchronously and never
trains: heavy work is the nightly batch container. That split is what keeps the deployment
inside the Lambda free allowance instead of needing always-on compute.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from qcommerce import __version__
from qcommerce.config import get_settings
from qcommerce.schemas import Basis

app = FastAPI(
    title="qcommerce-demand-routing",
    version=__version__,
    description="Hierarchical demand forecast + VRPTW dispatch plan + simulated savings, read-only.",
)

# Design targets, not achieved results. Kept in code so /v1/health cannot drift from the README.
TARGETS: dict[str, float] = {
    "mase_gbm": 0.90,
    "mase_deep": 0.88,
    "wape_aggregate": 0.25,
    "coverage_90_low": 0.85,
    "coverage_90_high": 0.95,
    "route_distance_gap_pct": 5.0,
    "route_solve_p95_s": 15.0,
    "minutes_per_stop_reduction_pct": 15.0,
    "cost_avoidance_pct": 11.0,
}


class ArtifactStore:
    """Local-or-S3 artifact reader with one interface.

    ``aws`` backend resolves ``s3://bucket/key`` through boto3 lazily so the container and
    CI never import it. Implement: add the pointer indirection (read ``latest.json`` then
    the run payload) instead of listing prefixes, so a partially written run is invisible.
    """

    def __init__(self, root: Path, bucket: str | None = None, prefix: str = "qcommerce/plans") -> None:
        self.root = Path(root)
        self.bucket = bucket
        self.prefix = prefix

    def read_json(self, name: str) -> dict[str, Any] | None:
        if self.bucket:  # pragma: no cover - requires AWS credentials
            import boto3  # local import keeps the light image importable

            obj = boto3.client("s3").get_object(Bucket=self.bucket, Key=f"{self.prefix}/{name}")
            return json.loads(obj["Body"].read().decode())
        path = self.root / name
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def exists(self, name: str) -> bool:
        return self.read_json(name) is not None


def _store() -> ArtifactStore:
    s = get_settings()
    return ArtifactStore(s.out_dir, bucket=s.s3_bucket if s.env == "aws" else None, prefix=s.s3_prefix)


class ForecastResponse(BaseModel):
    series_id: str
    issued_at: str
    horizon_days: int
    rows: list[dict[str, Any]] = Field(default_factory=list)
    reconciler: str
    fallback: str | None = None
    basis: Basis = Basis.MEASURED


class PlanResponse(BaseModel):
    run_id: str
    day: str | None
    plan: dict[str, Any] = Field(default_factory=dict)
    feasibility: dict[str, int] = Field(default_factory=dict)
    basis: Basis = Basis.SIMULATED
    note: str = "Route metrics are simulated outcomes of the solver on modelled demand."


@app.get("/v1/health")
def health() -> dict[str, Any]:
    """Liveness plus artifact freshness; a stale artifact is reported, not hidden."""
    s = get_settings()
    store = _store()
    report = store.read_json("savings.json")
    return {
        "status": "ok",
        "version": __version__,
        "env": s.env,
        "dataset": s.active_dataset,
        "artifact_present": report is not None,
        "artifact_generated_at": (report or {}).get("generated_at"),
        "stale": report is None,
        "targets": TARGETS,
        "server_time": datetime.now(UTC).isoformat(timespec="seconds"),
    }


@app.get("/v1/forecast/{series_id}", response_model=ForecastResponse)
def forecast(series_id: str, limit: int = 30) -> ForecastResponse:
    """Latest issued forecasts for one leaf series, raw and reconciled side by side."""
    s = get_settings()
    data = _store().read_json("forecasts.json")
    if data is None:
        raise HTTPException(status_code=503, detail={"error": "artifact_missing", "stale": True, "run": None})
    rows = [r for r in data.get("rows", []) if r.get("series_id") == series_id][:limit]
    if not rows:
        raise HTTPException(status_code=404, detail={"error": "unknown_series", "series_id": series_id})
    return ForecastResponse(
        series_id=series_id,
        issued_at=data.get("issued_at", ""),
        horizon_days=s.horizon_days,
        rows=rows,
        reconciler=data.get("reconciler", s.reconciler),
        fallback=rows[0].get("fallback"),
    )


@app.get("/v1/plan", response_model=PlanResponse)
def plan(day: str | None = None) -> PlanResponse:
    """Dispatch and replenishment plan for one simulated day (default: latest run)."""
    data = _store().read_json("latest.json")
    if data is None:
        raise HTTPException(status_code=503, detail={"error": "no_run_yet", "stale": True})
    payload = data.get("plan", {})
    return PlanResponse(
        run_id=data.get("run_id", "unknown"),
        day=day or data.get("day"),
        plan=payload,
        feasibility={
            "infeasible_stops": int(payload.get("infeasible_stops", 0)),
            "completed_stops": int(payload.get("completed_stops", 0)),
        },
    )


@app.get("/v1/savings")
def savings() -> dict[str, Any]:
    """The labelled savings report. Returns 503 rather than an empty table on a missing run."""
    data = _store().read_json("savings.json")
    if data is None:
        raise HTTPException(
            status_code=503,
            detail={"error": "artifact_missing", "hint": "run `make simulate && make report` or the batch container", "stale": True},
        )
    return data


@app.get("/v1/targets")
def targets() -> dict[str, Any]:
    """Success targets. These are design goals, never achieved results."""
    return {"basis": Basis.ASSUMED.value, "targets": TARGETS, "note": "Targets defined before modelling; see README."}
