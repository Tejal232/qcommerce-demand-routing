"""Report assembly and rendering.

The renderer is the enforcement point for the honesty rule: it refuses to serialise a
number whose ``basis`` is missing, and it stamps ``simulated`` into every human-readable
surface. A savings figure that reaches a README without that word is a bug in this file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qcommerce.config import get_settings
from qcommerce.schemas import Basis, SavingsClaim, SavingsReport

REQUIRED_CAVEAT = "Values are produced by a counterfactual simulator, not observed in operations."


def build_report(
    claims: list[SavingsClaim],
    ablation: list[dict[str, Any]],
    leaderboard: list[dict[str, Any]],
    routing_benchmark: list[dict[str, Any]],
) -> SavingsReport:
    """Compose the machine-readable artifact consumed by the API and the markdown page."""
    for c in claims:
        if c.basis is None:  # defensive: pydantic already requires it
            raise ValueError(f"claim {c.name!r} has no evidence basis")
        if c.basis is Basis.SIMULATED and not any("not" in x or "Simulated" in x or "simulated" in x for x in c.caveats):
            c.caveats = c.caveats + [REQUIRED_CAVEAT]
    s = get_settings()
    return SavingsReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        dataset=s.active_dataset,
        protocol={
            "design": "day-aligned paired counterfactual, identical oracle/geometry/costs across arms",
            "origins": s.rolling_origins,
            "horizon_days": s.horizon_days,
            "solver_limit_s": s.route_time_limit_s,
            "bootstrap": {"resamples": 10_000, "strata": "weekday", "seed": s.seed},
            "cost_sensitivity": [0.7, 1.0, 1.3],
            "demand_truth": "realised units from the held-out window of a public retail panel",
            "not_observed": ["fleet telemetry", "traffic", "courier behaviour", "fuel/labour invoices", "substitution"],
        },
        claims=claims,
        ablation=ablation,
        forecast_leaderboard=leaderboard,
        routing_benchmark=routing_benchmark,
    )


def to_json(report: SavingsReport, path: Path | None = None) -> str:
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if REQUIRED_CAVEAT not in payload:
        raise ValueError("rendered report lost the simulated-not-observed caveat; refusing to write")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    return payload


def to_markdown(report: SavingsReport) -> str:
    """Render the public savings page. Every number prints with its basis tag."""
    lines = [
        f"# Measured savings ({report.dataset})",
        "",
        "> All cost and time figures below are **simulated** against a counterfactual policy.",
        "> No fleet, courier telemetry, or invoice data exists behind them.",
        "> Forecast and benchmark accuracy figures are **measured** on held-out public data.",
        "",
        "## Headline claims",
        "",
    ]
    for c in report.claims:
        lines.append(c.as_markdown())
        for caveat in c.caveats:
            lines.append(f"    - {caveat}")
    lines += ["", "## Ablation (modelled cost per arm)", ""]
    if report.ablation:
        keys = list(report.ablation[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "|".join(["---"] * len(keys)) + "|")
        for row in report.ablation:
            lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
    lines += ["", "## Forecast leaderboard (measured)", ""]
    for row in report.forecast_leaderboard:
        lines.append("- " + ", ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
    lines += ["", "## Routing benchmark (measured on public instances)", ""]
    for row in report.routing_benchmark:
        lines.append("- " + ", ".join(f"{k}={_fmt(v)}" for k, v in row.items()))
    lines += ["", f"_Protocol: {json.dumps(report.protocol, sort_keys=True)}_", ""]
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return "" if v is None else str(v)
