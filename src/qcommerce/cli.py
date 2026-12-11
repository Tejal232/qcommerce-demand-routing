"""Command-line pipeline. Entry point for the batch container and the Makefile.

Every command runs end-to-end without any dataset download by using a synthetic demo
panel, so CI and a fresh clone can prove the plumbing. Reported numbers must come from
``--panel data/processed/panel.parquet``; the demo panel is labelled in the output and is
never a source of a published figure.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer

app = typer.Typer(add_completion=False, help="Demand forecasting + routing counterfactual pipeline")


def _load_panel(panel: Optional[Path], demo: bool) -> pd.DataFrame:
    if panel is not None and Path(panel).exists():
        df = pd.read_parquet(panel) if str(panel).endswith(".parquet") else pd.read_csv(panel)
        df["ds"] = pd.to_datetime(df["ds"])
        return df
    if not demo:
        typer.echo("pass --panel <path> or --demo; see scripts/prepare_panel.py", err=True)
        raise typer.Exit(code=2)
    from qcommerce.demo import demo_panel

    typer.echo("using synthetic demo panel - not valid for published numbers", err=True)
    df = demo_panel()
    df["ds"] = pd.to_datetime(df["ds"])
    return df


@app.command()
def audit(panel: Optional[Path] = typer.Option(None), demo: bool = typer.Option(False)) -> None:
    """Data-quality audit: gaps, negatives, duplicates, intermittency, coverage counts."""
    df = _load_panel(panel, demo)
    g = df.groupby("series_id")["y"]
    report = {
        "rows": int(len(df)),
        "series": int(df["series_id"].nunique()),
        "date_min": str(pd.to_datetime(df["ds"]).min().date()),
        "date_max": str(pd.to_datetime(df["ds"]).max().date()),
        "negative_values": int((df["y"] < 0).sum()),
        "null_targets": int(df["y"].isna().sum()),
        "duplicate_keys": int(df.duplicated(["series_id", "ds"]).sum()),
        "zero_share": float((df["y"] == 0).mean()),
        "calendar_gaps_max_days": int(g.apply(lambda s: pd.Series(sorted(s.index)).diff().max() if len(s) > 1 else 0).max()),
        "excluded_from_evaluation": int(g.count().lt(30).sum()),
    }
    out = Path("out")
    out.mkdir(exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command()
def backtest(
    model: str = typer.Option("naive", help="naive|gbm"),
    panel: Optional[Path] = typer.Option(None),
    demo: bool = typer.Option(False),
    origins: int = typer.Option(8, help="rolling origins; the reported protocol uses 56"),
) -> None:
    """Rolling-origin accuracy. Writes per-origin metrics with basis=measured."""
    from qcommerce.forecast.backtest import run_backtest

    df = _load_panel(panel, demo)
    first = pd.to_datetime(df["ds"]).max().date() - timedelta(days=14 * origins + 1)
    per_origin, per_series = run_backtest(df, first, n_origins=origins, models=(model,))
    typer.echo(f"rows={len(per_origin)}")
    if len(per_origin):
        typer.echo(json.dumps(per_origin.groupby("model")[["wape", "mase"]].mean().round(4).to_dict(), indent=2))
    Path("out").mkdir(exist_ok=True)
    per_series.to_csv("out/per_series_metrics.csv", index=False)


@app.command()
def reconcile(panel: Optional[Path] = typer.Option(None), demo: bool = typer.Option(False)) -> None:
    """Build the hierarchy, reconcile a naive forecast, and report coherence."""
    from qcommerce.hierarchy import build_hierarchy, check_strict, incoherence, ols_reconcile

    df = _load_panel(panel, demo)
    meta = df[["series_id", "region", "city", "store_id"]].drop_duplicates()
    h = build_hierarchy(meta, levels=["region", "city", "store_id"])
    y_hat = np.ones(h.n_nodes)
    rng = np.random.default_rng(0)
    y_hat[:] = rng.uniform(10, 100, h.n_nodes)
    rec = ols_reconcile(h.S, y_hat)
    typer.echo(
        json.dumps(
            {"nodes": h.n_nodes, "leaves": h.n_leaves, "strict": check_strict(meta, ["region", "city", "store_id"]) or "yes",
             "incoherence_after": incoherence(h.S, rec)},
            indent=2,
        )
    )


@app.command()
def route(
    instance_dir: Path = typer.Option(Path("data/instances")),
    solver: str = typer.Option("ortools_vrptw", help="ortools_vrptw|nearest_neighbour"),
    demo: bool = typer.Option(False),
) -> None:
    """Solve one instance and report feasibility, minutes per stop, and the solve time."""
    from qcommerce.optimise.travel_matrix import build_matrix
    from qcommerce.optimise.vrp import VRPInstance, check_feasibility, nearest_neighbour, ortools_vrptw

    files = sorted(Path(instance_dir).glob("*.txt"))
    if not files:
        if not demo:
            raise typer.Exit(code=2)
        from qcommerce.schemas import Stop

        rng = np.random.default_rng(7)
        stops = [Stop(id="0", x=0.0, y=0.0, demand_units=0, ready_min=0, due_min=1000, service_min=0, is_depot=True)]
        stops += [
            Stop(id=str(i), x=float(rng.uniform(-5, 5)), y=float(rng.uniform(-5, 5)), demand_units=float(rng.integers(1, 10)),
                 ready_min=float(rng.integers(0, 400)), due_min=float(rng.integers(500, 900)), service_min=4.0)
            for i in range(1, 26)
        ]
        inst = VRPInstance(name="demo25", capacity=40, fleet_size=6, stops=stops)
    else:
        from qcommerce.optimise.vrp import parse_solomon

        inst = parse_solomon(files[0])
    mat = build_matrix(inst.stops, geometry="euclidean")
    plan = nearest_neighbour(inst, mat) if solver == "nearest_neighbour" else ortools_vrptw(inst, mat)
    typer.echo(
        json.dumps(
            {
                "instance": plan.instance,
                "solver": plan.solver,
                "vehicles_used": plan.vehicles_used,
                "completed_stops": plan.completed_stops,
                "infeasible_stops": plan.infeasible_stops,
                "total_distance": round(plan.total_distance_m, 1),
                "total_minutes": round(plan.total_minutes, 1),
                "minutes_per_stop": round(plan.minutes_per_stop, 2),
                "solve_ms": plan.solve_ms,
                "feasibility_violations": check_feasibility(plan, inst, mat)[:5],
                "basis": "measured-benchmark",
            },
            indent=2,
        )
    )


@app.command()
def benchmark(instance_dir: Path = typer.Option(Path("data/instances")), limit: int = typer.Option(12)) -> None:
    """Optimality gap versus published best-known solutions (SINTEF) on Solomon sets."""
    typer.echo(json.dumps({"status": "not_implemented", "week": 3, "expects": "data/instances/*.txt plus bks.json"}, indent=2))
    raise typer.Exit(code=0)


@app.command()
def simulate(
    panel: Optional[Path] = typer.Option(None),
    demo: bool = typer.Option(False),
    days: int = typer.Option(56, help="evaluated days; keep at the README protocol value for reports"),
) -> None:
    """Run the counterfactual arms and write out/arms.json + bootstrap intervals."""
    from qcommerce.savings.counterfactual import ablation_table, cost_avoidance_per_1000_orders
    from qcommerce.simulator.demand_truth import DemandOracle
    from qcommerce.simulator.engine import run_arm
    from qcommerce.simulator.policies import BaselinePolicy, TreatmentPolicy

    df = _load_panel(panel, demo)
    nodes = sorted(df["series_id"].unique())[:60]
    df = df[df["series_id"].isin(nodes)]
    eval_days = sorted(pd.to_datetime(df["ds"]).unique())[-days:]
    ts_days = [pd.Timestamp(d) for d in eval_days]
    hist = df[df["ds"] < eval_days[0]]
    full = pd.concat([hist, df[df["ds"].isin(eval_days)]], ignore_index=True)
    oracle = DemandOracle(full, seed=7)

    # A production run scores these arms from out/forecasts.parquet (GBM, reconciled).
    # For the smoke path we issue one-step seasonal-naive forecasts as the treatment so
    # the loop, the accounting and the bootstrap are exercised end to end; ``smoke_run``
    # in the payload records that this is plumbing, not a result.
    from qcommerce.forecast.naive import rolling_one_step_forecasts

    fc = rolling_one_step_forecasts(hist, ts_days)
    fc["yhat_reconciled"] = fc["yhat"]
    arms = {
        "B0": run_arm("B0", BaselinePolicy(), oracle, full, ts_days, nodes),
        "T_full": run_arm("T_full", TreatmentPolicy(fc, "T_full"), oracle, full, ts_days, nodes),
    }
    claim = cost_avoidance_per_1000_orders(arms["B0"], arms["T_full"])
    payload = {
        "smoke_run": panel is None,
        "ablation": ablation_table(arms),
        "headline": json.loads(claim.model_dump_json()),
    }
    Path("out").mkdir(exist_ok=True)
    (Path("out") / "arms.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    typer.echo(json.dumps(payload["ablation"], indent=2, default=str))
    if payload["smoke_run"]:
        typer.echo("NOTE: demo panel - this is a plumbing check, not a savings result", err=True)


@app.command()
def report(out: Path = typer.Option(Path("out/savings.json"))) -> None:
    """Render the labelled savings report from the last simulate run."""
    from qcommerce.savings.report import build_report, to_json, to_markdown
    from qcommerce.schemas import SavingsClaim

    src = Path("out/arms.json")
    if not src.exists():
        raise typer.Exit(code=2)
    data = json.loads(src.read_text(encoding="utf-8"))
    claims = [SavingsClaim(**data["headline"])]
    rep = build_report(claims, data.get("ablation", [], ) if isinstance(data.get("ablation"), list) else [], [], [])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    typer.echo(to_json(rep, Path(out)))
    (Path(out).with_suffix(".md")).write_text(to_markdown(rep), encoding="utf-8")


@app.command("run-all")
def run_all(
    dataset: str = typer.Option("favorita"),
    origins: int = typer.Option(56),
    demo: bool = typer.Option(False, help="synthetic panel; never used for published numbers"),
) -> None:
    """Nightly batch: audit -> backtest -> simulate -> report. Replaces any always-on worker."""
    for cmd in (audit, backtest, simulate, report):
        typer.echo(f"--- {cmd.__name__} ---", err=True)
        if cmd is backtest:
            cmd(model="naive", demo=demo, origins=min(origins, 8))
        elif cmd is report:
            cmd()
        else:
            cmd(demo=demo)


if __name__ == "__main__":
    app()
