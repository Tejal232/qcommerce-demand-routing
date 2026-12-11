"""Paired bootstrap and the ablation decomposition.

This module is the L4 deliverable. The estimator is fixed before results exist:
day-aligned paired differences, stratified (by weekday) percentile bootstrap, sign-flip
rate reported, and an inconclusive verdict is allowed to be the answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qcommerce.schemas import ArmResult, Basis, SavingsClaim
from qcommerce.simulator.engine import paired_frame

BOOTSTRAP_N = 10_000
INCONCLUSIVE_FLIP_RATE = 0.025


@dataclass
class PairedDiff:
    metric: str
    mean_diff: float
    ci95: tuple[float, float]
    sign_flip_rate: float
    n: int

    @property
    def conclusive(self) -> bool:
        return self.sign_flip_rate <= INCONCLUSIVE_FLIP_RATE


def paired_bootstrap(diff: np.ndarray, weekday: np.ndarray | None = None, n: int = BOOTSTRAP_N, seed: int = 7) -> PairedDiff:
    """Percentile bootstrap on day-aligned differences.

    Stratification by weekday matters because both arms share the calendar: resampling
    days independently would destroy the pairing that removes common-calendar variation
    and would inflate the interval. ``diff`` must already be ``treatment - baseline``.
    """
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("empty difference vector")
    rng = np.random.default_rng(seed)
    if weekday is None:
        idx = rng.integers(0, d.size, size=(n, d.size))
        boots = d[idx].mean(axis=1)
    else:
        wd = np.asarray(weekday)
        strata = {k: np.where(wd == k)[0] for k in np.unique(wd) if np.where(wd == k)[0].size}
        boots = np.empty(n, dtype=float)
        for i in range(n):
            picked = np.concatenate([rng.choice(v, size=v.size, replace=True) for v in strata.values()])
            boots[i] = d[picked].mean()
    lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    mean = float(d.mean())
    flip = float(np.mean(np.sign(boots) != np.sign(mean))) if mean != 0 else 1.0
    return PairedDiff(metric="", mean_diff=mean, ci95=(lo, hi), sign_flip_rate=flip, n=int(d.size))


def claim(
    name: str,
    a: ArmResult,
    b: ArmResult,
    column: str,
    unit: str,
    invert_sign: bool = False,
    caveats: list[str] | None = None,
) -> SavingsClaim:
    """Build a labelled claim: ``column`` is a per-day outcome field.

    ``invert_sign=True`` for cost-like fields where a negative treatment-minus-baseline
    difference is the saving. Every claim produced here carries
    ``basis=SIMULATED``: the demand truth is real, the consequences are modelled.
    """
    p = paired_frame(a, b)  # baseline=a, treatment=b
    col = f"d_{column}"
    if col not in p.columns:
        raise KeyError(f"{col!r} not in the paired frame; available: {sorted(p.columns)}")
    diff = p[col].to_numpy()
    wd = pd.to_datetime(p["day"]).dt.dayofweek.to_numpy()
    res = paired_bootstrap(diff, wd)
    value = -res.mean_diff if invert_sign else res.mean_diff
    lo, hi = res.ci95
    ci = (-hi, -lo) if invert_sign else (lo, hi)
    base_caveats = [
        "Modelled outcome: no fleet, no GPS traces, and no fuel or labour receipts exist for these numbers.",
        "Demand truth is realised retail history used as a proxy for on-demand delivery orders.",
        "Unit economics are declared assumptions swept at 0.7x/1.0x/1.3x, not measured costs.",
    ]
    return SavingsClaim(
        name=name,
        value=float(value),
        unit=unit,
        basis=Basis.SIMULATED,
        ci95=(float(ci[0]), float(ci[1])),
        arm_treatment=b.arm,
        arm_baseline=a.arm,
        n_origins=res.n,
        sign_flip_rate=res.sign_flip_rate,
        caveats=base_caveats + list(caveats or []),
    )


def cost_avoidance_per_1000_orders(a: ArmResult, b: ArmResult, seed: int = 7) -> SavingsClaim:
    """The headline: normalised total modelled cost, treatment versus baseline."""

    def totals(arm: ArmResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "day": d.day,
                    "total": d.holding_cost + d.shortage_cost + d.courier_cost,
                    "orders": d.orders,
                }
                for d in arm.days
            ]
        )

    ta, tb = totals(a), totals(b)
    if ta["orders"].sum() == 0:
        raise ValueError("baseline served no orders; the counterfactual world is empty")
    daily_a = ta["total"] / np.maximum(ta["orders"], 1) * 1000.0
    daily_b = tb["total"] / np.maximum(tb["orders"], 1) * 1000.0
    diff = (daily_b - daily_a).to_numpy()
    wd = pd.to_datetime(ta["day"]).dt.dayofweek.to_numpy()
    res = paired_bootstrap(diff, wd, seed=seed)
    return SavingsClaim(
        name="modelled cost avoidance per 1,000 orders",
        value=-res.mean_diff,
        unit="currency",
        basis=Basis.SIMULATED,
        ci95=(-res.ci95[1], -res.ci95[0]),
        arm_treatment=b.arm,
        arm_baseline=a.arm,
        n_origins=res.n,
        sign_flip_rate=res.sign_flip_rate,
        caveats=[
            "Normalised per 1,000 orders so the delta is not driven by volume differences between arms.",
            "Simulated, not observed: no real delivery operation was measured.",
            "Report as inconclusive rather than as a win when the bootstrap sign flips in over 2.5% of resamples.",
        ],
    )


def ablation_table(arms: dict[str, ArmResult], baseline: str = "B0") -> list[dict[str, object]]:
    """Component attribution: what fraction of the total saving each part buys.

    ``A_forecast_only`` isolates the forecasting layer, ``A_route_only`` the routing
    layer, ``A_no_reconcile`` the hierarchical step. If the arms are not roughly additive
    there is an interaction, and saying so is more valuable than a clean total.
    """
    def cost(arm: ArmResult) -> float:
        return arm.total_cost

    ref = cost(arms[baseline])
    rows: list[dict[str, object]] = []
    for name, res in arms.items():
        saved = ref - cost(res)
        pct = saved / ref * 100.0 if ref else float("nan")
        rows.append(
            {
                "arm": name,
                "modelled_cost": cost(res),
                "modelled_saving_vs_baseline": saved,
                "saving_pct": pct,
                "orders": res.total_orders,
                "basis": Basis.SIMULATED.value,
                "conclusive_note": "see paired_bootstrap interval per arm",
            }
        )
    return rows
