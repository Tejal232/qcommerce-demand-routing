"""Savings measurement: cost accounting, paired bootstrap, labelled reporting."""

from qcommerce.savings.cost_model import (
    MONETARY_FIELDS,
    SENSITIVITY_FACTORS,
    arm_cost_series,
    breakeven_factor,
    cost_per_1000_orders,
    daily_cost,
    sensitivity_grid,
)
from qcommerce.savings.counterfactual import (
    PairedDiff,
    ablation_table,
    claim,
    cost_avoidance_per_1000_orders,
    paired_bootstrap,
)
from qcommerce.savings.report import build_report, to_json, to_markdown

__all__ = [
    "MONETARY_FIELDS",
    "SENSITIVITY_FACTORS",
    "PairedDiff",
    "ablation_table",
    "arm_cost_series",
    "breakeven_factor",
    "claim",
    "cost_avoidance_per_1000_orders",
    "cost_per_1000_orders",
    "daily_cost",
    "paired_bootstrap",
    "sensitivity_grid",
    "build_report",
    "to_json",
    "to_markdown",
]
