"""Counterfactual simulator: policies replayed against realised demand.

The engine is arm-agnostic on purpose. If a policy needs special-casing inside the loop
to produce a favourable number, the comparison is already broken.
"""

from qcommerce.simulator.demand_truth import DayDemand, DemandOracle
from qcommerce.simulator.engine import EngineState, paired_frame, run_arm, simple_zone_dispatch
from qcommerce.simulator.policies import (
    BaselinePolicy,
    Policy,
    TreatmentPolicy,
    ablation_arms,
    trailing_mean,
)

__all__ = [
    "BaselinePolicy",
    "DayDemand",
    "DemandOracle",
    "EngineState",
    "Policy",
    "TreatmentPolicy",
    "ablation_arms",
    "paired_frame",
    "run_arm",
    "simple_zone_dispatch",
    "trailing_mean",
]
