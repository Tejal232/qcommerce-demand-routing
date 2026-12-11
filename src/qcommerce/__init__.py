"""qcommerce: hierarchical demand forecasting + VRP routing for quick commerce.

Public surface is deliberately small: configure, forecast, reconcile, optimise,
simulate, measure. The measurement packages carry the honesty contract -- any
number they emit is tagged ``measured`` or ``simulated``.
"""

from qcommerce.config import CostModel, Settings, get_settings
from qcommerce.schemas import (
    Basis,
    ForecastRow,
    MetricRow,
    RoutePlan,
    SavingsClaim,
    Stop,
)

__version__ = "0.1.0"
__all__ = [
    "Basis",
    "CostModel",
    "ForecastRow",
    "MetricRow",
    "RoutePlan",
    "SavingsClaim",
    "Settings",
    "Stop",
    "get_settings",
    "__version__",
]
