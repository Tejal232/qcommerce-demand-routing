"""AWS Lambda entrypoint for the API layer.

Deployable shape, not a deployable stack: the Terraform in ``infra/`` wires API Gateway
REST to this handler with a 128 MB / 15 s function, and nothing else runs in the cloud.
"""

from __future__ import annotations

from typing import Any

from qcommerce.api.app import app

try:  # mangum is in the [cloud] extra only
    from mangum import Mangum

    handler = Mangum(app, lifespan="off", api_gateway_base_path="/v1")
except ImportError:  # pragma: no cover - local/Docker path
    handler = None


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Thin wrapper so ``infra/`` can reference a stable name and CI can import this module
    without mangum installed."""
    if handler is None:
        raise RuntimeError("mangum is not installed; pip install '.[cloud]' before deploying")
    return handler(event, context)  # type: ignore[misc,no-any-return]


DEPLOYMENT_NOTES = """
Free-tier boundaries for this function (verify in the billing console before enabling):
  * Lambda: 1,000,000 requests and 400,000 GB-s per month, always free. A 128 MB function
    at 300 ms uses 0.0384 GB-s per invoke, so ~10M invokes would still be inside the
    compute allowance; the request allowance is the binding constraint.
  * API Gateway REST: first 1,000,000 calls per month free.
  * S3: artifact reads. Accounts created after 2025-07-15 have no 12-month S3 free tier;
    storage draws on the USD 100 credit, so prune old runs (retain 7) in the batch job.
  * CloudWatch Logs: ~5 GB ingestion per month. Log one line per request, not the payload.
Never deploy here: training, backtesting, or VRP solving. Those exceed the allowance and
belong in the local batch container (or credits, with an explicit opt-in).
Budget guard: one AWS Budgets alarm at USD 5, hard-coded in infra/, is the stop condition.
"""
