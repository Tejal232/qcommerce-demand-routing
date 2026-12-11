# Architecture

Component contracts and data contracts for the demand-forecasting and routing system. The README owns the product rationale; this document owns the interfaces.

## Design principles

1. **Batch first, serve second.** All heavy computation (training, backtesting, solving) happens in a scheduled batch entrypoint. The serving surface only reads precomputed artifacts. This keeps the free-tier budget on requests and storage instead of always-on CPU.
2. **One panel, three consumers.** The forecast layer produces a single tidy artifact consumed by reconciliation, inventory, and routing. No consumer recomputes demand independently; that is how savings numbers silently disagree.
3. **Determinism is a feature.** Every stage is seedable and idempotent for a given `(origin, dataset, config hash)`. The counterfactual comparison is only valid if baseline and treatment see identical demand truth.
4. **The cost model is external.** The optimiser minimises a distance/time/capacity objective. Money is applied afterwards in `savings/`. Coupling them would make the savings claim circular.

## Data contracts

### `data/processed/panel.parquet`

One row per series per day, the unit of observation for the forecast layer.

| column | dtype | notes |
|---|---|---|
| `series_id` | str | `{dataset}:{store_id}:{family_id}` |
| `ds` | date32 | calendar day, gap-filled with `is_missing` |
| `y` | float64 | realised units; NaN when `is_missing` |
| `is_missing` | bool | closed store, `on_off=0`, or calendar gap; masked from loss |
| `store_id`, `family_id` | str | hierarchy keys |
| promo/holiday covariates | float64/int8 | dataset-specific, declared in `config.py` |

### `data/processed/hierarchy.json`

Nested level definition, e.g. `["total","region","city","store","family"]` with a `S` matrix constructor in `hierarchy/tree.py`. Every node must sum exactly to its parent over the training window; the loader raises otherwise.

### `data/processed/forecasts.parquet`

Written once per origin. Columns: `origin`, `ds`, `series_id`, `model` (`naive|gbm|deep`), `quantile` (`0.5|0.9|0.95`), `yhat_raw`, `yhat_reconciled`, `reconciler`.

### `data/instances/`

Solomon `.txt` files in native format plus a normalised JSON form (`name, depot, capacity, vehicles, customers[{x,y,demand,ready,due,service}]`). Loader never mutates the original file.

## Module responsibilities

### `forecast/`

- `features.py` - lag (7/14/28), rolling mean/std, calendar, promo. Exposes `build_features(panel, origin, horizon) -> DataFrame` with a hard assertion that `max(feature_ds) < origin`. This is the leakage gate; it is unit-tested.
- `naive.py` - seasonal naive with drift option. Doubles as the MASE denominator provider.
- `gbm.py` - global LightGBM, one model per dataset, three quantile objectives, grouped time-series CV inside the training window only.
- `deep.py` - PyTorch TFT/DeepAR with shared store and family embeddings, direct 14-step multi-horizon decoding.
- `metrics.py` - MASE, WAPE, RMSSE, pinball, PIT, interval coverage. Pure numpy, no model imports, so the evaluation harness has no dependency on any trained artifact.
- `backtest.py` - rolling-origin driver: 56 origins, horizon 14, writes `forecasts.parquet` and a per-slice error table.

### `hierarchy/`

- `tree.py` - level spec, aggregation to any node, summing matrix `S`.
- `reconcile.py` - `bottom_up`, `top_down_proportional`, `optimal_reconciliation`, `min_trace`. All take `(y_hat_b, S, residual_cov)` and return a coherent vector where `y_hat_agg == S' y_hat_b`-consistent by construction.

### `optimise/`

- `travel_matrix.py` - haversine fallback plus an OSMnx/Overpass driving matrix, cached to disk keyed on `(instance, geography, version)`.
- `vrp.py` - OR-Tools routing model: capacity dimension from predicted drop volume, time-window dimension with waiting, `path_checker` callback proving feasibility, `first_solution_strategy=PATH_CHEAPEST_ARC` then `guiding_local_search`, fixed 15-second limit, deterministic `random_seed`. Returns `RoutePlan` with per-route distance, minutes, and stop list. Baselines: `nearest_neighbour`, `cluster_then_route`.
- `inventory.py` - newsvendor order-up-to from the reconciled quantile forecast; critical ratio from the cost model; outputs per-node `order_qty`, `target_service`, `expected_units_short`.

### `simulator/`

- `demand_truth.py` - oracle realized demand replayed from actuals; identical stream for both arms; raises if a policy requests future truth.
- `policies.py` - `Policy` protocol with `plan(state) -> Actions`. Two implementations: `BaselinePolicy` (trailing-mean demand, fixed uplift, nearest-neighbour dispatch) and `TreatmentPolicy` (reconciled forecast, newsvendor, VRPTW).
- `engine.py` - day loop: open inventory, receive orders from oracle, serve, record lost sales and holding, place replenishment with lead time, dispatch routes, accumulate minutes and distance. Emits `SimTrace`.

### `savings/`

- `cost_model.py` - frozen dataclass of unit costs with cited assumptions; `from_env` override for sensitivity sweeps.
- `counterfactual.py` - paired differences over origin days, stratified bootstrap at 10,000 resamples, percentile intervals, ablation decomposition, plus/minus-30 percent cost sensitivity grid.
- `report.py` - renders `out/savings.json` and the markdown page. Every metric carries `basis: "simulated"` or `basis: "measured"`; the renderer refuses to emit a number without a basis.

### `api/`

- `app.py` - FastAPI: `/v1/health`, `/v1/forecast/{series_id}`, `/v1/plan`, `/v1/savings`. Reads S3 (or local MinIO) artifacts through one `ArtifactStore` interface so the Lambda and Docker code paths are identical.
- `handlers.py` - Mangum-compatible Lambda entrypoint.

## Deployment topology

Local (default) - `docker compose up`: api on `uvicorn`, batch job container, MinIO standing in for S3, Redis standing in for SQS. Cloud (opt-in) - API Gateway REST to Lambda to S3, CloudWatch alarms, single AWS account budget at USD 5. Nothing always-on.

Artifact pointer pattern: the batch job writes `plans/{run_id}/plan.parquet` and then atomically updates `plans/latest.json`. The API reads the pointer, never a directory listing, so a partial run is invisible to callers.

## Failure and degradation

| Condition | Behaviour |
|---|---|
| Fresh series, no history | Falls back to hierarchical aggregate; response flags `fallback: "hierarchy"` |
| Reconciler produces negative aggregate | Clip policy is explicit and logged, never silent |
| VRPTW infeasible | Slack dimension absorbs, `infeasible_stops` reported, plan still returned |
| Artifact missing | 503 with `stale: true` and last-good run id, so the dashboard shows degradation rather than an empty table |
| OSM/Overpass unreachable | Haversine matrix with a `matrix: "euclidean"` flag and widened time windows |
