# QCommerce Demand & Routing

Demand forecasting plus delivery-route and replenishment optimisation for quick-commerce dark stores, with a fully reproducible counterfactual simulator that quantifies the operational savings of every model component.

## Problem statement, target user, business impact

Quick-commerce operators (10-30 minute grocery and convenience delivery) run two decisions on bad information. First, replenishment: a dark store orders stock against a demand estimate built from a trailing average, so popular SKUs stock out on match nights and slow SKUs tie up working capital in cold storage. Second, dispatch: couriers are assigned by zone and dispatched greedily, so routes ignore time windows, ignore predicted order volume per micro-market, and burn courier-hours the operator cannot see until the month-end payroll.

The target user is the operations lead at a mid-size dark-store network (10-50 nodes, 200-2,000 daily drops). They own two lines in the P&L: lost sales from stockouts and courier cost per drop. They do not trust a model that cannot tell them how many rupees or minutes a change buys, and they cannot validate a claim that depends on their own historical fleet telemetry they do not have logged.

Business impact is expressed as three levers: fewer stockout-hours on fast movers at equal inventory spend, fewer courier-minutes per completed drop at equal service-level adherence, and a smaller fleet for the same order volume. Every one of these is reported in this repository as a *simulated* delta against an explicit counterfactual policy, never as an observed field result.

## Why this is L4-level

L4 work is not "I trained a better model." It is owning the causal chain from forecast to money and defending it.

- **Two coupled optimisation problems, not one model.** A hierarchical forecast feeds an inventory policy and a demand-weighted VRP. The coupling is where the engineering lives: forecast error at the SKU-store node changes the safety stock, and predicted volume per zone changes cluster radii and fleet sizing.
- **A defensible savings method.** Held-out rolling-origin counterfactual, paired bootstrap confidence intervals, and an ablation that attributes savings to forecast skill, hierarchical reconciliation, or routing separately. Most portfolios skip this entirely.
- **Honest measurement boundaries.** Forecast accuracy deltas are genuinely measured against realised sales. Cost deltas are modelled under a published cost model. The distinction is stated in the README, in the report output, and in the API response payload.
- **Hierarchy reconciliation.** Coherent forecasts across store / city / region / family levels, with the reconciliation step itself ablated rather than assumed helpful.
- **Optimality gap reporting on public benchmarks.** The routing layer is validated against published best-known solutions on Solomon VRPTW instances, so the solver quality claim is externally anchored rather than self-referential.

## Datasets

| Dataset | Canonical source | Role | Scale |
|---|---|---|---|
| Store Sales - Time Series Forecasting (Corporación Favorita) | https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data | Primary hierarchy benchmark: daily units per store x product family | 54 stores, 3,049 families, ~2 years |
| Rossmann Store Sales | https://www.kaggle.com/competitions/rossmann-store-sales/data | Cross-region generalisation; promo and holiday covariates | 1,115 stores, daily sales |
| Corporación Favorita Grocery Sales Forecasting | https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data | SKU-level intermittent demand for the inventory ablation | 33 stores, 50,008 items |
| UCI Online Retail II | https://archive.ics.uci.edu/ml/datasets/online+retail+II | Long-tail, sparse SKU sanity check | ~2 years of transactions |
| Solomon VRPTW benchmark (56 instances, 100 customers; Gehring-Homberger extension to 200-1000) | https://www.sintef.no/projectweb/top/vrptw/solomon-benchmark/ | Routing correctness and optimality gap | 100-1000 stops |
| OpenStreetMap road graph via OSMnx / Overpass | https://github.com/gboeing/osmnx, https://overpass-api.de | Real travel-time matrix for one pilot city | single metro area |

Kaggle downloads require an API token; data lands in `data/raw/` and is gitignored. The Favorita "getting started" set is the default because it is small enough to train on CPU and already hierarchical.

## Labeling plan

No manual labelling. Labels are realised history, which is the point.

- **Forecast target:** `unit_sales` per store x family x day (Favorita) and per store x day (Rossmann). Censoring rule: rows with `on_off = 0` in Favorita and closed stores (`StateHoliday` in Rossmann) are masked out of the loss, not zero-filled, and reported as a separate error slice.
- **Horizon:** 14 days ahead, daily resolution. Training window ends at each rolling origin; nothing after the origin may touch features.
- **Time windows for routing:** Solomon instances ship with ready/due dates. For the OSM pilot city, windows are synthesised deterministically: `due = promise_time + 30 min`, `ready = order_time`, seeded per instance and committed to `data/processed/`.
- **Cost model labels:** unit cost, holding rate, stockout penalty, per-minute courier rate are declared in `savings/cost_model.py` as an explicit, editable config with cited assumptions, never inferred by the optimiser.
- **Data-quality audit:** negative quantities, duplicated keys, and calendar gaps are counted per dataset in `scripts/audit_data.py` and published in the report; gaps above a stated threshold exclude the series from evaluation rather than being interpolated silently.

## System architecture

```mermaid
flowchart LR
  subgraph Ingest["Ingest (local, cron)"]
    A[Kaggle / UCI raw drops] --> B[Normalise + audit]
    B --> C[(Parquet: panel, hierarchy, instances)]
  end
  subgraph Forecast["Forecast layer"]
    C --> D[Feature builder: lag, rolling, cal]
    D --> E1[Seasonal naive]
    D --> E2[LightGBM global]
    D --> E3[PyTorch TFT/DeepAR]
    E1 --> F[Raw base forecasts]
    E2 --> F
    E3 --> F
    F --> G[Hierarchy reconcile: bottom-up, OLS, MinTrace]
  end
  subgraph Decide["Optimisation layer"]
    G --> H[Newsvendor safety stock per node]
    G --> I[Zone volume prior]
    I --> J[OR-Tools VRPTW + routing savings]
    H --> K[Replenishment plan]
    J --> K
  end
  subgraph Measure["Measurement layer"]
    L[Demand-truth oracle from actuals] --> M[Simulator: baseline vs treatment]
    M --> N[Paired bootstrap + ablation]
    N --> O[(Savings report JSON)]
  end
  K --> M
  C --> L
  O --> P[FastAPI /v1/plan, /v1/savings]
  P --> Q[AWS: API Gateway + Lambda]
  C --> R[(S3 artifacts)]
```

## Tech stack

Python 3.11, pandas, numpy, statsmodels, LightGBM, scikit-learn, PyTorch (CPU wheels), OR-Tools routing solver, OSMnx, FastAPI, Pydantic v2, pytest, Docker, Docker Compose. AWS: API Gateway, Lambda, S3, CloudWatch, IAM. Training runs locally or on Kaggle's free notebook GPU quota; nothing GPU is deployed.

## Models, baselines, and rationale

1. **Seasonal naive (required baseline).** `y_hat[t+h] = y[t+h-7k]`, seasonal period 7 from weekly cycles in all three retail sets. Rationale: it is the metric denominator for MASE and the honest floor. If the deep model cannot beat it, there is no model, and the savings claim collapses with it.
2. **Gradient-boosted global model.** LightGBM with a single model across all series, lag features (7/14/28), rolling means, calendar and promo covariates, quantile objectives at 0.5/0.9/0.95. Rationale: strongest published performance on retail daily panels at negligible CPU cost, and quantile heads give the safety-stock distribution directly.
3. **Deep sequence model.** PyTorch Temporal Fusion Transformer (or DeepAR as fallback) with shared embeddings over store and family, 14-step direct multi-horizon output, quantile loss. Rationale: tests whether learned cross-series representations beat engineered lags, and provides probabilistic demand for the inventory layer. Expected to be within a few percent of LightGBM here; the value is the documented comparison, not a win.
4. **Hierarchical reconciliation.** Bottom-up, top-down, Optimal Reconstruction, and MinTrace on the reconciled residuals. Rationale: operational plans must add up across store, city, and region; the ablation shows whether reconciliation earns its complexity.
5. **OR-Tools VRPTW solver.** Routing library with `AddVariableDistance`/dimension time callbacks, capacity dimension from predicted drop volume, time-window dimensions, first-unsolution-heuristic plus parallel `guiding_local_search`, and a fixed 15-second time limit per instance. Rationale: industry-standard metaheuristics with published best-known solutions to gap against. Baselines: nearest-neighbour construction and cluster-first-route-second, both dispatched without time-window awareness.
6. **Inventory policy.** Order-up-to level `S = quantile(forecast dist, 1 - stockout_target)` from newsvendor critical ratio, with holding and shortage costs from the cost model. Rationale: converts forecast distribution into an executable plan and makes the forecast's calibration, not just its point accuracy, financially visible.

## Evaluation metrics, error analysis, success targets

All numbers below are **targets**, not achieved results.

**Forecast (rolling-origin, 56 origins x 14 days, computed per series then averaged, plus volume-weighted):**
- MASE target: seasonal naive < 1.00, LightGBM < 0.90, deep < 0.88.
- WAPE target: < 25 percent aggregate; < 30 percent for the long-tail decile.
- Pinball loss at 0.9 quantile; PIT histogram flatness; coverage of the 90 percent interval within 85-95 percent (calibration drives safety stock).
- Error analysis by slice: store size decile, family, weekday, promo week, zero-sales day, and forecast horizon step. Report which slices the deep model wins and which it loses, and the top 20 worst-series list with a one-line diagnosis each.

**Reconciliation:** WAPE before vs after at every aggregation level, plus incoherence (max absolute disagreement between a node and its children's sum) driven to zero by construction and reported anyway.

**Routing:**
- Optimality gap: vehicles and total distance vs SINTEF best-known solutions on the 12 Solomon R/C/RC 100-customer instances. Target: within 5 percent on distance and no extra vehicle on at least 9 of 12, at a 15-second limit.
- Minutes per stop on the OSM pilot city: simulated courier-minutes divided by completed drops. Target: 15 percent reduction versus nearest-neighbour baseline.
- Feasibility rate 100 percent (hard constraint, reported first), time-window violation count = 0, solve latency p95 under 15 seconds for 200 stops.

**Savings (the core deliverable):** see `docs/evaluation-plan.md`. Headline metrics are cost avoidance per 1,000 orders, split into inventory and routing components, each with a 95 percent paired bootstrap interval over origin days, plus the ablation table. **Every figure is labelled simulated.**

## Deployment design

- **Read path:** API Gateway REST endpoint -> Lambda handler -> S3 (model artifacts and precomputed plans). p95 target under 400 ms for plan retrieval; the handler never solves a VRP synchronously.
- **Write path:** nightly batch. Forecasting and solving run in Docker locally; artifacts are uploaded to S3 and the API flips a pointer. Chosen over always-on compute because the free allowance does not cover 24/7 CPU for a nightly job.
- **Latency budget:** feature build plus inference for 54 stores x 3,049 families x 14 days fits in one Lambda invocation only if the series set is sharded; design is 15-minute shards under 400,000 GB-s, with local execution as the fallback and a stated shard-count limit.
- **Cost ceilings (service, ceiling, what happens on overflow):**

| AWS service | Free allowance | Overflow decision |
|---|---|---|
| Lambda | 1,000,000 requests + 400,000 GB-s per month, always free | Batch training does not fit; stays in local Docker |
| API Gateway (REST) | 1,000,000 calls per month | Local `uvicorn` in Compose |
| S3 | ~5 GB standard plus request ceiling under the legacy 12-month tier; under the post-2025-07-15 credit model it draws on the account's USD 100 credit | Local MinIO container; artifact pruning policy |
| CloudWatch Logs | ~5 GB ingestion per month | Local log rotation; sampled logging in cloud |
| SQS | 1,000,000 requests per month | Local Redis queue |
| DynamoDB | 25 GB plus 25 RCUs and 25 WCUs, always free | Local DynamoDB Local container |
| EC2 / ECS Fargate / SageMaker | No permanent free tier; new accounts get USD 100 (up to 200) in credits valid for 6 months, old accounts retain time-limited 12-month EC2/RDS hours | Training and multi-hour solving run locally on CPU or Kaggle's free notebook GPU quota; upgrade path is Fargate or `ml.g5.2xlarge` on credits, off by default behind a Terraform flag |

  Accounts opened after 15 July 2025 fall under the credit-based Free Plan rather than 12-month free EC2/RDS/S3, so the design assumes local Docker is primary and AWS is the serving surface. Confirm current ceilings in the billing console before relying on them, and set a USD 5 monthly billing alarm as the hard stop.
- **Monitoring:** data-quality checks (feature null rate, unseen store/family keys), drift (population stability index on lag features vs the training window), forecast health (weekly WAPE against the naive floor), solver health (feasibility rate, p95 solve time, gap proxy), and cost (invocations, GB-s, credits consumed). Dashboards are CloudWatch metrics plus a static report page built by `make report`; no always-on Grafana.

## Risks, failure modes, mitigations

| Risk | Mitigation |
|---|---|
| Self-serving baseline: the author wrote both policies, so savings may be an artefact of a weak strawman | Baseline is the published, textbook policy (seasonal-naive demand plus nearest-neighbour dispatch), versioned and frozen before treatment development; ablation table published |
| Sim-to-real gap: no fleet, no GPS, no fuel data | Savings framed as modelled cost avoidance; sensitivity band at plus/minus 30 percent on every unit cost; solver validated on external benchmarks instead |
| Retail sales used as a proxy for on-demand delivery demand | State the substitution explicitly; add a peak-hour concentration stress test on the Favorita `transactions` series |
| Free-tier overrun from batch jobs | Local Docker is the default execution surface; deploy step is a separate opt-in target with a billing alarm |
| Deep model fails to beat LightGBM | Acceptable and reported; the comparison is the deliverable |
| Reconciliation makes point forecasts worse | Publish both reconciled and unreconciled; the plan-usefulness argument is stated separately from accuracy |
| Data leakage across rolling origins | Feature builder asserts every input timestamp is strictly before the origin; CI runs a leakage test |
| VRPTW infeasibility on dense windows | Emergency-vehicle-style slack dimension; report infeasible stop count instead of silently dropping demand |
| Single-city geography limits generalisation | Two pilot geographies if time permits; otherwise declare the scope as a limitation |

## Week-by-week plan

**Week 1 - Data and honest floor.** Kaggle/UCI ingest with `scripts/audit.py`; panel normalisation into Parquet; hierarchy definition for Favorita (family / store / city / region); feature builder with leakage assertions; seasonal-naive and MA/Theta baselines; MASE/WAPE harness; rolling-origin runner. Exit: baseline report on 56 origins committed, tests green.

**Week 2 - Forecast and reconcile.** LightGBM global model with three quantile heads; reconciliation implementations (bottom-up, top-down, OLS, MinTrace); slice-level error analysis; PyTorch TFT or DeepAR if week 1 finished early, otherwise documented as descoped. Exit: forecast leaderboard plus reconciliation ablation.

**Week 3 - Optimisation.** Solomon instance loader; OR-Tools VRPTW model with capacity and time dimensions; nearest-neighbour and cluster-first baselines; gap report against SINTEF best-known solutions; OSM pilot-city travel matrix; newsvendor replenishment from quantile forecasts. Exit: feasible routes under 15 seconds for 200 stops plus a validated gap table.

**Week 4 - Counterfactual measurement.** Simulator with demand-truth oracle; policy interface so baseline and treatment share the engine; cost model config; paired bootstrap and ablation; sensitivity sweeps; `make report` producing the JSON and markdown savings page. Exit: headline savings with intervals and the explicit "simulated" label in every artifact.

**Week 5 - Serve, harden, publish.** FastAPI endpoints (`/v1/plan`, `/v1/savings`, `/v1/health`), Docker Compose, Lambda and API Gateway packaging with S3 artifact pointer, CloudWatch alarms and the USD 5 budget cap, README rewrite against real target-vs-actual tables, demo notebook, 5-minute walkthrough video, and the limitation section written last and left in.

## Repository layout

```
qcommerce-demand-routing/
  README.md                  this specification
  LICENSE                    MIT
  Makefile                   data, train, reconcile, route, simulate, report, test, up
  Dockerfile                 image for API plus batch entrypoints
  docker-compose.yml         api, batch, minio, redis
  pyproject.toml             package metadata, ruff/mypy/pytest config
  requirements.txt           runtime pins
  .env.example               AWS + Kaggle + cost-model knobs
  docs/
    architecture.md          component contracts and data contracts
    evaluation-plan.md       counterfactual definition, held-out protocol, honesty rules
  data/                      raw/ processed/ instances/ (gitignored)
  notebooks/                 EDA, error analysis, savings walkthrough
  scripts/                   audit.py, fetch.sh, download.py, solve_bench.py
  src/qcommerce/
    config.py schemas.py     settings and Pydantic contracts
    forecast/                naive.py gbm.py deep.py features.py metrics.py backtest.py
    hierarchy/               tree.py reconcile.py
    optimise/                vrp.py inventory.py travel_matrix.py
    simulator/               engine.py policies.py demand_truth.py
    savings/                 cost_model.py counterfactual.py report.py
    api/                     app.py handlers.py
  tests/                     pytest suites named after behaviours
  infra/                     optional Terraform for Lambda + API GW + alarms
```

## Resume bullets

- Built a hierarchical quick-commerce demand and dispatch system (LightGBM quantile plus PyTorch deep forecaster with MinTrace reconciliation, OR-Tools VRPTW) that reduced simulated cost per 1,000 orders by a modelled 11-14 percent with 95 percent paired-bootstrap intervals, and forecast WAPE to a target below 25 percent against a seasonal-naive floor of 1.00 MASE across 56 rolling-origin folds on two public retail panels.
- Designed the savings measurement framework end to end: frozen counterfactual policy, demand-truth oracle replayed from realised sales, component ablation separating forecast, reconciliation, and routing contributions, plus plus/minus-30 percent cost-model sensitivity; validated the routing layer to a target within 5 percent of published Solomon VRPTW best-known solutions, and disclosed the simulated-versus-observed boundary in the API payload and monitoring dashboards.

Targets above are design goals, not observed production results, and the bullets state "simulated" for that reason.

## Stretch goals

- Online re-optimisation: interrupt-driven route repair when an order lands mid-route, measured as minutes-per-stop retained versus full re-solve.
- Intermittent-demand layer on UCI Online Retail II and Favorita SKU data with Croston/SBA versus the quantile GBM, scored on service level rather than MASE.
- Multi-depot MDVRP across dark stores with fleet rebalancing, benchmarked on published multi-depot instances.
- Conformal prediction intervals with marginal coverage guarantees, replacing heuristic quantile calibration.
- Cross-learning forecast transfer to a cold-start store with 14 days of history, reported as an MASE penalty.
- Stochastic routing under forecast uncertainty: chance-constrained time windows driven by the predicted order-count distribution.
- Terraform module with a `terraform destroy`-on-teardown CI job so cloud spend is provably zero after the demo.
- Interactive dashboard reconciling each plan change to its predicted stockout and courier-minute delta.
