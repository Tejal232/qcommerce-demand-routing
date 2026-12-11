# Evaluation plan: the counterfactual, the held-out simulation, and what "measured" means

This document is the reason the project exists as an L4 artifact. Forecast accuracy is easy to report; a defensible savings number is not. Everything here is specified before implementation so the measurement cannot be tuned to a desired conclusion.

## 1. Two claims, two evidentiary standards

| Claim | Evidence class | Honest label |
|---|---|---|
| "Model X forecasts better than baseline Y" | Measured. Realised sales exist; out-of-sample error is computed against them under a leakage-free rolling origin. | `basis: measured` |
| "Solver Z produces shorter feasible routes than heuristic H" | Measured on public benchmark instances with published best-known solutions. | `basis: measured (benchmark)` |
| "This system saves N currency and M minutes per 1,000 orders" | Modelled. There is no fleet, no GPS trace, no fuel receipt, no driver, no real dark store. The delta is produced by a simulator whose demand truth is real and whose cost model is assumed. | `basis: simulated` |

No artifact in this repository is allowed to state a savings figure without the third label. The report renderer rejects the payload if `basis` is missing, and the README repeats the caveat.

## 2. The counterfactual

A counterfactual is only meaningful if the worlds differ in exactly one place. The protocol fixes everything except the decision policy.

Identical across arms:

- the demand-truth stream (realised units per store-day from the held-out window, same seed, same order timestamps);
- the network topology (depot locations, node set, vehicle fleet size and capacity);
- the travel-time matrix (same cache, same version key);
- the cost model (same unit costs, same lead times, same holding and shortage rates);
- the random-number seed and the origin calendar;
- the simulator engine, step order, and tie-breaking rules.

Different across arms:

- how future demand is estimated (trailing 7-day mean versus reconciled quantile forecast);
- how stock is chosen (fixed percentage uplift versus newsvendor critical ratio);
- how couriers are dispatched (nearest-neighbour within a static zone versus time-window-aware VRPTW with volume-driven cluster radii).

Arms:

- `B0` frozen baseline: trailing-mean demand, lot-for-lot plus 20 percent uplift, nearest-neighbour dispatch. This is the textbook, pre-intelligence policy, deliberately not a strawman and frozen in git before any treatment code is written.
- `T_full` the whole system.
- `A_forecast_only` treatment inventory policy on `B0` dispatch: isolates the forecasting contribution.
- `A_route_only` `B0` inventory with treatment dispatch: isolates the routing contribution.
- `A_no_reconcile` treatment without hierarchical reconciliation: tests whether reconciliation earns its complexity.
- `A_deep_not_gbm` swaps the forecast model, holding everything else fixed.

The ablation table is the deliverable, not the headline. A headline saving that cannot be decomposed into which component bought it is not engineering.

## 3. Held-out protocol

- **Temporal split.** For each dataset, the last 56 calendar days form the evaluation region. A model may only ever be fit on data strictly before its origin day; the feature builder asserts `max(feature_ds) < origin` and CI has a dedicated leakage test that plants a future timestamp and expects a raise.
- **Rolling origin.** 56 origins, 14-day horizon, refit every origin for the naive baseline and every 7 origins for the learned models (cost-bounded, stated as a limitation).
- **No resampling of the evaluation region.** The paired bootstrap in section 5 resamples origin-days for the interval estimate of a fixed simulated difference; it does not manufacture additional held-out data.
- **Frozen thresholds.** Success targets in the README were written before any model was trained. If a target is missed, the report says so.

## 4. Metrics

Forecast, per series and volume-weighted, plus per slice:

- **MASE** (scale-free, comparable across series; naive floor is exactly 1.0 by construction).
- **WAPE** (operations-readable; volume-weighted so it matches how a planner thinks).
- **RMSSE** as a secondary scale-free check.
- **Pinball loss at 0.5 / 0.9 / 0.95**, **90-percent interval coverage**, and **PIT histogram**: the inventory policy consumes quantiles, so calibration is a first-class metric, not a nicety.

Reconciliation:

- WAPE before versus after at each level;
- incoherence (max absolute disagreement between a node and the sum of its children);
- sign-preservation rate, because reconciled negative demand is a bug an operator will find.

Routing:

- feasibility rate and time-window violations (must be zero, reported before any cost claim);
- **optimality gap** versus SINTEF best-known solutions on the 12 Solomon R/C/RC 100-customer instances, on both vehicle count and distance;
- solve latency p95 at a fixed 15-second limit;
- **minutes per stop** on the OSM pilot city, defined as simulated courier-minutes (drive plus service plus wait) divided by completed drops.

Savings:

- cost avoidance per 1,000 orders, split into inventory and routing;
- stockout-hours avoided; lost units recovered;
- courier-minutes per completed drop, delta versus `B0`;
- vehicles required for the same volume.

## 5. Interval estimation

Differences are computed pairwise per origin-day, so common-calendar variation cancels. Then a stratified paired bootstrap (by weekday) at 10,000 resamples gives percentile 95-percent intervals. Report median, interval, and the fraction of resamples where the delta flips sign. A savings claim whose sign flips in more than 2.5 percent of resamples is reported as inconclusive, not as a win.

Sensitivity: every unit cost in the model is swept at 0.7x, 1.0x, 1.3x independently and jointly. The headline is quoted with the widest band that keeps the sign stable, and the breakeven value of each cost parameter is published (the point at which the saving vanishes). A savings figure that survives only at one exact cost assumption is a modelling artifact and is labelled as such.

## 6. Threats to validity

Written into the README, not buried here.

1. **Retail sales as a demand proxy.** Favorita and Rossmann record in-store purchases, not 15-minute delivery orders. Peak-hour concentration, substitution, and delivery-radius structure differ. Partial mitigation: a stress test that re-times demand into 30-minute buckets and re-runs dispatch. Limitation: the routing magnitudes remain unvalidated against delivery data.
2. **Author-written baseline.** The same person coded both policies, which invites an unfairly weak comparator. Mitigations: `B0` is a published textbook policy, committed and tagged before treatment development; the ablation table shows monotone component contributions; the baseline is not given a worse travel matrix or a stricter fleet.
3. **Sim-to-real gap.** Euclidean or OSM-derived travel times ignore traffic, parking, building access, and handover time. Mitigation: service-time distribution swept; reported in minutes rather than currency where possible.
4. **Cost model is assumed.** Holding rate, shortage penalty, and courier minute-rate are config values. Mitigation: breakeven analysis, and all money figures are reported alongside unit-free metrics so a reader with different costs can re-derive them.
5. **Censored demand.** Observed sales undercount true demand when stock is out. Mitigation: evaluation restricted to periods with stock availability where the dataset marks it, plus an explicit censoring-discussion; never presented as solved.
6. **Single geography and single fleet size.** Generalisation is claimed only within the tested instance families.
7. **Free-tier constraints on refit frequency.** Coarser refits than a production system would use; stated as a design constraint, not hidden as an optimisation.

## 7. What the reader is allowed to conclude

Defensible: this engineer can build a hierarchical forecast, reconcile it, turn quantiles into an executable replenishment policy, solve a VRPTW to within a few percent of published best-known solutions, and - the hard part - design a measurement framework with a frozen counterfactual, an ablation, confidence intervals, sensitivity bands, and an explicit statement of what was not observed.

Not defensible: that any real delivery operation saved money using this system. No fleet was involved. Anyone who reads the README and is confused about that is reading it wrong, and the README should be rewritten.
