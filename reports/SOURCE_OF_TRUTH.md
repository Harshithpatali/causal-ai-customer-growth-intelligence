# Methodology and results source of truth

## Authority and source hierarchy

This repository separates methodological definitions from machine-readable evidence:

1. **Methodology and identification:** [`IDENTIFICATION_AND_LIMITATIONS.md`](IDENTIFICATION_AND_LIMITATIONS.md) defines the estimand, assumptions, implemented estimators, allocation objective and interpretation limits.
2. **Canonical numeric registry:** [`authoritative_results.json`](authoritative_results.json) is the portfolio-facing source for executive metrics and decision flags.
3. **Estimator-level audit trail:** benchmark JSONs and [`full_evaluation.md`](full_evaluation.md) preserve more detailed estimator-specific results.
4. **Human-facing summaries:** [README](../README.md), [decision brief](../docs/DECISION_BRIEF.md) and [model card](model_card.md) summarize the methodology and evidence. They must not create alternative numeric sources.

## Reproducible build sequence

The canonical registry is generated from upstream evidence. Rebuild upstream benchmark results first whenever code, data, model settings or evaluation procedures change:

```bash
python scripts/run_benchmark_reconciliation.py
python scripts/build_authoritative_results.py
python scripts/build_executive_documents.py
python scripts/update_evaluation_reports.py
```

The generated `reports/authoritative_results.json` consolidates:

- `reports/advanced_statistics.json` for randomized ATEs, AIPW and balance diagnostics;
- `reports/repeated_seed_benchmark.json` for repeated-split stability;
- `reports/benchmark_reconciliation.json` for cross-fitted policy comparisons;
- `reports/spend_prediction.json` for standalone spend-prediction metrics.

The registry validates agreement between difference-in-means and AIPW spend estimates within a configured tolerance and recomputes the policy-superiority flag from reported IPW and DR confidence intervals. Rebuild the cross-fit evaluation and reconciliation before rebuilding this snapshot whenever upstream benchmarks change.

## Document synchronization contract

- **README:** project scope, links, research conclusion and dashboard map.
- **Decision brief:** stakeholder decision and numeric figures generated from the canonical registry.
- **Model card:** intended use, model/estimator scope, canonical evidence and risks.
- **Identification and limitations:** methodology, assumptions, implemented estimators, optimizer semantics and limitations.
- **Full evaluation:** detailed estimator-specific tables generated from benchmark-level JSONs.

Do not manually type new executive metric values into stakeholder documents. Use:

```bash
python scripts/build_authoritative_results.py
python scripts/build_executive_documents.py
python scripts/update_evaluation_reports.py
```

The document generator should render the decision brief and model card directly from the authoritative JSON. The full evaluation report remains tied to benchmark-level outputs because it contains detailed estimator-specific tables.

## Canonical current interpretation

The current registry records:

- Pooled email assignment increased average spend by **$0.5967960667 per customer** (95% CI **[$0.3761852702, $0.8174068633]**).
- Cross-fitted AIPW spend ATE is **$0.5938800402 per customer**.
- No tested targeting policy demonstrated superiority over email-everyone over the evaluated grid.
- Spend-prediction MAE is modestly lower than the training-mean baseline, while RMSE is marginally worse and R-squared is approximately zero.
- Contact costs and contribution margins are not measured; scenario net contribution is not realized profit.

The randomized spend ATE and cross-fitted AIPW estimate are distinct estimators and should retain their full canonical precision when rendered. Repeated splits are not independent replication. Bootstrap intervals condition on fitted/out-of-fold predictions and do not include full model-refit or model-selection uncertainty.


## Synthetic ground-truth validation is a separate evidence stream

`scripts/run_synthetic_uplift_validation.py` runs Monte Carlo replications on newly generated randomized data with known CATE. Every replication has train, validation and test partitions; learner selection occurs on validation and evaluation occurs once on the independent test partition. Metrics include CATE rank correlation/calibration, policy regret against an oracle, IPW net-contribution bias and the difference between selected validation and test values.

Synthetic metrics must never be merged into `reports/authoritative_results.json` or described as findings from Hillstrom. They validate estimator behaviour under a declared simulation only. Hillstrom remains the sole source for historical experimental estimates.

## Research integrity audit

Run `python scripts/audit_research_integrity.py --output /tmp/research_integrity_audit.json` to validate canonical ATE/AIPW agreement, report finiteness, holdout sealing, promotion-gate consistency, the absence of observed profit claims and documentation invariants. CI runs this after rebuilding the canonical results registry. The audit is a consistency check; it is not a substitute for reviewing the design or estimator implementations.
