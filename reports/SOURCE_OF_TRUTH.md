# Results source of truth

## Canonical output

Generate the single machine-readable portfolio snapshot with:

```bash
python scripts/build_authoritative_results.py
```

The generated `reports/authoritative_results.json` consolidates:
- `reports/advanced_statistics.json` for randomized ATEs, AIPW, and balance diagnostics;
- `reports/repeated_seed_benchmark.json` for repeated-split stability;
- `reports/benchmark_reconciliation.json` for cross-fitted policy comparisons;
- `reports/spend_prediction.json` for standalone spend-prediction metrics.

The registry checks the difference-in-means/AIPW spend estimates and independently recomputes the policy-superiority flag from reported IPW and DR confidence intervals. Rebuild the cross-fit evaluation and reconciliation before rebuilding this snapshot whenever upstream benchmarks change.

## Document synchronization

- README: methodology scope, caveats and links to the generated reports.
- `docs/DECISION_BRIEF.md`: stakeholder decision and executive figures; figures must be read from `authoritative_results.json`.
- `reports/model_card.md`: intended use, model and estimator scope, canonical evidence and risks.
- `reports/IDENTIFICATION_AND_LIMITATIONS.md`: identification assumptions, implemented estimators and unresolved limitations.
- `reports/full_evaluation.md`: detailed estimator-specific tables generated from benchmark-level JSONs by `scripts/update_evaluation_reports.py`.

Do not manually type executive metric values into stakeholder documents. Rebuild the decision brief and model card after regenerating the canonical JSON:

```bash
python scripts/build_authoritative_results.py
python scripts/build_executive_documents.py
python scripts/update_evaluation_reports.py
```

The executable document generator reads the authoritative JSON and formats the executive figures directly; the detailed full evaluation report remains generated from benchmark-level reports.

## Current interpretation

- The pooled randomized email assignment increased average spend by approximately $0.597 per customer; the 95% interval is approximately $0.376 to $0.817.
- Cross-fitted AIPW spend ATE is approximately $0.593880, with uncertainty available in `reports/advanced_statistics.json`.
- No tested targeting policy demonstrated superiority over email-everyone over the evaluated grid.
- Spend-prediction MAE is modestly lower than the training-mean baseline, while RMSE is marginally worse and R-squared is approximately zero.
- Contact costs and contribution margins are not measured; scenario net contribution is not realized profit.

Repeated splits are not independent replication. Bootstrap intervals condition on fitted/out-of-fold predictions and do not include full model-refit or model-selection uncertainty.
