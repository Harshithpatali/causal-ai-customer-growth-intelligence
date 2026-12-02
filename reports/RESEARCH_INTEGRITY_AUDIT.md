# Research integrity audit

The automated audit checks that the repository's public-facing evidence remains internally consistent. It verifies that the canonical spend ATE and AIPW estimates match their advanced-statistics sources, required numeric report values are finite, the historical final-test policy was not used for selection and was evaluated once, Phase 2 model selection and OOF diagnostics exclude the sealed test partition, any promotion gate is explicit, profit is not represented as observed, and the model card/README disclose the intended evidence hierarchy.

Run:

~~~bash
python scripts/audit_research_integrity.py --output /tmp/research_integrity_audit.json
~~~

This is a mechanical consistency and governance check. It cannot prove causal identification, absence of data leakage in every possible code path, estimator validity, or real-world profitability. It complements code review, synthetic validation and prospective randomized experiments.
