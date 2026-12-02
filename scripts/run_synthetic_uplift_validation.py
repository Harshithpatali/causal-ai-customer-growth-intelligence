"""Run a known-ground-truth Monte Carlo validation of the uplift learners."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_ai.simulation_validation import run_synthetic_uplift_validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--replications", type=int, default=5)
    parser.add_argument("--estimators", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--contact-fraction", type=float, default=0.20)
    parser.add_argument("--contribution-margin", type=float, default=0.40)
    parser.add_argument("--contact-cost", type=float, default=0.10)
    parser.add_argument("--output", default="reports/synthetic_uplift_validation.json")
    args = parser.parse_args()

    result = run_synthetic_uplift_validation(
        n=args.n,
        replications=args.replications,
        n_estimators=args.estimators,
        seed=args.seed,
        contact_fraction=args.contact_fraction,
        contribution_margin=args.contribution_margin,
        contact_cost=args.contact_cost,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary = result["summary_across_independent_replications"]
    print(json.dumps({
        "output": str(output),
        "selection_frequency": result["selection_frequency"],
        "mean_spearman": summary["spearman_rank_correlation"]["mean"],
        "mean_cate_rmse": summary["cate_rmse"]["mean"],
        "mean_oracle_regret": summary["oracle_regret"]["mean"],
        "mean_ate_ci_coverage": summary["ate_ci_coverage_rate"],
    }, indent=2))


if __name__ == "__main__":
    main()
