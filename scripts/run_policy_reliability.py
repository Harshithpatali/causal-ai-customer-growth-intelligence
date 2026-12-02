"""Run subgroup policy and uplift-ranking reliability checks."""
from __future__ import annotations

import argparse

from causal_ai.data import load_data
from causal_ai.policy_reliability import run_policy_reliability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--contact-fraction", type=float, default=2 / 3)
    parser.add_argument("--output", default="reports/policy_reliability.json")
    args = parser.parse_args()

    data = load_data()
    result = run_policy_reliability(
        data,
        seed=args.seed,
        n_bootstrap=args.bootstrap,
        contact_fraction=args.contact_fraction,
        artifact_path=args.output,
    )
    stability = result["ranking_stability"]
    print(f"Saved policy reliability report to {args.output}")
    print(f"Mean rank correlation: {stability['mean_spearman_with_point_ranking']:.3f}")
    print(f"Mean top-budget overlap: {stability['mean_top_budget_jaccard']:.3f}")


if __name__ == "__main__":
    main()
