"""Run bootstrap rank-stability and treatment-effect interaction diagnostics."""
from __future__ import annotations

import argparse
import json

from causal_ai.data import load_data, validate_data
from causal_ai.feature_interactions import run_feature_interactions
from causal_ai.rank_stability import run_rank_stability


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--bootstrap", type=int, default=25)
    parser.add_argument("--estimators", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = load_data(args.data)
    validation = validate_data(frame)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")
    stability = run_rank_stability(
        frame, seed=args.seed, n_bootstrap=args.bootstrap,
        n_estimators=args.estimators,
        artifact_path="reports/learner_rank_stability.json",
    )
    interactions = run_feature_interactions(
        frame, artifact_path="reports/feature_interactions.json",
    )
    print(json.dumps({
        "rank_stability": stability,
        "joint_interaction_test": interactions["joint_interaction_test"],
        "top_interactions": sorted(
            interactions["interaction_terms"],
            key=lambda row: row["holm_adjusted_p_value"],
        )[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
