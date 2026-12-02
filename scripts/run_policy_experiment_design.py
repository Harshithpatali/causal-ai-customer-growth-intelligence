"""Freeze the candidate targeting model and write experiment design artifacts."""
from __future__ import annotations

import argparse

from causal_ai.data import load_data
from causal_ai.policy_experiment_design import (
    build_experiment_design,
    freeze_candidate_policy,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contact-fraction", type=float, default=2 / 3)
    args = parser.parse_args()

    data = load_data()
    spec = freeze_candidate_policy(
        data,
        seed=args.seed,
        contact_fraction=args.contact_fraction,
    )
    design = build_experiment_design(data, spec)
    print(f"Frozen candidate: {spec['policy_version']}")
    print(f"Model SHA-256: {spec['model_sha256']}")
    print("Experiment protocol: reports/prospective_policy_experiment_protocol.md")
    print(f"Power scenarios: {len(design['power_scenarios']['scenarios'])}")


if __name__ == "__main__":
    main()
