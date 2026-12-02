import hashlib
import json

import numpy as np
import pandas as pd

from causal_ai.policy_experiment_design import (
    _sample_size_per_arm,
    build_experiment_design,
    freeze_candidate_policy,
)


def _mini_dataset(n=180, seed=31):
    rng = np.random.default_rng(seed)
    arms = np.resize(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    rng.shuffle(arms)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": rng.choice(["1) 0-100", "2) 100-200"], n),
        "history": rng.gamma(2, 50, n),
        "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural"], n),
        "newbie": rng.integers(0, 2, n),
        "channel": rng.choice(["Web", "Phone"], n),
        "segment": arms,
        "spend": rng.gamma(1.5, 2, n) * (rng.random(n) > 0.5),
    })


def test_sample_size_increases_for_smaller_effect():
    assert _sample_size_per_arm(2.0, 0.25) > _sample_size_per_arm(2.0, 0.5)


def test_freeze_policy_and_build_three_arm_protocol(tmp_path):
    data = _mini_dataset()
    model_path = tmp_path / "candidate.joblib"
    spec_path = tmp_path / "frozen_policy_spec.json"
    design_path = tmp_path / "policy_experiment_design.json"
    protocol_path = tmp_path / "protocol.md"

    spec = freeze_candidate_policy(
        data, model_path=model_path, spec_path=spec_path, seed=7
    )
    design = build_experiment_design(
        data, spec, json_path=design_path, protocol_path=protocol_path
    )

    assert model_path.exists()
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == spec["model_sha256"]
    assert json.loads(spec_path.read_text())["policy_version"] == spec["policy_version"]
    assert len(design["arms"]) == 3
    assert design["primary_outcome"]["name"] == "Incremental contribution margin per eligible customer"
    assert design["power_scenarios"]["status"] == "illustrative_only_not_valid_for_contribution_margin_power"
    assert len(design["power_scenarios"]["scenarios"]) == 3
    assert protocol_path.exists()
    assert "not a profit proxy" in protocol_path.read_text()
