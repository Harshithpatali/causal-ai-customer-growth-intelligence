"""Scenario analysis translating randomized spend policy values into contribution."""
from __future__ import annotations

import math
import numpy as np


def build_economic_sensitivity(
    policy_spend_value: float,
    email_everyone_spend_value: float,
    email_nobody_spend_value: float,
    policy_contact_rate: float,
    margins=(0.20, 0.30, 0.40, 0.50),
    contact_costs=(0.00, 0.01, 0.02, 0.05, 0.10),
):
    """Build a transparent margin/contact-cost grid using a common IPW estimator.

    Spend policy values must all be on the same per-eligible-customer scale and
    estimated with the same policy-value estimator. This returns point scenarios,
    not profit confidence intervals or estimates of observed accounting profit.
    """
    values = np.asarray([
        policy_spend_value,
        email_everyone_spend_value,
        email_nobody_spend_value,
        policy_contact_rate,
    ], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Policy values and contact rate must be finite")
    if not 0 <= policy_contact_rate <= 1:
        raise ValueError("policy_contact_rate must be between zero and one")

    margin_values = [float(value) for value in margins]
    cost_values = [float(value) for value in contact_costs]
    if not margin_values or any(not np.isfinite(v) or not 0 < v <= 1 for v in margin_values):
        raise ValueError("margins must contain values in (0, 1]")
    if not cost_values or any(not np.isfinite(v) or v < 0 for v in cost_values):
        raise ValueError("contact_costs must contain finite non-negative values")

    rows = []
    for margin in margin_values:
        for cost in cost_values:
            model_net = (
                (policy_spend_value - email_nobody_spend_value) * margin
                - policy_contact_rate * cost
            )
            everyone_net = (
                (email_everyone_spend_value - email_nobody_spend_value) * margin
                - cost
            )
            rows.append({
                "contribution_margin": margin,
                "contact_cost_per_email": cost,
                "model_net_contribution_vs_no_email": float(model_net),
                "email_everyone_net_contribution_vs_no_email": float(everyone_net),
                "model_minus_email_everyone": float(model_net - everyone_net),
                "model_point_estimate_superior": bool(model_net > everyone_net),
                "status": "assumption_based_point_scenario_not_observed_profit",
            })

    break_even_cost = None
    if policy_contact_rate < 1.0 - 1e-12:
        # At equality: margin*(model spend - everyone spend) + (1-rate)*cost = 0.
        # If negative, targeting already has a spend disadvantage that no
        # non-negative contact cost can overcome at the supplied margin.
        reference_margin = float(np.median(margin_values))
        break_even_cost = (
            reference_margin
            * (email_everyone_spend_value - policy_spend_value)
            / (1.0 - policy_contact_rate)
        )

    superior_share = float(np.mean([row["model_point_estimate_superior"] for row in rows]))
    return {
        "rows": rows,
        "scenario_count": len(rows),
        "model_superior_scenario_share": superior_share,
        "break_even_contact_cost_at_median_margin": (
            float(break_even_cost) if break_even_cost is not None and math.isfinite(break_even_cost) else None
        ),
        "interpretation": (
            "The model policy is point-estimate superior only in scenarios marked true. "
            "This grid does not include uncertainty in policy values, margins or contact costs."
        ),
    }
