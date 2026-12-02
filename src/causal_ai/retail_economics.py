"""Transparent retention, acquisition and discount economics scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .profit_optimization import (
    allocate_contribution_budget,
    estimate_customer_contribution,
)


def build_retention_scenarios(
    customer_scores: pd.DataFrame,
    contribution_margin: float = 0.35,
    assumed_save_rate: float = 0.10,
    contact_cost: float = 0.25,
) -> pd.DataFrame:
    """Translate churn risk into a hypothetical retention scenario, not CATE."""
    required = {
        "probability_of_churn_90d",
        "predicted_revenue_if_repeat_90d",
    }
    missing = sorted(required.difference(customer_scores.columns))
    if missing:
        raise ValueError(f"Customer scores are missing columns: {missing}")
    values = np.asarray(
        [contribution_margin, assumed_save_rate, contact_cost], dtype=float
    )
    if not np.isfinite(values).all():
        raise ValueError("Economic assumptions must be finite")
    if not 0 < contribution_margin <= 1:
        raise ValueError("Contribution margin must be in (0, 1]")
    if not 0 <= assumed_save_rate <= 1:
        raise ValueError("Assumed save rate must be between 0 and 1")
    if contact_cost < 0:
        raise ValueError("Contact cost must be non-negative")

    result = customer_scores.copy().reset_index(drop=True)
    churn = pd.to_numeric(result["probability_of_churn_90d"], errors="coerce").to_numpy(float)
    value = pd.to_numeric(result["predicted_revenue_if_repeat_90d"], errors="coerce").to_numpy(float)
    if not (np.isfinite(churn).all() and np.isfinite(value).all()):
        raise ValueError("Customer score inputs must be finite")
    if np.any((churn < 0) | (churn > 1)) or np.any(value < 0):
        raise ValueError("Churn probabilities and conditional revenue must be non-negative and valid")

    scenario_incremental_revenue = churn * assumed_save_rate * value
    result["assumed_retention_save_rate"] = float(assumed_save_rate)
    result["contribution_margin_assumption"] = float(contribution_margin)
    result["contact_cost_assumption"] = float(contact_cost)
    result["scenario_incremental_revenue"] = scenario_incremental_revenue
    result["scenario_incremental_contribution"] = scenario_incremental_revenue * contribution_margin
    result["scenario_net_contribution"] = (
        result["scenario_incremental_contribution"] - contact_cost
    )
    result["scenario_roi"] = np.where(
        contact_cost > 0,
        result["scenario_net_contribution"] / contact_cost,
        np.nan,
    )
    result["evidence_type"] = "assumption_based_retention_scenario_not_causal_uplift"
    return result


def allocate_retention_budget(
    customer_scores: pd.DataFrame,
    budget: float,
    contribution_margin: float = 0.35,
    assumed_save_rate: float = 0.10,
    contact_cost: float = 0.25,
):
    """Allocate equal-cost retention contacts to positive expected scenario value."""
    scenarios = build_retention_scenarios(
        customer_scores,
        contribution_margin=contribution_margin,
        assumed_save_rate=assumed_save_rate,
        contact_cost=contact_cost,
    )
    enriched = estimate_customer_contribution(
        scenarios,
        uplift_col="scenario_incremental_revenue",
        contribution_margin=contribution_margin,
        contact_cost=contact_cost,
    )
    allocated = allocate_contribution_budget(
        enriched,
        budget=budget,
        conservative=False,
        minimum_net_contribution=0.0,
    )
    return {
        **allocated,
        "scenario_assumptions": {
            "contribution_margin": float(contribution_margin),
            "assumed_save_rate": float(assumed_save_rate),
            "contact_cost": float(contact_cost),
            "budget": float(budget),
        },
        "evidence_type": "assumption_based_retention_scenario_not_causal_uplift",
    }


def discount_break_even(
    contribution_margin: float,
    discount_rate: float,
) -> dict:
    """Return the order-volume lift required to offset a unit-price discount."""
    margin, discount = float(contribution_margin), float(discount_rate)
    if not np.isfinite([margin, discount]).all():
        raise ValueError("Margin and discount must be finite")
    if not 0 < margin <= 1:
        raise ValueError("Contribution margin must be in (0, 1]")
    if not 0 <= discount < 1:
        raise ValueError("Discount rate must be in [0, 1)")
    if discount >= margin:
        return {
            "feasible": False,
            "required_order_lift": None,
            "discount_rate": discount,
            "contribution_margin": margin,
            "interpretation": (
                "The discount consumes the assumed unit contribution margin; "
                "no finite order-volume lift can preserve the original contribution."
            ),
        }
    required_lift = discount / (margin - discount)
    return {
        "feasible": True,
        "required_order_lift": float(required_lift),
        "discount_rate": discount,
        "contribution_margin": margin,
        "interpretation": (
            "The demand lift is a break-even threshold only. The historical dataset "
            "does not identify causal price elasticity or discount response."
        ),
    }


def acquisition_unit_economics(
    predicted_90d_revenue: float,
    contribution_margin: float,
    lifetime_multiplier: float,
    acquisition_cost: float,
    target_ltv_cac: float = 3.0,
) -> dict:
    """Scenario-only acquisition affordability from a 90-day revenue proxy."""
    values = np.asarray(
        [predicted_90d_revenue, contribution_margin, lifetime_multiplier,
         acquisition_cost, target_ltv_cac],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("Acquisition assumptions must be finite")
    revenue, margin, multiplier, cac, target_ratio = values
    if revenue < 0 or cac < 0 or multiplier <= 0 or target_ratio <= 0:
        raise ValueError("Revenue/CAC must be non-negative and multipliers positive")
    if not 0 < margin <= 1:
        raise ValueError("Contribution margin must be in (0, 1]")
    scenario_lifetime_contribution = revenue * margin * multiplier
    allowable_cac = scenario_lifetime_contribution / target_ratio
    return {
        "predicted_90d_revenue": float(revenue),
        "contribution_margin_assumption": float(margin),
        "lifetime_multiplier_assumption": float(multiplier),
        "scenario_lifetime_contribution": float(scenario_lifetime_contribution),
        "acquisition_cost_assumption": float(cac),
        "target_ltv_cac": float(target_ratio),
        "allowable_cac_under_assumptions": float(allowable_cac),
        "scenario_ltv_cac": (
            float(scenario_lifetime_contribution / cac) if cac > 0 else None
        ),
        "evidence_type": "scenario_not_observed_customer_lifetime_value_or_cac",
    }
