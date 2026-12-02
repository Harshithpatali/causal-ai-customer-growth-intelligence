"""Compatibility interface for the customer contribution optimizer.

New application code should import from :mod:`profit_optimization`. This
module is retained temporarily for callers of the original public function.
"""
from __future__ import annotations

from .profit_optimization import estimate_customer_contribution, allocate_contribution_budget


def optimize_budget(scored, budget, contact_cost=0.05, contribution_margin=0.4):
    """Legacy equal-contact-cost wrapper; returns the historical result keys."""
    enriched = estimate_customer_contribution(
        scored,
        uplift_col="estimated_incremental_spend",
        contribution_margin=contribution_margin,
        contact_cost=contact_cost,
    )
    result = allocate_contribution_budget(
        enriched, budget=budget, conservative=False, minimum_net_contribution=0.0
    )
    recommendations = result["recommendations"].copy()
    recommendations["modelled_incremental_revenue"] = recommendations[
        "estimated_incremental_revenue"
    ]
    recommendations["contact_cost"] = recommendations["contact_cost_assumption"]
    recommendations["expected_incremental_profit"] = recommendations[
        "expected_net_contribution"
    ]
    selected = recommendations.loc[
        recommendations["recommended_action"] == "CONTACT"
    ].copy()
    selected["recommended_action"] = "Send email (scenario)"
    recommendations.loc[
        recommendations["recommended_action"] == "CONTACT", "recommended_action"
    ] = "Send email (scenario)"
    recommendations.loc[
        recommendations["recommended_action"] == "DO_NOT_CONTACT", "recommended_action"
    ] = "Do not target (scenario)"
    return {
        **result,
        "recommendations": recommendations,
        "selected": selected,
        "gross_incremental_revenue": float(selected["modelled_incremental_revenue"].sum()),
        "expected_incremental_profit": result["expected_net_contribution"],
        "contribution_margin": float(contribution_margin),
        "contact_cost": float(contact_cost),
    }
