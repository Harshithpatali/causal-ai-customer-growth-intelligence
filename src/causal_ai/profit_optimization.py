"""Customer-level contribution estimation and constrained budget allocation."""
from __future__ import annotations
import numpy as np
import pandas as pd


def estimate_customer_contribution(scored, uplift_col="estimated_incremental_spend",
                                  contribution_margin=0.4, contact_cost=0.05,
                                  uplift_lower_col=None, uplift_upper_col=None):
    """Convert predicted incremental spend to scenario contribution.

    Margin and contact cost can be scalars or column names. Optional uplift
    bounds are modelled estimates, not observed individual treatment effects.
    """
    if uplift_col not in scored:
        raise ValueError(f"Missing uplift column: {uplift_col}")
    frame = scored.copy().reset_index(drop=True)
    uplift = pd.to_numeric(frame[uplift_col], errors="coerce").to_numpy(float)
    if not np.isfinite(uplift).all():
        raise ValueError("Uplift predictions must be finite")

    def values(value, label):
        if isinstance(value, str):
            if value not in frame:
                raise ValueError(f"Missing {label} column: {value}")
            result = pd.to_numeric(frame[value], errors="coerce").to_numpy(float)
        else:
            result = np.full(len(frame), float(value))
        if not np.isfinite(result).all():
            raise ValueError(f"{label} values must be finite")
        return result

    margin = values(contribution_margin, "contribution margin")
    cost = values(contact_cost, "contact cost")
    if np.any((margin < 0) | (margin > 1)):
        raise ValueError("Contribution margin must be between 0 and 1")
    if np.any(cost < 0):
        raise ValueError("Contact cost must be non-negative")
    if uplift_lower_col is None:
        lower = uplift.copy()
    else:
        if uplift_lower_col not in frame:
            raise ValueError(f"Missing uplift lower-bound column: {uplift_lower_col}")
        lower = pd.to_numeric(frame[uplift_lower_col], errors="coerce").to_numpy(float)
        if not np.isfinite(lower).all():
            raise ValueError("Uplift lower bounds must be finite")
    if uplift_upper_col is not None:
        if uplift_upper_col not in frame:
            raise ValueError(f"Missing uplift upper-bound column: {uplift_upper_col}")
        upper = pd.to_numeric(frame[uplift_upper_col], errors="coerce").to_numpy(float)
        if not np.isfinite(upper).all() or np.any(lower > upper):
            raise ValueError("Uplift interval bounds must be finite and ordered")
        frame["uplift_upper_bound"] = upper

    frame["estimated_incremental_revenue"] = uplift
    frame["contribution_margin_assumption"] = margin
    frame["contact_cost_assumption"] = cost
    frame["expected_incremental_contribution"] = uplift * margin
    frame["expected_net_contribution"] = uplift * margin - cost
    frame["lower_bound_net_contribution"] = lower * margin - cost
    frame["risk_adjusted_eligible"] = frame["lower_bound_net_contribution"] > 0
    frame["uses_modelled_uplift_interval"] = uplift_lower_col is not None
    return frame


def allocate_contribution_budget(scored, budget, max_contacts=None,
                                 conservative=True, minimum_net_contribution=0.0):
    """Allocate budget; equal-cost selection is optimal, variable-cost is greedy."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and non-negative")
    if not np.isfinite(minimum_net_contribution):
        raise ValueError("Minimum net contribution must be finite")
    if max_contacts is not None and (not isinstance(max_contacts, int) or max_contacts < 0):
        raise ValueError("max_contacts must be a non-negative integer or None")
    required = {"expected_net_contribution", "lower_bound_net_contribution", "contact_cost_assumption"}
    missing = sorted(required.difference(scored.columns))
    if missing:
        raise ValueError(f"Missing contribution columns: {missing}")
    frame = scored.copy().reset_index(drop=True)
    net = pd.to_numeric(frame["expected_net_contribution"], errors="coerce").to_numpy(float)
    lower = pd.to_numeric(frame["lower_bound_net_contribution"], errors="coerce").to_numpy(float)
    cost = pd.to_numeric(frame["contact_cost_assumption"], errors="coerce").to_numpy(float)
    if not (np.isfinite(net).all() and np.isfinite(lower).all() and np.isfinite(cost).all()):
        raise ValueError("Net contribution, lower bound and cost must be finite")
    if np.any(cost < 0):
        raise ValueError("Contact costs must be non-negative")
    eligibility_value = lower if conservative else net
    eligible = np.flatnonzero(eligibility_value > minimum_net_contribution)
    if len(eligible) == 0 or budget == 0 or max_contacts == 0:
        chosen = np.array([], dtype=int)
        strategy = "no_eligible_customers"
    elif np.allclose(cost[eligible], cost[eligible][0]):
        order = eligible[np.argsort(-net[eligible], kind="stable")]
        unit_cost = float(cost[eligible][0])
        capacity = len(order) if unit_cost == 0 else int(np.floor((budget + 1e-12) / unit_cost))
        if max_contacts is not None:
            capacity = min(capacity, max_contacts)
        chosen = order[:capacity]
        strategy = "exact_sort_equal_cost"
    else:
        ratio = np.divide(net[eligible], cost[eligible],
                          out=np.full(len(eligible), np.inf), where=cost[eligible] > 0)
        order = eligible[np.argsort(-ratio, kind="stable")]
        chosen_list, spent = [], 0.0
        for pos in order:
            if max_contacts is not None and len(chosen_list) >= max_contacts:
                break
            if spent + cost[pos] <= budget + 1e-12:
                chosen_list.append(int(pos))
                spent += float(cost[pos])
        chosen = np.asarray(chosen_list, dtype=int)
        strategy = "greedy_net_contribution_per_cost"
    selected_mask = np.zeros(len(frame), dtype=bool)
    selected_mask[chosen] = True
    frame["recommended_action"] = np.where(selected_mask, "CONTACT", "DO_NOT_CONTACT")
    selected = frame.iloc[chosen].copy()
    marketing_cost = float(cost[chosen].sum())
    expected_net = float(net[chosen].sum())
    contribution = float(selected["expected_incremental_contribution"].sum()) if len(selected) else 0.0
    return {
        "recommendations": frame, "selected": selected,
        "customers_targeted": int(len(chosen)), "marketing_cost": marketing_cost,
        "expected_incremental_contribution": contribution,
        "expected_net_contribution": expected_net, "expected_incremental_profit": expected_net,
        "budget": float(budget), "unused_budget": float(max(0.0, budget - marketing_cost)),
        "allocation_strategy": strategy, "conservative": bool(conservative),
        "eligibility_basis": "lower-bound net contribution > threshold" if conservative else "point-estimate net contribution > threshold",
        "profitability_status": "scenario estimate; not observed profit",
    }
