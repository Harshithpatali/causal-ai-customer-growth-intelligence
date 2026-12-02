"""Customer-level contribution estimation and exact budget allocation."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def estimate_customer_contribution(
    scored,
    uplift_col="estimated_incremental_spend",
    contribution_margin=0.4,
    contact_cost=0.05,
    uplift_lower_col=None,
    uplift_upper_col=None,
):
    """Convert modelled incremental spend to an assumption-based contribution.

    Margin and contact cost may be scalars or column names. Optional uplift
    bounds are modelled uncertainty inputs, not observed individual effects.
    """
    if uplift_col not in scored:
        raise ValueError(f"Missing uplift column: {uplift_col}")
    frame = scored.copy().reset_index(drop=True)
    uplift = pd.to_numeric(frame[uplift_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(uplift).all():
        raise ValueError("Uplift predictions must be finite")

    def values(value, label):
        if isinstance(value, str):
            if value not in frame:
                raise ValueError(f"Missing {label} column: {value}")
            result = pd.to_numeric(frame[value], errors="coerce").to_numpy(dtype=float)
        else:
            result = np.full(len(frame), float(value), dtype=float)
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
        lower = pd.to_numeric(frame[uplift_lower_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(lower).all():
            raise ValueError("Uplift lower bounds must be finite")

    if uplift_upper_col is not None:
        if uplift_upper_col not in frame:
            raise ValueError(f"Missing uplift upper-bound column: {uplift_upper_col}")
        upper = pd.to_numeric(frame[uplift_upper_col], errors="coerce").to_numpy(dtype=float)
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


def _exact_knapsack(values, costs, budget, max_contacts=None):
    """Return the exact 0/1 knapsack solution for decimal monetary inputs.

    Decimal costs and budget are converted to integer minor units. Sparse
    dynamic programming stores the best value and predecessor for each
    reachable spend; it is exact for the resulting integer-capacity problem.
    """
    from decimal import Decimal, InvalidOperation

    def to_cents(value, label):
        try:
            decimal = Decimal(str(float(value)))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"{label} must be a finite number") from exc
        quantized = decimal.quantize(Decimal("0.01"))
        if abs(decimal - quantized) > Decimal("0.00000001"):
            raise ValueError(
                f"{label} must have at most two decimal places for exact cent-based allocation"
            )
        return int(quantized * 100)

    costs_cents = [to_cents(cost, "Contact cost") for cost in costs]
    budget_cents = to_cents(budget, "Budget")
    if any(cost < 0 for cost in costs_cents):
        raise ValueError("Contact costs must be non-negative")
    if budget_cents < 0:
        raise ValueError("Budget must be non-negative")

    limit = len(values) if max_contacts is None else min(len(values), max_contacts)
    # dp[k][spent] = (net contribution, selected eligible-index tuple).
    # Keeping the full tuple makes tie-breaking stable and reconstruction simple.
    dp = {(0, 0): (0.0, ())}
    for idx, (value, cost) in enumerate(zip(values, costs_cents)):
        next_dp = dict(dp)
        for (count, spent), (total, chosen) in dp.items():
            if count >= limit or spent + cost > budget_cents:
                continue
            key = (count + 1, spent + cost)
            candidate = (total + float(value), chosen + (idx,))
            previous = next_dp.get(key)
            if previous is None or candidate[0] > previous[0] + 1e-12:
                next_dp[key] = candidate
        dp = next_dp

    best = (0.0, ())
    best_spent = 0
    for (_, spent), candidate in dp.items():
        if candidate[0] > best[0] + 1e-12 or (
            math.isclose(candidate[0], best[0], abs_tol=1e-12)
            and (spent < best_spent or (spent == best_spent and candidate[1] < best[1]))
        ):
            best, best_spent = candidate, spent
    return np.asarray(best[1], dtype=int)


def allocate_contribution_budget(
    scored,
    budget,
    max_contacts=None,
    conservative=True,
    minimum_net_contribution=0.0,
):
    """Allocate budget optimally under a discrete 0/1 contact constraint.

    Equal-cost eligible contacts use an exact descending-value sort. Variable
    costs use an exact 0/1 knapsack dynamic program over integer cents. The
    objective maximizes the sum of expected net contribution, subject to the
    budget, optional contact-count cap, and eligibility rule.
    """
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and non-negative")
    if not np.isfinite(minimum_net_contribution):
        raise ValueError("Minimum net contribution must be finite")
    if max_contacts is not None and (
        not isinstance(max_contacts, int) or isinstance(max_contacts, bool) or max_contacts < 0
    ):
        raise ValueError("max_contacts must be a non-negative integer or None")

    required = {
        "expected_net_contribution",
        "lower_bound_net_contribution",
        "contact_cost_assumption",
    }
    missing = sorted(required.difference(scored.columns))
    if missing:
        raise ValueError(f"Missing contribution columns: {missing}")

    frame = scored.copy().reset_index(drop=True)
    net = pd.to_numeric(frame["expected_net_contribution"], errors="coerce").to_numpy(dtype=float)
    lower = pd.to_numeric(frame["lower_bound_net_contribution"], errors="coerce").to_numpy(dtype=float)
    cost = pd.to_numeric(frame["contact_cost_assumption"], errors="coerce").to_numpy(dtype=float)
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
        capacity = len(order) if unit_cost == 0 else int(math.floor((budget + 1e-12) / unit_cost))
        if max_contacts is not None:
            capacity = min(capacity, max_contacts)
        chosen = order[:capacity]
        strategy = "exact_sort_equal_cost"
    else:
        chosen_local = _exact_knapsack(
            net[eligible], cost[eligible], budget, max_contacts=max_contacts
        )
        chosen = eligible[chosen_local]
        strategy = "exact_0_1_knapsack_cents"

    selected_mask = np.zeros(len(frame), dtype=bool)
    selected_mask[chosen] = True
    frame["recommended_action"] = np.where(selected_mask, "CONTACT", "DO_NOT_CONTACT")
    selected = frame.iloc[chosen].copy()
    marketing_cost = float(cost[chosen].sum())
    expected_net = float(net[chosen].sum())
    contribution = (
        float(selected["expected_incremental_contribution"].sum()) if len(selected) else 0.0
    )
    return {
        "recommendations": frame,
        "selected": selected,
        "customers_targeted": int(len(chosen)),
        "marketing_cost": marketing_cost,
        "expected_incremental_contribution": contribution,
        "expected_net_contribution": expected_net,
        "expected_incremental_profit": expected_net,
        "budget": float(budget),
        "unused_budget": float(max(0.0, budget - marketing_cost)),
        "allocation_strategy": strategy,
        "conservative": bool(conservative),
        "eligibility_basis": (
            "lower-bound net contribution > threshold"
            if conservative
            else "point-estimate net contribution > threshold"
        ),
        "profitability_status": "scenario estimate; not observed profit",
    }


def evaluate_policy_net_contribution(
    policy_values,
    all_email_values,
    all_control_values,
    policy_vs_all_email,
    contribution_margin,
    contact_cost,
    policy_contact_rate,
):
    """Translate randomized-holdout spend policy values into contribution scenarios.

    Values are incremental against email-nobody. Margin and contact costs are
    assumptions; the transformed contrast interval excludes their uncertainty.
    """
    margin, cost, contact_rate = map(
        float, (contribution_margin, contact_cost, policy_contact_rate)
    )
    if not np.isfinite([margin, cost, contact_rate]).all():
        raise ValueError("Economic assumptions must be finite")
    if not 0 <= margin <= 1:
        raise ValueError("Contribution margin must be between 0 and 1")
    if cost < 0:
        raise ValueError("Contact cost must be non-negative")
    if not 0 <= contact_rate <= 1:
        raise ValueError("Policy contact rate must be between 0 and 1")
    for label, result in (
        ("model policy", policy_values),
        ("email everyone", all_email_values),
        ("email nobody", all_control_values),
    ):
        if not isinstance(result, dict) or "value" not in result:
            raise ValueError(f"Missing randomized-holdout value for {label}")
    if not isinstance(policy_vs_all_email, dict) or not {
        "ci_lower", "ci_upper"
    }.issubset(policy_vs_all_email):
        raise ValueError("Missing randomized-holdout policy contrast interval")

    baseline = float(all_control_values["value"])
    model_net = (float(policy_values["value"]) - baseline) * margin - contact_rate * cost
    email_net = (float(all_email_values["value"]) - baseline) * margin - cost
    savings = (1.0 - contact_rate) * cost
    return {
        "model_policy_incremental_net_contribution": model_net,
        "email_everyone_incremental_net_contribution": email_net,
        "email_nobody_incremental_net_contribution": 0.0,
        "model_minus_email_everyone": model_net - email_net,
        "model_minus_email_everyone_ci_lower": float(policy_vs_all_email["ci_lower"]) * margin + savings,
        "model_minus_email_everyone_ci_upper": float(policy_vs_all_email["ci_upper"]) * margin + savings,
        "policy_contact_rate": contact_rate,
        "status": "assumption-based randomized-holdout scenario; not observed profit",
    }
