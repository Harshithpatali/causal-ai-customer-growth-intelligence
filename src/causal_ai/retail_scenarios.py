"""Transparent financial scenario layer for the public UCI retail case study.

Observed purchase behaviour comes from UCI Online Retail II. Cost fields generated
here are explicit assumptions for portfolio demonstration only; they are not
company records, accounting facts, or validated unit economics.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from .retail_company import analyze_company_transactions, validate_company_transactions


SCENARIO_ASSUMPTIONS: dict[str, dict[str, float]] = {
    "conservative": {
        "cogs_rate": 0.68,
        "sku_cogs_dispersion": 0.04,
        "return_cogs_recovery_rate": 0.50,
        "fulfilment_cost_per_order": 4.25,
        "fulfilment_cost_per_unit": 0.18,
        "payment_fee_rate": 0.023,
        "service_cost_per_order": 0.60,
        "refund_handling_cost_per_return_order": 1.75,
        "refund_handling_cost_per_return_line": 0.85,
    },
    "base": {
        "cogs_rate": 0.63,
        "sku_cogs_dispersion": 0.04,
        "return_cogs_recovery_rate": 0.70,
        "fulfilment_cost_per_order": 3.50,
        "fulfilment_cost_per_unit": 0.14,
        "payment_fee_rate": 0.020,
        "service_cost_per_order": 0.40,
        "refund_handling_cost_per_return_order": 1.25,
        "refund_handling_cost_per_return_line": 0.60,
    },
    "upside": {
        "cogs_rate": 0.58,
        "sku_cogs_dispersion": 0.04,
        "return_cogs_recovery_rate": 0.85,
        "fulfilment_cost_per_order": 2.75,
        "fulfilment_cost_per_unit": 0.11,
        "payment_fee_rate": 0.018,
        "service_cost_per_order": 0.30,
        "refund_handling_cost_per_return_order": 1.00,
        "refund_handling_cost_per_return_line": 0.45,
    },
}


def _stable_product_cogs_rate(product_id: Any, assumptions: dict[str, float]) -> float:
    """Generate a repeatable illustrative SKU cost ratio without Python hash state."""
    digest = hashlib.sha256(str(product_id).encode("utf-8")).digest()
    unit_interval = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    offset = (unit_interval - 0.5) * 2.0 * assumptions["sku_cogs_dispersion"]
    return float(np.clip(assumptions["cogs_rate"] + offset, 0.40, 0.85))


def build_assumption_costed_transactions(
    public_transactions: pd.DataFrame,
    scenario: str = "base",
) -> pd.DataFrame:
    """Map public UCI lines into the company schema using documented cost assumptions.

    No customer, order, product, date, quantity or revenue value is fabricated.
    Only cost fields are scenario-generated. Returned COGS recovery is explicitly
    parameterized.
    """
    if scenario not in SCENARIO_ASSUMPTIONS:
        raise ValueError(f"Unknown financial scenario: {scenario}")
    required = {
        "customer_id", "invoice_no", "stock_code", "invoice_date",
        "quantity", "line_net_revenue",
    }
    missing = sorted(required.difference(public_transactions.columns))
    if missing:
        raise ValueError(f"UCI public transactions are missing columns: {missing}")
    if public_transactions.empty:
        raise ValueError("UCI public transactions are empty.")

    assumptions = SCENARIO_ASSUMPTIONS[scenario]
    source = public_transactions.copy().reset_index(drop=True)
    lines = pd.DataFrame({
        "customer_id": source["customer_id"].astype("string"),
        "order_id": source["invoice_no"].astype("string"),
        "order_line_id": [f"uci-line-{i:09d}" for i in range(len(source))],
        "order_timestamp": pd.to_datetime(source["invoice_date"], errors="coerce"),
        "product_id": source["stock_code"].astype("string"),
        "quantity": pd.to_numeric(source["quantity"], errors="coerce"),
        "net_revenue": pd.to_numeric(source["line_net_revenue"], errors="coerce"),
        "currency": "GBP",
    })
    numeric = lines[["quantity", "net_revenue"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or lines["order_timestamp"].isna().any():
        raise ValueError("UCI transaction rows contain invalid dates or numeric values.")
    if lines[["customer_id", "order_id", "product_id"]].isna().any().any():
        raise ValueError("UCI transaction rows contain missing identifiers.")

    sku_rate = lines["product_id"].map(
        lambda product: _stable_product_cogs_rate(product, assumptions)
    )
    positive = lines["net_revenue"].clip(lower=0)
    negative = lines["net_revenue"].clip(upper=0)
    lines["cogs"] = (
        positive * sku_rate
        + negative * sku_rate * assumptions["return_cogs_recovery_rate"]
    )
    lines["fulfilment_cost"] = 0.0
    lines["payment_fee"] = positive * assumptions["payment_fee_rate"]
    lines["service_cost"] = 0.0
    lines["refund_handling_cost"] = 0.0

    # Allocate order-level operating costs once across positive lines. Return
    # handling is allocated across negative lines, avoiding duplicated order cost.
    for _, group in lines.groupby("order_id", sort=False).groups.items():
        group_net = lines.loc[group, "net_revenue"]
        positive_positions = group_net.index[group_net.gt(0)].to_numpy(dtype=int)
        return_positions = group_net.index[group_net.lt(0)].to_numpy(dtype=int)

        if len(positive_positions):
            revenue_weights = lines.loc[positive_positions, "net_revenue"].to_numpy(dtype=float)
            weight_sum = float(revenue_weights.sum())
            weights = revenue_weights / weight_sum if weight_sum > 0 else np.repeat(
                1.0 / len(positive_positions), len(positive_positions)
            )
            positive_units = float(
                lines.loc[positive_positions, "quantity"].clip(lower=0).sum()
            )
            fulfilment_total = (
                assumptions["fulfilment_cost_per_order"]
                + assumptions["fulfilment_cost_per_unit"] * positive_units
            )
            service_total = assumptions["service_cost_per_order"]
            lines.loc[positive_positions, "fulfilment_cost"] = fulfilment_total * weights
            lines.loc[positive_positions, "service_cost"] = service_total * weights

        if len(return_positions):
            refund_weights = (
                -lines.loc[return_positions, "net_revenue"].to_numpy(dtype=float)
            )
            refund_weight_sum = float(refund_weights.sum())
            weights = refund_weights / refund_weight_sum if refund_weight_sum > 0 else np.repeat(
                1.0 / len(return_positions), len(return_positions)
            )
            return_total = (
                assumptions["refund_handling_cost_per_return_order"]
                + assumptions["refund_handling_cost_per_return_line"] * len(return_positions)
            )
            lines.loc[return_positions, "refund_handling_cost"] = return_total * weights

    return lines


def _scenario_financial_summary(
    costed_transactions: pd.DataFrame,
    scenario: str,
) -> dict[str, Any]:
    validated, _ = validate_company_transactions(costed_transactions)
    latest = validated["order_timestamp"].max().normalize()
    period_start = latest - pd.Timedelta(days=180)
    recent = validated.loc[validated["order_timestamp"] >= period_start]
    positive_revenue = float(recent["net_revenue"].clip(lower=0).sum())
    contribution = float(recent["line_contribution"].sum())
    assumptions = SCENARIO_ASSUMPTIONS[scenario]
    return {
        "scenario": scenario,
        "period_start": period_start.date().isoformat(),
        "period_end": latest.date().isoformat(),
        "currency": "GBP",
        "gross_revenue": positive_revenue,
        "net_revenue_after_returns": float(recent["net_revenue"].sum()),
        "refund_value": float(-recent["net_revenue"].clip(upper=0).sum()),
        "estimated_cogs_net_of_assumed_returns": float(recent["cogs"].sum()),
        "estimated_fulfilment_cost": float(recent["fulfilment_cost"].sum()),
        "estimated_payment_fee": float(recent["payment_fee"].sum()),
        "estimated_service_cost": float(recent["service_cost"].sum()),
        "estimated_refund_handling_cost": float(recent["refund_handling_cost"].sum()),
        "estimated_operating_contribution": contribution,
        "estimated_contribution_margin_on_gross_revenue": (
            contribution / positive_revenue if positive_revenue > 0 else None
        ),
        "assumed_cogs_rate": assumptions["cogs_rate"],
        "assumed_return_cogs_recovery_rate": assumptions["return_cogs_recovery_rate"],
        "assumptions": dict(assumptions),
    }


def build_public_economics_scenario(
    public_transactions: pd.DataFrame,
    *,
    evaluate_models: bool = True,
    feature_days: int = 180,
    label_days: int = 90,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a portfolio-grade, clearly-labelled financial scenario report.

    The three sensitivities use observed UCI transaction events with different
    assumed cost structures. The base-case model is always blocked from
    operational use because its financial labels are assumption-generated.
    """
    sensitivities = []
    costed_by_scenario: dict[str, pd.DataFrame] = {}
    for name in ("conservative", "base", "upside"):
        costed = build_assumption_costed_transactions(public_transactions, name)
        costed_by_scenario[name] = costed
        sensitivities.append(_scenario_financial_summary(costed, name))

    result: dict[str, Any] = {
        "status": "available",
        "title": "Public-data operating contribution scenario",
        "data_provenance": {
            "transaction_events": "Observed UCI Online Retail II public transaction rows",
            "customer_order_product_ids_dates_quantities_and_net_revenue": "Observed public dataset",
            "cogs_fulfilment_payment_service_and_return_handling_costs": "Deterministic scenario assumptions",
            "actual_company_finance_data_available": False,
            "marketing_assignment_or_contact_cost_available": False,
            "inventory_on_hand_or_purchase_orders_available": False,
            "customer_level_financial_labels_are_observed": False,
        },
        "interpretation": (
            "Illustrative financial scenarios built on public transaction behaviour. "
            "Contribution values and contribution-model labels are assumption-dependent; "
            "they are not actual company profit, validated unit economics or a production forecast."
        ),
        "recent_180_day_sensitivity": sensitivities,
        "base_case_model_evaluation": {
            "status": "not_requested",
            "operational_recommendations_enabled": False,
            "reason": "Financial model evaluation was not requested.",
        },
        "decision_policy": {
            "customer_targeting_enabled": False,
            "budget_allocation_enabled": False,
            "reorder_plan_enabled_from_simulated_inventory": False,
            "reason": (
                "Do not operationalize predictions trained against assumption-generated "
                "contribution labels or inventory positions that are not observed."
            ),
        },
    }

    if evaluate_models:
        try:
            base_result = analyze_company_transactions(
                costed_by_scenario["base"],
                feature_days=feature_days,
                label_days=label_days,
                max_origins=8,
                seed=seed,
            )
            model_report = base_result["model_report"]
            purchase = model_report["purchase_model"]
            contribution = model_report["contribution_model"]
            result["base_case_model_evaluation"] = {
                "status": "evaluated",
                "feature_window_days": feature_days,
                "label_horizon_days": label_days,
                "development_snapshots": model_report["development_snapshots"],
                "final_holdout_snapshot": model_report["final_holdout_snapshot"],
                "final_holdout_used_for_model_selection": False,
                "purchase": {
                    "selected_model": purchase["selected"],
                    "holdout_metrics": purchase["final_holdout_metrics"],
                    "scenario_release_gate_passed": purchase["release_gate_passed"],
                },
                "contribution": {
                    "selected_model": contribution["selected"],
                    "holdout_metrics": contribution["final_holdout_metrics"],
                    "baseline_metrics": contribution["baselines"],
                    "scenario_release_gate_passed": contribution["release_gate_passed"],
                },
                "operational_recommendations_enabled": False,
                "financial_target_provenance": "assumption_generated",
                "reason": (
                    "Purchase labels are observed in UCI; contribution labels are calculated "
                    "using assumed costs. Contribution holdout scores measure agreement with "
                    "this scenario, not real-company financial accuracy."
                ),
            }
        except ValueError as exc:
            result["base_case_model_evaluation"] = {
                "status": "not_evaluated",
                "operational_recommendations_enabled": False,
                "reason": str(exc),
            }

    return result
