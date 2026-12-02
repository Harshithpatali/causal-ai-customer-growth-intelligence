"""Compact, privacy-aware Groq stakeholder explanations for retail analytics."""
from __future__ import annotations

import json
import os
from typing import Any


MAX_CONTEXT_CHARS = 7_000
DEFAULT_MODEL = "openai/gpt-oss-120b"


def _finite(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return str(value)


def build_stakeholder_context(
    dataset_name: str,
    kpis: dict[str, Any],
    monthly_sales,
    top_products,
    country_performance,
    forecast: dict[str, Any],
    model_evidence: dict[str, Any],
    action_plan,
    evidence_limits,
    product_demand_forecast=None,
    company_evidence: dict[str, Any] | None = None,
    public_economics_scenario: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Whitelist aggregate evidence; never pass transaction or customer-level rows."""
    context = {
        "dataset": dataset_name,
        "scope": "Aggregate retail transaction analysis; no customer identifiers or raw rows.",
        "commercial_kpis": {key: _finite(kpis.get(key)) for key in (
            "rows", "customers", "invoices", "products", "gross_sales", "net_sales",
            "refund_value", "refund_share", "average_positive_invoice",
            "repeat_customer_share", "date_start", "date_end", "period_days",
        ) if key in kpis},
        "historical_positive_order_sales_per_customer": _finite(
            kpis.get("average_customer_net_revenue")
        ),
        "monthly_revenue": [
            {
                "month": str(row.get("month")),
                "net_revenue": _finite(row.get("net_revenue")),
                "invoice_count": _finite(row.get("invoice_count")),
            }
            for row in list(monthly_sales)[-12:]
        ],
        "top_products": [
            {
                "product": str(row.get("description", row.get("stock_code", "Unknown")))[:80],
                "net_revenue": _finite(row.get("net_revenue")),
                "refund_share": _finite(row.get("refund_share")),
                "units_sold": _finite(row.get("units_sold")),
            }
            for row in list(top_products)[:5]
        ],
        "top_markets": [
            {
                "market": str(row.get("country", "Unknown"))[:50],
                "net_revenue": _finite(row.get("net_revenue")),
                "refund_share": _finite(row.get("refund_share")),
            }
            for row in list(country_performance)[:5]
        ],
        "forecast": {
            "available": bool(forecast.get("available", False)),
            "method": forecast.get("selected_method"),
            "validation_mae": _finite(forecast.get("validation_mae")),
            "periods": list(forecast.get("forecast", []))[:3],
        },
        "product_demand_forecast": [
            {
                "product": str(item.get("description", item.get("stock_code", "Unknown")))[:80],
                "sku": str(item.get("stock_code", ""))[:40],
                "method": str(item.get("selected_method", "")),
                "validation_mae_units": _finite(item.get("validation_mae_units")),
                "next_period": list(item.get("forecast", []))[:2],
            }
            for item in list(product_demand_forecast or [])[:5]
        ],
        "model_evidence": {
            key: _finite(value) for key, value in model_evidence.items()
        },
        "action_plan": [
            {
                "priority": str(item.get("priority", "")),
                "finding": str(item.get("finding", ""))[:180],
                "action": str(item.get("action", ""))[:220],
                "kpi": str(item.get("kpi", ""))[:100],
                "evidence": str(item.get("evidence", ""))[:100],
            }
            for item in list(action_plan)[:6]
        ],
        "evidence_limits": [str(item)[:180] for item in list(evidence_limits)[:8]],
    }
    if public_economics_scenario and public_economics_scenario.get("status") == "available":
        provenance = public_economics_scenario.get("data_provenance", {})
        sensitivity = public_economics_scenario.get("recent_180_day_sensitivity", [])
        scenario_rows = []
        for row in sensitivity[:3]:
            scenario_rows.append({
                "case": row.get("scenario"),
                "gross_revenue": _finite(row.get("gross_revenue")),
                "net_revenue_after_returns": _finite(row.get("net_revenue_after_returns")),
                "estimated_operating_contribution": _finite(row.get("estimated_operating_contribution")),
                "estimated_contribution_margin": _finite(row.get("estimated_contribution_margin_on_gross_revenue")),
                "assumed_cogs_rate": _finite(row.get("assumed_cogs_rate")),
                "assumed_return_cogs_recovery_rate": _finite(row.get("assumed_return_cogs_recovery_rate")),
                "currency": row.get("currency", "GBP"),
            })
        evaluation = public_economics_scenario.get("base_case_model_evaluation", {})
        purchase = evaluation.get("purchase", {})
        contribution = evaluation.get("contribution", {})
        purchase_metrics = purchase.get("holdout_metrics", {})
        contribution_metrics = contribution.get("holdout_metrics", {})
        baseline_metrics = contribution.get("baseline_metrics", {})
        context["public_data_economics_scenario"] = {
            "interpretation": "Illustrative sensitivity only: UCI transaction events are observed, but contribution costs and financial labels are generated from assumptions. Not actual company profit or production financial forecast accuracy.",
            "transaction_events": provenance.get("transaction_events"),
            "financial_cost_provenance": provenance.get("cogs_fulfilment_payment_service_and_return_handling_costs"),
            "actual_company_finance_data_available": bool(provenance.get("actual_company_finance_data_available", False)),
            "recent_180_day_sensitivity": scenario_rows,
            "base_case_model_evaluation": {
                "status": evaluation.get("status"),
                "final_holdout_snapshot": evaluation.get("final_holdout_snapshot"),
                "purchase_model": purchase.get("selected_model"),
                "purchase_average_precision": _finite(purchase_metrics.get("average_precision")),
                "purchase_prevalence_baseline": _finite(purchase_metrics.get("average_precision_baseline")),
                "contribution_model": contribution.get("selected_model"),
                "scenario_contribution_mae": _finite(contribution_metrics.get("mae")),
                "run_rate_baseline_mae": _finite(baseline_metrics.get("historical_run_rate", {}).get("mae")),
                "mean_baseline_mae": _finite(baseline_metrics.get("mean_baseline", {}).get("mae")),
                "financial_target_provenance": evaluation.get("financial_target_provenance", "not_applicable"),
            },
            "operational_recommendations_enabled": False,
            "customer_targeting_enabled": False,
            "budget_allocation_enabled": False,
        }
    if company_evidence:
        data = company_evidence.get("data_summary", {})
        models = company_evidence.get("model_report", {})
        purchase = models.get("purchase_model", {})
        contribution = models.get("contribution_model", {})
        context["company_customer_prediction_and_contribution"] = {
            "scope": "Aggregated cost-enriched company evidence only; no customer scores or identifiers",
            "data_summary": {
                key: _finite(data.get(key)) for key in (
                    "rows_analysed", "customers", "orders", "products", "currency",
                    "net_revenue", "signed_cogs", "contribution_before_campaign",
                    "contribution_margin_on_positive_revenue", "return_line_share",
                    "campaign_cost_complete_for_non_buyers",
                ) if key in data
            },
            "purchase_model": {
                "selected": purchase.get("selected"),
                "final_holdout_metrics": purchase.get("final_holdout_metrics", {}),
                "release_gate_passed": bool(purchase.get("release_gate_passed", False)),
            },
            "contribution_model": {
                "selected": contribution.get("selected"),
                "final_holdout_metrics": contribution.get("final_holdout_metrics", {}),
                "baseline_metrics": contribution.get("baselines", {}),
                "release_gate_passed": bool(contribution.get("release_gate_passed", False)),
            },
            "recommendations_enabled": bool(models.get("recommendations_enabled", False)),
            "holdout_snapshot": models.get("final_holdout_snapshot"),
            "score_snapshot": models.get("score_snapshot"),
        }
    compact = json.dumps(context, ensure_ascii=False, separators=(",", ":"), default=_finite)
    if len(compact) > MAX_CONTEXT_CHARS:
        context["monthly_revenue"] = context["monthly_revenue"][-6:]
        context["top_products"] = context["top_products"][:3]
        context["top_markets"] = context["top_markets"][:3]
        context["evidence_limits"] = context["evidence_limits"][:5]
        context["action_plan"] = context["action_plan"][:4]
        compact = json.dumps(context, ensure_ascii=False, separators=(",", ":"), default=_finite)
    if len(compact) > MAX_CONTEXT_CHARS:
        raise ValueError("The stakeholder evidence pack exceeded its compact context budget.")
    return context


def generate_stakeholder_explanation(
    context: dict[str, Any],
    api_key: str | None = None,
    model: str | None = None,
) -> str:
    """Ask Groq for stakeholder prose using a bounded aggregate-only evidence pack."""
    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise ValueError("GROQ_API_KEY is not configured.")
    compact = json.dumps(context, ensure_ascii=False, separators=(",", ":"), default=_finite)
    if len(compact) > MAX_CONTEXT_CHARS:
        raise ValueError("The stakeholder evidence pack is too large. Reduce the requested detail.")
    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError("Install the Groq SDK with: pip install groq") from exc

    selected_model = (model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL).strip()
    client = Groq(api_key=key, timeout=45.0, max_retries=0)
    response = client.chat.completions.create(
        model=selected_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful retail decision analyst writing for a COO, CFO and commercial "
                    "leadership team. Explain the evidence in plain business language. The JSON supplied "
                    "is the only source of facts. Do not invent numbers, causes, margins, campaign effects, "
                    "customer lifetime value, stock availability or financial impact. Clearly separate "
                    "observed results, statistical associations, forecasts and assumption-based scenarios. "
                    "Call out failed predictive release gates and uncertainty. If evidence is missing, say "
                    "what data the company must collect. Give a concise executive summary, 3-5 insights, "
                    "near-term actions with KPIs, forecast caveats and a short limitations section. "
                    "Never imply correlation proves causation. Treat public-data contribution scenarios as assumption-based illustrations, never as actual company profit or verified financial performance. Explain this clearly. Do not request or reveal customer identities."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Prepare a stakeholder-ready explanation (approximately 450-650 words) from this "
                    "compact evidence pack. Preserve the units and currency exactly as supplied. "
                    "Evidence pack:\n" + compact
                ),
            },
        ],
        temperature=0.2,
        max_completion_tokens=850,
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("Groq returned an empty stakeholder explanation.")
    return content.strip()
