"""Repeated-seed uplift benchmark, diagnostics and interactive research charts.

The five splits reuse the same historical randomized experiment. Cross-seed
variation is a sensitivity diagnostic, not independent replication.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from causal_ai.data import load_data, validate_data
from causal_ai.benchmarking import run_uplift_benchmark


DEFAULT_SEEDS = (21, 42, 63, 84, 105)


def _metric_summary(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "values_by_seed": values.tolist(),
    }


def _aggregate(results, seeds):
    names = list(results[0]["binary_uplift_benchmark"])
    learner_names = tuple(name for name in ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble") if name in names)
    metrics = {}
    for name in names:
        metrics[name] = {
            "policy_value_ipw": _metric_summary([
                run["binary_uplift_benchmark"][name]["policy_value_ipw"]["value"]
                for run in results
            ]),
            "policy_value_dr": _metric_summary([
                run["binary_uplift_benchmark"][name]["policy_value_dr"]["value"]
                for run in results
            ]),
            "auuc_ht": _metric_summary([
                run["binary_uplift_benchmark"][name]["auuc_ht"] for run in results
            ]),
            "qini_ht": _metric_summary([
                run["binary_uplift_benchmark"][name]["qini_ht"] for run in results
            ]),
        }

    winner_counts = {
        "policy_value": {
            name: sum(
                max(names, key=lambda n: run["binary_uplift_benchmark"][n]["policy_value_ipw"]["value"]) == name
                for run in results
            )
            for name in names
        },
        "auuc": {
            name: sum(
                max(names, key=lambda n: run["binary_uplift_benchmark"][n]["auuc_ht"]) == name
                for run in results
            )
            for name in names
        },
        "qini": {
            name: sum(
                max(names, key=lambda n: run["binary_uplift_benchmark"][n]["qini_ht"]) == name
                for run in results
            )
            for name in names
        },
    }

    feature_names = list(results[0]["model_feature_importance"]["S-learner"])
    feature_importance = {
        learner: {
            feature: float(np.mean([
                run["model_feature_importance"][learner].get(feature, 0.0)
                for run in results
            ]))
            for feature in feature_names
        }
        for learner in ("T-learner", "S-learner", "X-learner")
    }
    score_quantiles = {
        learner: {
            quantile: _metric_summary([
                run["uplift_score_diagnostics"][learner]["quantiles"][quantile]
                for run in results
            ])
            for quantile in ("p10", "p25", "p50", "p75", "p90")
        }
        for learner in learner_names
    }
    # Compare rankings only on source-row positions shared by two holdouts.
    stability = {}
    for learner in learner_names:
        pair_rows = []
        for i in range(len(results)):
            left = results[i]["ranking_stability_inputs"][learner]
            left_map = dict(zip(left["row_positions"], left["scores"]))
            for j in range(i+1, len(results)):
                right = results[j]["ranking_stability_inputs"][learner]
                right_map = dict(zip(right["row_positions"], right["scores"]))
                common = sorted(set(left_map).intersection(right_map))
                if len(common) < 30:
                    continue
                lv = np.asarray([left_map[k] for k in common], dtype=float)
                rv = np.asarray([right_map[k] for k in common], dtype=float)
                rho_raw = float(spearmanr(lv, rv).statistic)
                rho = rho_raw if np.isfinite(rho_raw) else None
                top_n = max(1, int(np.ceil(.25*len(common))))
                lt = set(np.argsort(-lv, kind="stable")[:top_n].tolist())
                rt = set(np.argsort(-rv, kind="stable")[:top_n].tolist())
                pair_rows.append({
                    "seed_pair": [int(seeds[i]), int(seeds[j])],
                    "common_rows": int(len(common)),
                    "spearman_rank_correlation": rho,
                    "top_25pct_jaccard": float(len(lt & rt)/len(lt | rt)),
                })
        valid_rho = [x["spearman_rank_correlation"] for x in pair_rows
                     if x["spearman_rank_correlation"] is not None]
        stability[learner] = {
            "pairwise_comparisons": pair_rows,
            "mean_spearman_rank_correlation": float(np.mean(valid_rho)) if valid_rho else None,
            "mean_top_25pct_jaccard": float(np.mean([
                x["top_25pct_jaccard"] for x in pair_rows
            ])) if pair_rows else None,
            "interpretation": "Agreement across fits on overlapping source-row positions; a split-stability diagnostic, not customer identity linkage or observed treatment-effect truth.",
        }

    return {
        "seeds": list(seeds),
        "n_splits": len(seeds),
        "interpretation": (
            "Repeated stratified partitions of the same 64,000-row experiment. "
            "Cross-seed standard deviations describe split sensitivity, not "
            "independent experimental replication or external validation."
        ),
        "metric_summary": metrics,
        "winner_counts": winner_counts,
        "mean_feature_importance": feature_importance,
        "uplift_score_quantile_stability": score_quantiles,
        "ranking_stability": stability,
    }


def _build_figure(results, seeds, summary, output):
    names = list(results[0]["binary_uplift_benchmark"])
    learners = ("T-learner", "S-learner", "X-learner", "R-learner", "Consensus rank ensemble")
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=(
            "Holdout policy value across seeds",
            "Cumulative HT uplift gain (mean ± 1 SD across seeds)",
            "AUUC across seeds",
            "Qini across seeds",
            f"Policy contrast vs email everyone (seed {42 if 42 in seeds else seeds[0]} bootstrap 95% CI)",
            "Mean ExtraTrees feature importance",
            f"Uplift-score distributions (seed {42 if 42 in seeds else seeds[0]} holdout)",
            "HT pseudo-outcome by predicted-uplift decile",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.12,
    )

    for name in names:
        vals = [r["binary_uplift_benchmark"][name]["policy_value_ipw"]["value"] for r in results]
        fig.add_trace(go.Box(name=name, y=vals, boxpoints="all", jitter=0.25), row=1, col=1)

    grid = np.linspace(0, 1, 101)
    random_curves = []
    for run in results:
        baseline_curve = run["binary_uplift_benchmark"]["Random (seeded)"]["cumulative_curve"]
        random_curves.append(np.interp(grid, baseline_curve["fraction"], baseline_curve["gain"]))
    random_mean = np.asarray(random_curves).mean(axis=0)
    for name in names:
        curves = []
        for run in results:
            curve = run["binary_uplift_benchmark"][name]["cumulative_curve"]
            curves.append(np.interp(grid, curve["fraction"], curve["gain"]))
        curves = np.asarray(curves)
        mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        fig.add_trace(go.Scatter(x=grid, y=mean + sd, mode="lines",
                                 line={"width": 0}, showlegend=False,
                                 hoverinfo="skip"), row=1, col=2)
        fig.add_trace(go.Scatter(x=grid, y=mean - sd, mode="lines",
                                 line={"width": 0}, fill="tonexty",
                                 fillcolor="rgba(100,100,100,0.08)",
                                 showlegend=False, hoverinfo="skip"), row=1, col=2)
        fig.add_trace(go.Scatter(x=grid, y=mean, mode="lines", name=name,
                                 legendgroup=name), row=1, col=2)
    fig.add_trace(go.Scatter(x=grid, y=random_mean, mode="lines",
                             name="Random-ranking reference", line={"dash": "dash"}),
                  row=1, col=2)

    for name in names:
        vals = [r["binary_uplift_benchmark"][name]["auuc_ht"] for r in results]
        fig.add_trace(go.Box(name=name, y=vals, boxpoints="all", showlegend=False), row=2, col=1)
        vals = [r["binary_uplift_benchmark"][name]["qini_ht"] for r in results]
        fig.add_trace(go.Box(name=name, y=vals, boxpoints="all", showlegend=False), row=2, col=2)

    seed_index = list(seeds).index(42) if 42 in seeds else 0
    primary = results[seed_index]
    for learner in learners:
        contrast = primary["bootstrap_policy_contrasts_vs_email_everyone"][learner + " vs Email everyone"]
        center = contrast["estimate"]
        fig.add_trace(go.Scatter(
            x=[learner], y=[center], mode="markers", name=learner,
            error_y={"type": "data", "symmetric": False,
                     "array": [contrast["bootstrap_ci_upper"] - center],
                     "arrayminus": [center - contrast["bootstrap_ci_lower"]]},
            showlegend=False,
        ), row=4, col=2)

    for learner in ("T-learner", "S-learner", "X-learner"):
        items = summary["mean_feature_importance"][learner]
        ordered = sorted(items.items(), key=lambda pair: pair[1], reverse=True)
        fig.add_trace(go.Bar(
            x=[v for _, v in ordered], y=[k for k, _ in ordered],
            orientation="h", name=learner,
        ), row=3, col=1)

    for learner in learners:
        hist = results[seed_index]["uplift_score_diagnostics"][learner]["histogram"]
        edges = hist["bin_edges"]
        centers = (np.asarray(edges[:-1]) + np.asarray(edges[1:])) / 2
        fig.add_trace(go.Bar(
            x=centers, y=hist["counts"], name=learner, opacity=0.55,
        ), row=3, col=2)

    for learner in learners:
        decile_means = []
        for d in range(10):
            decile_means.append(np.mean([
                run["uplift_score_heterogeneity_deciles"][learner][d]["mean_ht_pseudo_outcome"]
                for run in results
            ]))
        fig.add_trace(go.Scatter(
            x=list(range(1, 11)), y=decile_means,
            mode="lines+markers", name=learner,
        ), row=4, col=1)

    fig.update_xaxes(title_text="Fraction targeted", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative HT gain", row=1, col=2)
    fig.update_yaxes(title_text="IPW spend value per customer", row=1, col=1)
    fig.update_yaxes(title_text="AUUC", row=2, col=1)
    fig.update_yaxes(title_text="Qini", row=2, col=2)
    fig.update_xaxes(title_text="Mean impurity importance", row=3, col=1)
    fig.update_xaxes(title_text="Predicted expected-spend uplift score (seed 42)", row=3, col=2)
    fig.update_yaxes(title_text="Holdout customer count", row=3, col=2)
    fig.update_xaxes(title_text="Predicted-uplift decile (low to high)", row=4, col=1)
    fig.update_yaxes(title_text="Mean HT pseudo-outcome", row=4, col=1)
    fig.update_yaxes(title_text="Targeted minus email-everyone value", row=4, col=2)
    fig.update_layout(
        title="Hillstrom uplift benchmark — repeated-seed diagnostics",
        height=1900, width=1500, boxmode="group",
        template="plotly_white",
    )
    fig.write_html(output, include_plotlyjs="cdn")


def main():
    parser = argparse.ArgumentParser(
        description="Run repeated-seed uplift benchmarking and publish diagnostic charts."
    )
    parser.add_argument("--data", default="data/raw/hillstrom.csv")
    parser.add_argument("--output", default="reports/repeated_seed_benchmark.json")
    parser.add_argument("--chart", default="reports/repeated_seed_diagnostics.html")
    parser.add_argument("--seeds", default="21,42,63,84,105")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--bootstrap", type=int, default=100,
                        help="Paired bootstrap replicates per split (minimum 100).")
    args = parser.parse_args()

    seeds = tuple(int(v.strip()) for v in args.seeds.split(",") if v.strip())
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one or more unique comma-separated seeds.")
    if args.bootstrap < 100:
        raise ValueError("--bootstrap must be at least 100.")

    frame = load_data(args.data)
    validation = validate_data(frame)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['issues']}")

    results = []
    for seed in seeds:
        print(f"Running benchmark seed={seed}, bootstrap={args.bootstrap}", flush=True)
        results.append(run_uplift_benchmark(
            frame, test_size=args.test_size, seed=seed,
            n_bootstrap=args.bootstrap,
        ))

    summary = _aggregate(results, seeds)
    report = {
        "summary": summary,
        "per_seed_results": results,
        "methodology": {
            "split": "Stratified train/holdout split, repeated over the requested seeds.",
            "primary_seeds": list(seeds),
            "bootstrap_per_split": args.bootstrap,
            "cross_seed_uncertainty": "Descriptive split sensitivity on the same dataset; not independent replications.",
            "feature_importance": "Impurity importance from ExtraTrees outcome/effect models; predictive rather than causal. R-learner importance is not reported because its effect model is fit to a residual pseudo-outcome and is not directly comparable to outcome-model impurity importance.",
            "heterogeneity": "Predicted-score deciles summarized using holdout HT pseudo-outcomes; exploratory and noisy.",
            "policy_value": "Holdout IPW and doubly-robust values across multiple contact budgets; subgroup and creative-specific budget curves are included.",
            "ranking_stability": "Spearman rank correlation and top-quartile Jaccard overlap across repeated fits on shared source-row positions; not external validation.",
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    chart = Path(args.chart)
    chart.parent.mkdir(parents=True, exist_ok=True)
    _build_figure(results, seeds, summary, chart)
    print(json.dumps(summary, indent=2))
    print(f"Report written to {output}")
    print(f"Interactive diagnostics written to {chart}")


if __name__ == "__main__":
    main()
