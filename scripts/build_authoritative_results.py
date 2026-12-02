"""Generate the single portfolio-facing results snapshot."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from causal_ai.results_registry import build_authoritative_results

if __name__ == "__main__":
    result = build_authoritative_results()
    print("Wrote reports/authoritative_results.json")
    print(result["uplift_policy_evaluation"]["decision"])
    print("MAE improvement (%):", round(result["spend_prediction"]["mae_improvement_fraction"] * 100, 2))
    print("RMSE improvement (%):", round(result["spend_prediction"]["rmse_improvement_fraction"] * 100, 2))
