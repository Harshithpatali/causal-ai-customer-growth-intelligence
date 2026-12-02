"""Build a side-by-side validation of five-seed and cross-fitted results."""
from causal_ai.benchmark_reconciliation import build_reconciliation

if __name__ == "__main__":
    result = build_reconciliation()
    print(result["decision"]["conclusion"])
