"""Generate or semantically verify the portfolio-facing results snapshot."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from causal_ai.results_registry import build_authoritative_results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="Compare parsed JSON values without rewriting the file")
    parser.add_argument("--output",default="reports/authoritative_results.json")
    args=parser.parse_args()
    result=build_authoritative_results(output_path=args.output,write=not args.check)
    if args.check:
        path=Path(args.output)
        if not path.is_file(): raise SystemExit(f"Canonical results file is missing: {path}")
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("Canonical results are stale: parsed JSON values differ from regenerated evidence.")
        print("Canonical results are current (semantic JSON comparison passed).")
    else: print(f"Wrote {args.output}")
    print(result["uplift_policy_evaluation"]["decision"])
    print("MAE improvement (%):",round(result["spend_prediction"]["mae_improvement_fraction"]*100,2))
    print("RMSE improvement (%):",round(result["spend_prediction"]["rmse_improvement_fraction"]*100,2))

if __name__=="__main__": main()
