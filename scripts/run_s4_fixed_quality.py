"""Run the declared exploratory S4 fixed-quality resource curve."""
import argparse
import json
from pathlib import Path

from rid.benchmarks.s4_efficiency import run_s4_fixed_quality


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,default=20)
    parser.add_argument("--repetitions",type=int,default=7)
    parser.add_argument("--output",default="s4-fixed-quality-results.json")
    args=parser.parse_args()
    rows,summary=run_s4_fixed_quality(seeds=args.seeds,repetitions=args.repetitions)
    payload={"status":"exploratory_synthetic_only","rows":rows,"summary":summary}
    Path(args.output).write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
