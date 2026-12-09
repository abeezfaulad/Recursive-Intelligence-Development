#!/usr/bin/env python3
"""Compare JSON reports emitted by the three RID FLIS benchmark harnesses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    languages = {report["language"]: report for report in loaded}
    required = {"python", "rust", "typescript"}
    if set(languages) != required:
        parser.error(f"expected reports for exactly {sorted(required)}")

    maps = {
        language: {row["interventions"]: row for row in report["cases"]}
        for language, report in languages.items()
    }
    common_sizes = sorted(set.intersection(*(set(value) for value in maps.values())))
    rows = []
    for n in common_sizes:
        python_us = maps["python"][n]["median_us"]
        rust_us = maps["rust"][n]["median_us"]
        ts_us = maps["typescript"][n]["median_us"]
        rows.append({
            "interventions": n,
            "coalitions": 1 << n,
            "python_median_us": python_us,
            "rust_median_us": rust_us,
            "typescript_median_us": ts_us,
            "rust_speedup_vs_python": python_us / rust_us if rust_us else None,
            "typescript_speedup_vs_python": python_us / ts_us if ts_us else None,
        })

    comparison = {
        "benchmark": "rid-finite-set-flis-v2",
        "environments": {
            language: {
                "runtime": report["runtime"],
                "os": report["os"],
                "machine": report["machine"],
            }
            for language, report in languages.items()
        },
        "cases": rows,
        "note": "Indicative kernel timings; interpret only with same-runner context and repeated runs.",
    }
    print(json.dumps(comparison, indent=2, sort_keys=True))

    if args.markdown:
        lines = [
            "# RID FLIS benchmark comparison",
            "",
            "| n | coalitions | Python median µs | Rust median µs | TypeScript median µs | Rust speedup vs Python | TypeScript speedup vs Python |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['interventions']} | {row['coalitions']} | "
                f"{row['python_median_us']:.2f} | {row['rust_median_us']:.2f} | "
                f"{row['typescript_median_us']:.2f} | "
                f"{row['rust_speedup_vs_python']:.2f}x | "
                f"{row['typescript_speedup_vs_python']:.2f}x |"
            )
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
